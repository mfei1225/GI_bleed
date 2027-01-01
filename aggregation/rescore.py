"""Replay complete paired slice/box exports without modifying the locked results."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from physical import Box, evidence, positions, sample, score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))


def organ_union(data, key, ipp):
    # The shared detector exports boxes after undoing crop, padding and resize.
    # Mask them in original venous pixels, not in the detector's 512 grid.
    from gi_occupancy import _reference, _on_reference
    from segment import GI_FILT_ROIS
    import SimpleITK as sitk

    root = data.joinpath("seg", *key, "Venous")
    ref = _reference(data.joinpath("nifti", *key, "Venous.nii.gz"))
    if (ref.GetSize()[2] != len(ipp["axial_positions_mm"])
            or not np.allclose(ref.GetSpacing(), ipp["spacing_mm"], atol=1e-3)
            or not np.allclose(ref.GetOrigin(), ipp["origin_xyz_lps"], atol=1e-3)
            or not np.allclose(ref.GetDirection(), ipp["direction_9"], atol=1e-5)):
        raise ValueError(f"{key}: mask reference and slice grid differ")
    union = np.zeros(ref.GetSize()[::-1], dtype=bool)
    for name in GI_FILT_ROIS:
        if name in ("colon", "small_bowel", "duodenum", "stomach"):
            continue
        path = root / f"{name}.nii.gz"
        mask = _on_reference(sitk.ReadImage(str(path)), ref)
        union |= sitk.GetArrayViewFromImage(mask) > 0
    if not union.any():
        raise ValueError(f"{key}: empty exclusion masks")
    return union


def allowed(box, mask):
    h, w = mask.shape
    x, y, r, s = box.xyxy
    roi = mask[max(0, int(np.floor(y))):min(h, max(0, int(np.ceil(s)))),
               max(0, int(np.floor(x))):min(w, max(0, int(np.ceil(r))))]
    return bool(roi.size and roi.mean() <= .5)


def read_results(folder, folds):
    studies, boxes = {}, defaultdict(lambda: defaultdict(list))
    with (folder / "slices.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["Subject"], row["Accession"]
            nz, z = int(row["nz"]), int(row["z"])
            n, probs, det = studies.setdefault(key, (nz, {}, {}))
            m, d = float(row["maxvit_prob"]), float(row["detector_score"])
            if n != nz or z in probs or not (0 <= z < nz and 0 <= m <= 1 and 0 <= d <= 1):
                raise ValueError(f"{key}: duplicate or invalid slice")
            probs[z], det[z] = m, d
    with (folder / "boxes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["Subject"], row["Accession"]
            z = int(row["z"])
            if key not in studies or z not in studies[key][1]:
                raise ValueError(f"{key}: unmatched box")
            if int(row["label"]) != 1:
                continue
            xy = tuple(float(row[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
            b = Box(int(row["fold"]), float(row["score"]), xy)
            if not (0 <= b.fold < folds and 0 <= b.score <= 1 and np.isfinite(xy).all()
                    and xy[0] < xy[2] and xy[1] < xy[3]):
                raise ValueError(f"{key}: invalid box or fold")
            boxes[key][z].append(b)
    if not studies:
        raise ValueError("No studies")
    return studies, boxes


def run(args):
    meta = args.results / "replay.json"
    replay = json.loads(meta.read_text()) if meta.exists() else None
    if replay:
        if replay["coordinates"] != "filtered_detector_pixels" or args.data:
            raise ValueError("Cannot apply native masks to filtered detector coordinates")
        folds, mode = replay["folds"], replay["split"]
        if not args.slices or not args.gi:
            raise ValueError("Cache replay needs --slices and --gi")
    else:
        if not args.data:
            raise ValueError("Shared inference exports require --data")
        folds, mode = args.folds, "shared"
        manifest = args.results / "inference.json"
        if manifest.exists():
            info = json.loads(manifest.read_text())
            if (len(info["detector"]) != folds or len(info["maxvit"]) != folds
                    or info["stride"] != 1 or info["phases"] != ["Venous", "NonCon", "Arterial"]
                    or info["offsets_mm"] != [-2, -1, 0, 1, 2]):
                raise ValueError("Unexpected phase order, offsets, fold count or inference stride")
        else:
            print("Legacy export: verify checkpoint hashes, phase order and fold count separately.")
        args.slices = args.data / "slices"
        args.gi = args.data / "gi_occupancy.json"
    if folds < 1 or not np.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("Invalid folds or temperature")
    if args.allow_missing_gi and mode != "oof":
        raise ValueError("Only training OOF replay can fall back to the full stack")
    occ = json.loads(args.gi.read_text())
    studies, boxes = read_results(args.results, folds)
    rows = []
    for key, (nz, probs, det) in studies.items():
        sid, acc = key
        if len(probs) != nz:
            raise ValueError(f"{key}: expected every slice; use stride 1")
        ipp = json.loads(args.slices.joinpath(*key, "ipp_map.json").read_text())
        mm = positions(ipp, nz)
        rec = occ.get(sid)
        if rec and (str(rec["acc"]) != acc or rec["nz"] != nz):
            if not args.allow_missing_gi:
                raise ValueError(f"{key}: GI mask accession/size mismatch")
            print("Ignoring stale training GI mask: accession or slice count mismatch")
            rec = None
        gi = rec.get("gi_z") if rec else None
        if not gi and not args.allow_missing_gi:
            raise ValueError(f"{key}: missing GI mask")
        if not gi:
            gi = list(range(nz))
        study = boxes.pop(key, {})
        for z, d in det.items():
            if abs(max((b.score for b in study.get(z, ())), default=0.) - d) > 2e-6:
                raise ValueError(f"{key}: boxes do not reproduce slice scores")
        original = sum(map(len, study.values()))
        if not replay:
            mask = organ_union(args.data, key, ipp)
            study = {z: [b for b in bs if allowed(b, mask[z])] for z, bs in study.items()}
            del mask
        votes = {z: evidence(study.get(z, ()), folds) for z in gi}
        for step in args.steps:
            zs = sample(mm, gi, step, args.cap)
            row = dict(Subject=sid, Accession=acc, source=mode, folds=folds,
                       step_mm=step, cap=args.cap or 0, temperature=args.temperature,
                       native_mm=np.median(np.diff(mm)), n_gi=len(gi),
                       gi_mask=int(bool(rec and rec.get("gi_z"))),
                       boxes_in=original, removed_here=original - sum(map(len, study.values())),
                       input_top10=np.sort([det[z] for z in zs])[-10:].mean())
            row.update(score(zs, mm, study, probs, votes, args.temperature))
            rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(studies)} studies, {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, help="Preprocessing root for shared exports")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--slices", type=Path, help="Internal replay only")
    p.add_argument("--gi", type=Path, help="Internal replay only")
    p.add_argument("--allow-missing-gi", action="store_true")
    p.add_argument("--steps", type=float, nargs="+", default=[0., 2., 3.])
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--cap", type=int)
    run(p.parse_args())
