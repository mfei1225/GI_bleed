"""Turn GI slice scores into one score per study.

    python aggregate.py --results /data/site/results --gi gi_occupancy.json --cap 33

Only slices listed in gi_occupancy.json are used. A slice is GI when colon,
small bowel, duodenum, stomach, or esophagus has at least 50 voxels. A
subject missing from that file keeps every slice. `--cap` keeps the same
number of evenly spaced GI slices in every study. Use one cap for bleeds
and controls. The locked comparison used 33, the smallest GI count in that
test set.

MaxViT is the noisy-OR of the top 8 GI slice probabilities. The detector
score is the mean of the 10 highest GI slice scores. The blend is 0.4 times
the MaxViT rank plus 0.6 times the detector rank, divided by the number of
studies. Rank 1 is the lowest score in this file.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _noisy_or(scores: list[float]) -> float:
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    if s.size == 0:
        return 0.0
    s = np.sort(s)[-min(8, s.size) :]
    return float(1.0 - np.prod(1.0 - s))


def _topk_mean(scores: list[float], k: int = 10) -> float:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return 0.0
    return float(np.sort(s)[-min(k, s.size) :].mean())


def _ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    out = np.empty(len(values), dtype=np.float64)
    out[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    return out


def _cap_rows(rows: list, cap: int) -> list:
    rows = sorted(rows)
    if cap and len(rows) > cap:
        idx = np.linspace(0, len(rows) - 1, cap).round().astype(int)
        rows = [rows[i] for i in idx]
    return rows


def _gi_z(path: Path) -> dict[str, set[int]]:
    raw = json.loads(path.read_text())
    out = {}
    for sid, rec in raw.items():
        if rec and rec.get("gi_z"):
            out[str(sid)] = {int(z) for z in rec["gi_z"]}
    if not out:
        raise SystemExit(f"No gi_z lists in {path}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="Folder written by inference")
    p.add_argument("--gi", required=True, help="gi_occupancy.json from preprocessing")
    p.add_argument("--cap", type=int, default=0, help="Same number of GI slices in every study. 0 keeps every GI slice.")
    args = p.parse_args()
    if args.cap < 0 or args.cap == 1:
        raise SystemExit("--cap must be 0 or at least 2")

    results = Path(args.results)
    slices_path = results / "slices.csv"
    if not slices_path.is_file():
        raise SystemExit(f"No slices.csv in {results}")
    gi = _gi_z(Path(args.gi))
    studies = defaultdict(lambda: {"nz": "", "rows": []})
    with slices_path.open(newline="") as f:
        reader = csv.DictReader(f)
        need = {"Subject", "Accession", "z", "maxvit_prob", "detector_score"}
        missing = need - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Missing columns: {sorted(missing)}")
        for row in reader:
            sid = row["Subject"].strip()
            z = int(row["z"])
            if sid in gi and z not in gi[sid]:
                continue
            rec = studies[(sid, row["Accession"].strip())]
            if row.get("nz"):
                rec["nz"] = row["nz"]
            rec["rows"].append((z, float(row["maxvit_prob"]), float(row["detector_score"])))
    for rec in studies.values():
        rec["rows"] = _cap_rows(rec["rows"], args.cap)
    studies = {key: rec for key, rec in studies.items() if rec["rows"]}
    if not studies:
        raise SystemExit(f"No GI slices in {slices_path}")

    keys = sorted(studies)
    maxvit_scores = []
    detector_scores = []
    for key in keys:
        rows = studies[key]["rows"]
        maxvit_scores.append(_noisy_or([m for _, m, _ in rows]))
        detector_scores.append(_topk_mean([d for _, _, d in rows]))
    blend = 0.4 * _ranks(maxvit_scores) + 0.6 * _ranks(detector_scores)
    n = float(len(keys))

    out = results / "scores.csv"
    fields = [
        "Subject", "Accession", "nz", "n_scored", "gi_z",
        "maxvit_max_slice", "maxvit_score", "detector_score",
        "blend_rank", "blend_score",
    ]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, (sid, acc) in enumerate(keys):
            rec = studies[(sid, acc)]
            rows = sorted(rec["rows"])
            maxvit = [m for _, m, _ in rows]
            writer.writerow({
                "Subject": sid,
                "Accession": acc,
                "nz": rec["nz"],
                "n_scored": len(rows),
                "gi_z": " ".join(str(z) for z, _, _ in rows),
                "maxvit_max_slice": f"{max(maxvit):.6f}",
                "maxvit_score": f"{maxvit_scores[i]:.6f}",
                "detector_score": f"{detector_scores[i]:.6f}",
                "blend_rank": f"{blend[i]:.4f}",
                "blend_score": f"{(blend[i] / n):.6f}",
            })
    print(f"[agg] {len(keys)} studies -> {out}", flush=True)


if __name__ == "__main__":
    main()
