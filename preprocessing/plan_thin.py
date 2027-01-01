"""Audit same-accession thin reconstructions. Never register or change images."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

import register_and_cache as reg
from catalog import load_series_csv, normalize_subject_id


def axial(folder):
    for path in Path(folder).iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
                "ImageOrientationPatient", "ImageType", "SeriesDescription"])
            orient = np.asarray(ds.ImageOrientationPatient, dtype=float)
        except (OSError, AttributeError, ValueError, pydicom.errors.InvalidDicomError):
            continue
        text = f"{getattr(ds, 'ImageType', '')} {getattr(ds, 'SeriesDescription', '')}".lower()
        return (abs(np.cross(orient[:3], orient[3:])[2]) > 0.9
                and not any(x in text for x in ("localizer", "scout", "mip", "reformat")))
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-root", required=True)
    p.add_argument("--series-csv", required=True)
    p.add_argument("--index", type=Path, required=True, help="Existing GI index keyed by subject, with acc and nz")
    p.add_argument("--slices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-thickness", type=float, default=1.25)
    args = p.parse_args()
    reg.IMG_ROOT = str(Path(args.image_root).resolve())
    series = load_series_csv(args.series_csv)
    selected, audit = [], []
    for subject, rec in json.loads(args.index.read_text()).items():
        sid, acc = normalize_subject_id(subject), str(rec["acc"])
        old = json.loads((args.slices / sid / acc / "ipp_map.json").read_text())
        dz = float(np.median(np.abs(np.diff(old["axial_positions_mm"]))))
        sub = series[(series.Subject == sid) & (series.Accession == acc)]
        usable = reg._usable_series(sid, acc, sub)
        allowed = {r["scan"] for r in usable if r["th"] and r["th"] <= args.max_thickness
                   and axial(reg.get_series_path(sid, acc, r["scan"]))}
        thin = sub[sub.Scan.isin(allowed)]
        plans = reg._complete_plans_for_accession(sid, acc, thin)
        best = max(plans, key=lambda r: r["reference_count"], default=None)
        n = best["reference_count"] if best else 0
        status = "no_complete_thin_trio"
        if best:
            status = "not_denser"
            if n > rec["nz"]:
                status = "candidate"
                for scan, phase in best["slot_assignments"].values():
                    selected.append(dict(Subject=sid, Accession=acc, Scan=scan, phase=phase))
        audit.append(dict(Subject=sid, Accession=acc, spacing_mm=round(dz, 4),
                          current_nz=rec["nz"], candidate_files=n, status=status,
                          reference=best["reference_phase"] if best else ""))
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(audit)
    df.to_csv(args.out / "audit.csv", index=False)
    pd.DataFrame(selected, columns=["Subject", "Accession", "Scan", "phase"]).to_csv(
        args.out / "candidate_series.csv", index=False)
    print(df.status.value_counts().to_string())
    print("Review phase identities, native spacing and coverage before registering in a new folder.")


if __name__ == "__main__":
    main()
