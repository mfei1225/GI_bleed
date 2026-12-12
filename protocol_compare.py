"""Extract CT acquisition factors that change how a series looks to the model.

Reads one DICOM header per series. Pixel data is not loaded. The CSV is the
result. The printed tables only group what was extracted.

    python protocol_compare.py \
        --images Internal=/data/internal/images \
        --images External=/data/external/images \
        --out headers.csv

Each --images value is a tree of <Subject>/<Accession>/CT/<Scan>/*.dcm.
The name before the equals sign is the institution. If you omit it, the
script uses InstitutionName from the header, then the folder name.

Contrast delay is acquisition time minus ContrastBolusStartTime, in seconds.
A negative gap is treated as a midnight wrap. Pass --calls to split the
summary by error type. That CSV needs Subject, Accession, and group
(for example fp, tp, tn, fn).
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

TAGS = [
    "InstitutionName",
    "ProtocolName",
    "SeriesDescription",
    "StudyDescription",
    "SliceThickness",
    "SpacingBetweenSlices",
    "ContrastBolusAgent",
    "ContrastBolusStartTime",
    "AcquisitionTime",
    "SeriesTime",
    "Manufacturer",
    "ManufacturerModelName",
    "ConvolutionKernel",
    "FilterType",
    "KVP",
    "Exposure",
    "XRayTubeCurrent",
    "CTDIvol",
    "ReconstructionDiameter",
    "PixelSpacing",
    "Rows",
    "Columns",
    "ImageType",
    "ImageOrientationPatient",
    "PatientPosition",
    "GantryDetectorTilt",
    "RescaleSlope",
    "RescaleIntercept",
    "ContrastBolusVolume",
    "ContrastFlowRate",
    "BodyPartExamined",
    "ScanOptions",
    "DerivationDescription",
    "LossyImageCompression",
    "SoftwareVersions",
    "AccessionNumber",
    "PatientID",
]


def _get(ds, name: str):
    try:
        return getattr(ds, name)
    except Exception:
        return None


def _text(ds, name: str) -> str:
    value = _get(ds, name)
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value)
    return str(value).strip()


def _float(ds, name: str) -> str:
    try:
        value = float(_get(ds, name))
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return f"{value:.4g}"


def _seconds(value: str) -> float | None:
    token = value.strip().split(".", 1)
    digits = token[0]
    if not digits.isdigit():
        return None
    digits = digits.zfill(6)
    if len(digits) < 6:
        return None
    sec = int(digits[0:2]) * 3600 + int(digits[2:4]) * 60 + int(digits[4:6])
    if len(token) == 2 and token[1][:6].isdigit():
        sec += float("0." + token[1][:6])
    return float(sec)


def _delay(start: str, acq: str) -> str:
    a = _seconds(acq)
    b = _seconds(start)
    if a is None or b is None:
        return ""
    gap = a - b
    if gap < -60:
        gap += 24 * 3600
    if gap < 0 or gap > 20 * 60:
        return ""
    return f"{gap:.1f}"


def _hint(text: str, pattern: str) -> str:
    return "yes" if re.search(pattern, text, re.I) else ""


def _pixel_spacing(ds) -> str:
    value = _get(ds, "PixelSpacing")
    if not value:
        return ""
    try:
        row, col = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError):
        return ""
    return f"{row:.4g}x{col:.4g}"


def _orientation(ds) -> str:
    value = _get(ds, "ImageOrientationPatient")
    if not value or len(value) < 6:
        return ""
    try:
        rx, ry, cx, cy = (float(value[0]), float(value[1]), float(value[3]), float(value[4]))
    except (TypeError, ValueError):
        return ""
    # Z component of the slice normal. Near 1 means an axial series.
    return "axial" if abs(rx * cy - ry * cx) > 0.9 else "not_axial"


def _phase(description: str, protocol: str) -> str:
    text = f"{description} {protocol}".lower()
    if re.search(r"without|non[-\s]?contrast|(^|[_\s/-])wo([_\s/-]|$)|w/o|(^|[_\s/-])c-([_\s/-]|$)", text):
        return "noncon"
    if re.search(r"delay|equilib|excret", text):
        return "delayed"
    if re.search(r"arter|cta|(^|[_\s/-])aorta([_\s/-]|$)", text):
        return "arterial"
    if re.search(r"venous|portal|(^|[_\s])(70|80|90)s([_\s]|$)|(^|[_\s/-])pv([_\s/-]|$)", text):
        return "venous"
    return ""


def _first_header(folder: Path):
    import pydicom

    tried = 0
    stack = [folder]
    while stack and tried < 6:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for path in entries:
            if path.name.startswith("."):
                continue
            if path.is_dir():
                stack.append(path)
                continue
            tried += 1
            try:
                return pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=TAGS)
            except Exception:
                pass
            if tried >= 6:
                return None
    return None


def _series_dirs(accession: Path) -> list[Path]:
    ct = accession / "CT"
    root = ct if ct.is_dir() else accession
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _institution(ds, fallback: str) -> str:
    name = _text(ds, "InstitutionName")
    if name and name.upper() not in {"ANONYMOUS", "ANON", "REMOVED", "NONE"}:
        return name
    return fallback


def _subject_keys(path: Path) -> set[str]:
    """Subject ids from a text file or a split JSON with labeled and controls."""
    text = path.read_text().strip()
    if text.startswith("{"):
        import json

        blob = json.loads(text)
        raw = []
        for key in ("labeled", "controls", "subjects"):
            raw.extend(blob.get(key) or [])
    else:
        raw = [line.split(",")[0].strip() for line in text.splitlines() if line.strip()]
        if raw and raw[0].lower() == "subject":
            raw = raw[1:]
    keys = set()
    for sid in raw:
        text_id = str(sid).strip()
        if not text_id:
            continue
        keys.add(text_id)
        if text_id.isdigit():
            keys.add(str(int(text_id)))
            keys.add(text_id.zfill(8))
    if not keys:
        raise SystemExit(f"No subject ids in {path}")
    return keys


def _keep_subject(name: str, keys: set[str] | None) -> bool:
    if keys is None:
        return True
    if name in keys:
        return True
    return name.isdigit() and str(int(name)) in keys


def scan(root: Path, fallback: str, subjects: set[str] | None = None, force_label: bool = False) -> list[dict]:
    rows = []
    if not root.is_dir():
        raise SystemExit(f"No image folder at {root}")
    for subject in sorted(p for p in root.iterdir() if p.is_dir()):
        if not _keep_subject(subject.name, subjects):
            continue
        for accession in sorted(p for p in subject.iterdir() if p.is_dir()):
            for series in _series_dirs(accession):
                ds = _first_header(series)
                if ds is None:
                    continue
                description = _text(ds, "SeriesDescription")
                protocol = _text(ds, "ProtocolName")
                image_type = _text(ds, "ImageType")
                names = " ".join((description, protocol, image_type, _text(ds, "DerivationDescription")))
                start = _text(ds, "ContrastBolusStartTime")
                acq = _text(ds, "AcquisitionTime") or _text(ds, "SeriesTime")
                rows.append({
                    "institution": fallback if force_label else _institution(ds, fallback),
                    "subject": subject.name,
                    "accession": accession.name,
                    "scan": series.name,
                    "protocol": protocol,
                    "series_description": description,
                    "study_description": _text(ds, "StudyDescription"),
                    "image_type": image_type,
                    "phase_hint": _phase(description, protocol),
                    "oral_contrast": _hint(names, r"\boral\b|po contrast|w/? ?oral"),
                    "virtual_noncontrast": _hint(names, r"\bvnc\b|virtual non|vue|water"),
                    "monoenergetic": _hint(names, r"\d+\s*kev|\bvmi\b|mono"),
                    "contrast_agent": _text(ds, "ContrastBolusAgent"),
                    "contrast_volume_ml": _float(ds, "ContrastBolusVolume"),
                    "contrast_flow_ml_s": _float(ds, "ContrastFlowRate"),
                    "slice_thickness_mm": _float(ds, "SliceThickness"),
                    "spacing_mm": _float(ds, "SpacingBetweenSlices"),
                    "pixel_spacing_mm": _pixel_spacing(ds),
                    "rows": _text(ds, "Rows"),
                    "columns": _text(ds, "Columns"),
                    "recon_diameter_mm": _float(ds, "ReconstructionDiameter"),
                    "kernel": _text(ds, "ConvolutionKernel"),
                    "sharp_kernel": _hint(_text(ds, "ConvolutionKernel"), r"bone|sharp|lung|edge|fc[5-9]|br[6-9]"),
                    "filter": _text(ds, "FilterType"),
                    "kvp": _float(ds, "KVP"),
                    "exposure_mas": _float(ds, "Exposure"),
                    "tube_current_ma": _float(ds, "XRayTubeCurrent"),
                    "ctdi_vol": _float(ds, "CTDIvol"),
                    "orientation": _orientation(ds),
                    "patient_position": _text(ds, "PatientPosition"),
                    "gantry_tilt_deg": _text(ds, "GantryDetectorTilt"),
                    "rescale_slope": _text(ds, "RescaleSlope"),
                    "rescale_intercept": _text(ds, "RescaleIntercept"),
                    "body_part": _text(ds, "BodyPartExamined"),
                    "scan_options": _text(ds, "ScanOptions"),
                    "lossy_compression": _text(ds, "LossyImageCompression"),
                    "manufacturer": _text(ds, "Manufacturer"),
                    "model": _text(ds, "ManufacturerModelName"),
                    "software": _text(ds, "SoftwareVersions"),
                    "bolus_start": start,
                    "acquisition_time": acq,
                    "delay_s": _delay(start, acq),
                })
    return rows


def _calls(path: Path) -> dict[tuple[str, str], str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        sid = fields.get("subject")
        acc = fields.get("accession")
        group = fields.get("group") or fields.get("call") or fields.get("error")
        if sid is None or acc is None or group is None:
            raise SystemExit(f"{path.name} needs Subject, Accession, and group")
        return {
            (row[sid].strip(), row[acc].strip()): row[group].strip().lower()
            for row in reader
            if row.get(sid, "").strip() and row.get(acc, "").strip()
        }


def _median(values: list[float]) -> str:
    if not values:
        return ""
    return f"{statistics.median(values):.4g}"


def _counts(values: list[str], limit: int = 4) -> str:
    tally: dict[str, int] = defaultdict(int)
    for value in values:
        if value:
            tally[value] += 1
    ranked = sorted(tally, key=lambda key: (-tally[key], key))
    return "; ".join(f"{key} ({tally[key]})" for key in ranked[:limit])


def summarize(rows: list[dict], key: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    out = []
    for name in sorted(groups):
        block = groups[name]
        studies = {(row["subject"], row["accession"]) for row in block}

        def delays(phase: str) -> list[float]:
            return [float(row["delay_s"]) for row in block if row["phase_hint"] == phase and row["delay_s"]]

        thick = [float(row["slice_thickness_mm"]) for row in block if row["slice_thickness_mm"]]
        out.append({
            "group": name,
            "studies": len(studies),
            "series": len(block),
            "thickness_mm": _counts([row["slice_thickness_mm"] for row in block]),
            "median_thickness_mm": _median(thick),
            "protocols": _counts([row["protocol"] for row in block]),
            "agents": _counts([row["contrast_agent"] for row in block]),
            "arterial_delay_s": _median(delays("arterial")),
            "venous_delay_s": _median(delays("venous")),
            "delayed_delay_s": _median(delays("delayed")),
            "n_with_delay": sum(row["delay_s"] != "" for row in block),
        })
    return out


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise SystemExit("No DICOM series were read")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    if not rows:
        print("  none")
        return
    fields = list(rows[0])
    print(",".join(fields))
    for row in rows:
        print(",".join(str(row[field]) for field in fields))


def _parse_images(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        return name.strip() or Path(path).name, Path(path)
    path = Path(value)
    return path.name, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", action="append", required=True, help="Image root, or Institution=/path/to/images")
    parser.add_argument("--subjects", default="", help="Subject ids to keep. Text file, or a split JSON with labeled and controls.")
    parser.add_argument("--force-label", action="store_true", help="Use the --images name even when InstitutionName is present.")
    parser.add_argument("--out", default="headers.csv", help="One row per series")
    parser.add_argument("--calls", default="", help="Optional CSV: Subject, Accession, group")
    parser.add_argument("--csv-only", action="store_true", help="Write the CSV and skip the summary tables.")
    args = parser.parse_args()

    subjects = _subject_keys(Path(args.subjects)) if args.subjects else None
    rows = []
    for value in args.images:
        name, root = _parse_images(value)
        found = scan(root, name, subjects, args.force_label)
        print(f"[headers] {name}: {len(found)} series in {root}", flush=True)
        rows.extend(found)
    calls = _calls(Path(args.calls)) if args.calls else {}
    for row in rows:
        row["group"] = calls.get((row["subject"], row["accession"]), "")
    _write(Path(args.out), rows)
    print(f"[headers] wrote {args.out}", flush=True)
    if args.csv_only:
        return
    _print("By institution", summarize(rows, "institution"))
    if calls:
        tagged = [row for row in rows if row["group"]]
        for row in tagged:
            row["institution_group"] = f"{row['institution']}|{row['group']}"
        _print("By institution and call", summarize(tagged, "institution_group"))


if __name__ == "__main__":
    main()
