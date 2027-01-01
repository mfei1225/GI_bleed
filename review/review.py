"""Review dashboard for a finished GI-bleed scoring run.

Point it at the results folder from inference (and aggregation, if you ran it)
and at the preprocessing folder that holds the slice DICOMs.

    python review.py --results /data/site/results --data /data/site/preprocessed

Then open the printed URL. The page is a scatter of the cohort, and clicking
a point opens that study.

Reads
  results/slices.csv     one row per scored slice (required)
  results/boxes.csv      detector boxes, original slice pixels (optional)
  results/scores.csv     one row per study (optional; computed if missing)
  <data>/slices/         registered DICOMs, so the boxes land on the scan
  <data>/gi_occupancy.json
                         used only when scores.csv is absent

Labels and reports are optional and are not in the model output:

    --labels labels.csv     columns Subject, label (1 bleed, 0 control)
    --reports reports.csv   columns Accession, report
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
from collections import OrderedDict, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import numpy as np

PHASES = ("Venous", "NonCon", "Arterial")
W_MAX = 0.4
TOP_M = 8
TOP_D = 10
HTML_PATH = Path(__file__).with_name("index.html")


def _num(text: str) -> float | None:
    text = (text or "").strip()
    if not text:
        return None
    return float(text)


def _ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    out = np.empty(len(values), dtype=np.float64)
    out[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    return out


def _noisy_or(scores: list[float]) -> float:
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    if s.size == 0:
        return 0.0
    s = np.sort(s)[-min(TOP_M, s.size) :]
    return float(1.0 - np.prod(1.0 - s))


def _cap_rows(rows: list, cap: int) -> list:
    rows = sorted(rows)
    if cap and len(rows) > cap:
        idx = np.linspace(0, len(rows) - 1, cap).round().astype(int)
        rows = [rows[i] for i in idx]
    return rows


def _topk_mean(scores: list[float], k: int = TOP_D) -> float:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return 0.0
    return float(np.sort(s)[-min(k, s.size) :].mean())


def _topk(pairs: list[tuple[int, float]], k: int) -> list[list[float]]:
    ordered = sorted(pairs, key=lambda t: (-t[1], t[0]))[:k]
    return [[int(z), round(float(s), 6)] for z, s in ordered]


def _peak(pairs: list[tuple[int, float]], fallback: int) -> int:
    if not pairs:
        return int(fallback)
    return int(max(pairs, key=lambda t: (t[1], -t[0]))[0])


def _clean_id(text: str) -> str:
    text = (text or "").strip()
    if text.endswith(".0") and text[:-2].replace("-", "").isdigit():
        return text[:-2]
    return text


def _read_csv(path: Path, columns: set[str]) -> list[dict]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = columns - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path.name} is missing columns: {sorted(missing)}")
        return list(reader)


def load_slices(path: Path) -> dict[tuple[str, str], dict]:
    rows = _read_csv(path, {"Subject", "Accession", "z", "maxvit_prob", "detector_score"})
    studies: dict[tuple[str, str], dict] = {}
    for row in rows:
        sid = row["Subject"].strip()
        acc = row["Accession"].strip()
        if not sid:
            continue
        rec = studies.setdefault((sid, acc), {"nz": 0, "rows": []})
        z = int(row["z"])
        nz = _num(row.get("nz", ""))
        if nz is not None:
            rec["nz"] = max(rec["nz"], int(nz))
        rec["nz"] = max(rec["nz"], z + 1)
        rec["rows"].append((z, _num(row.get("maxvit_prob", "")), _num(row.get("detector_score", ""))))
    if not studies:
        raise SystemExit(f"No studies in {path}")
    for rec in studies.values():
        by_z = {}
        for z, prob, det in rec["rows"]:
            by_z[z] = (z, prob, det)
        rec["rows"] = [by_z[z] for z in sorted(by_z)]
    return studies


def load_scores(path: Path) -> dict[tuple[str, str], dict]:
    rows = _read_csv(
        path,
        {
            "Subject", "Accession", "maxvit_score", "detector_score",
            "blend_rank", "blend_score",
        },
    )
    out = {}
    for row in rows:
        sid = row["Subject"].strip()
        acc = row["Accession"].strip()
        gi = [int(z) for z in row.get("gi_z", "").split() if z.strip()]
        out[(sid, acc)] = {
            "s_max": float(row["maxvit_score"]),
            "s_det": float(row["detector_score"]),
            "s_blend": float(row["blend_rank"]),
            "rescale_b": float(row["blend_score"]),
            "gi": gi,
            "nz": int(float(row["nz"])) if (row.get("nz") or "").strip() else 0,
        }
    return out


def load_gi(path: Path) -> dict[str, set[int]]:
    raw = json.loads(path.read_text())
    out = {}
    for sid, rec in raw.items():
        if rec and rec.get("gi_z"):
            out[str(sid)] = {int(z) for z in rec["gi_z"]}
    if not out:
        raise SystemExit(f"No gi_z lists in {path}")
    return out


def _label_value(text: str) -> int | None:
    token = text.strip().lower()
    if token in {"1", "bleed", "positive", "pos", "yes", "true", "case"}:
        return 1
    if token in {"0", "control", "negative", "neg", "no", "false"}:
        return 0
    return None


def load_labels(path: Path) -> dict[tuple[str, str], int]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = {name.strip(): name for name in (reader.fieldnames or [])}
        sid_col = fields.get("Subject") or fields.get("subject") or fields.get("sid")
        label_col = None
        for name in ("label", "Label", "y", "bleed", "class"):
            if name in fields:
                label_col = fields[name]
                break
        if sid_col is None or label_col is None:
            raise SystemExit(f"{path.name} needs a Subject column and a label column")
        acc_col = fields.get("Accession") or fields.get("accession")
        out = {}
        for row in reader:
            y = _label_value(row.get(label_col, ""))
            if y is None:
                continue
            sid = _clean_id(row[sid_col])
            acc = _clean_id(row[acc_col]) if acc_col else ""
            out[(sid, acc)] = y
        return out


def lookup_label(labels: dict[tuple[str, str], int], sid: str, acc: str) -> int | None:
    if (sid, acc) in labels:
        return labels[(sid, acc)]
    if (sid, "") in labels:
        return labels[(sid, "")]
    return None


def load_reports(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = {name.strip(): name for name in (reader.fieldnames or [])}
        acc_col = fields.get("Accession") or fields.get("accession") or fields.get("Accession Number")
        text_col = None
        for name in ("report", "Report", "Report Text", "text"):
            if name in fields:
                text_col = fields[name]
                break
        if acc_col is None or text_col is None:
            raise SystemExit(f"{path.name} needs an Accession column and a report column")
        return {
            _clean_id(row[acc_col]): (row.get(text_col) or "").strip()
            for row in reader
            if row.get(acc_col, "").strip()
        }


def load_boxes(path: Path) -> dict[tuple[str, str, int], list]:
    """One fold per slice: the fold with the highest box, then its top 8 boxes."""
    rows = _read_csv(
        path,
        {"Subject", "Accession", "z", "fold", "score", "x_min", "y_min", "x_max", "y_max"},
    )
    grouped: dict[tuple[str, str, int], dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["Subject"].strip(), row["Accession"].strip(), int(row["z"]))
        grouped[key][int(row["fold"])].append(row)
    chosen = {}
    for key, folds in grouped.items():
        best = max(folds, key=lambda fold: (max(float(b["score"]) for b in folds[fold]), -fold))
        top = sorted(folds[best], key=lambda b: -float(b["score"]))[:8]
        chosen[key] = [
            [
                round(float(b["x_min"]), 1),
                round(float(b["y_min"]), 1),
                round(float(b["x_max"]), 1),
                round(float(b["y_max"]), 1),
                round(float(b["score"]), 4),
            ]
            for b in top
        ]
    return chosen


def slice_root(data: Path | None) -> Path | None:
    if data is None:
        return None
    nested = data / "slices"
    if nested.is_dir():
        return nested
    return data


def _shape(study: Path) -> tuple[int, int]:
    import pydicom

    folder = study / "Venous"
    files = sorted(folder.glob("*.dcm")) if folder.is_dir() else []
    if not files:
        return 512, 512
    ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
    return int(getattr(ds, "Rows", 512) or 512), int(getattr(ds, "Columns", 512) or 512)


def build_catalog(
    results: Path,
    data: Path | None,
    labels_path: Path | None,
    reports_path: Path | None,
    gi_path: Path | None,
    cap: int = 0,
) -> dict:
    slices_path = results / "slices.csv"
    if not slices_path.is_file():
        raise SystemExit(f"No slices.csv in {results}. Inference writes that file.")
    studies = load_slices(slices_path)
    scores_path = results / "scores.csv"
    saved = load_scores(scores_path) if scores_path.is_file() else None
    gi_of = load_gi(gi_path) if gi_path is not None and gi_path.is_file() else None
    labels = load_labels(labels_path) if labels_path else {}
    reports = load_reports(reports_path) if reports_path else {}
    box_path = results / "boxes.csv"
    boxes = load_boxes(box_path) if box_path.is_file() else {}
    root = slice_root(data)

    if saved is not None:
        keys = [key for key in saved if key in studies]
        missing = [key for key in saved if key not in studies]
        if missing:
            print(f"[review] {len(missing)} studies are in scores.csv but not slices.csv", flush=True)
        if not keys:
            raise SystemExit("scores.csv does not match any study in slices.csv")
    else:
        keys = sorted(studies)

    computed_max = []
    computed_det = []
    gi_sets = []
    for sid, acc in keys:
        rows = studies[(sid, acc)]["rows"]
        if saved is not None and saved[(sid, acc)]["gi"]:
            gi = set(saved[(sid, acc)]["gi"])
        elif gi_of is not None and sid in gi_of:
            gi = gi_of[sid]
        else:
            gi = {z for z, _, _ in rows}
        gi_sets.append(gi)
        use = [row for row in rows if row[0] in gi] or list(rows)
        use = _cap_rows(use, cap)
        computed_max.append(_noisy_or([m for _, m, _ in use if m is not None]))
        computed_det.append(_topk_mean([d for _, _, d in use if d is not None]))

    if saved is not None:
        maxvit_scores = [saved[key]["s_max"] for key in keys]
        detector_scores = [saved[key]["s_det"] for key in keys]
        worst_m = max(abs(a - b) for a, b in zip(maxvit_scores, computed_max))
        worst_d = max(abs(a - b) for a, b in zip(detector_scores, computed_det))
        print(f"[review] scores.csv vs slices, max abs diff maxvit {worst_m:.3e} detector {worst_d:.3e}", flush=True)
    else:
        maxvit_scores = computed_max
        detector_scores = computed_det

    rank_m = _ranks(maxvit_scores)
    rank_d = _ranks(detector_scores)
    blend = W_MAX * rank_m + (1.0 - W_MAX) * rank_d
    n = len(keys)
    seen = set()
    duplicate = set()
    for sid, _acc in keys:
        if sid in seen:
            duplicate.add(sid)
        seen.add(sid)

    patients = []
    n_images = 0
    for i, (sid, acc) in enumerate(keys):
        rec = studies[(sid, acc)]
        gi = gi_sets[i]
        rows = sorted(rec["rows"], key=lambda t: t[0])
        zd = {z: d for z, _, d in rows if d is not None}
        zm = {z: m for z, m, _ in rows if m is not None}
        gi_d = [(z, zd[z]) for z in zd if z in gi] or list(zd.items())
        gi_m = [(z, zm[z]) for z in zm if z in gi] or list(zm.items())
        zs = [z for z, _, _ in rows]
        nz = rec["nz"]
        if saved is not None and saved[(sid, acc)]["nz"]:
            nz = max(nz, saved[(sid, acc)]["nz"])
        if zs:
            nz = max(nz, zs[-1] + 1)
        nz = max(nz, 1)
        part_d = (1.0 - W_MAX) * float(rank_d[i])
        part_m = W_MAX * float(rank_m[i])
        if part_d >= part_m:
            driver, drive_z = "detector", _peak(gi_d, 0)
        else:
            driver, drive_z = "maxvit", _peak(gi_m, 0)
        study = (root / sid / acc) if root is not None else None
        has_image = bool(study is not None and study.is_dir())
        n_images += int(has_image)
        rows_px, cols_px = _shape(study) if has_image else (512, 512)
        y = lookup_label(labels, sid, acc)
        s_blend = float(saved[(sid, acc)]["s_blend"]) if saved is not None else float(blend[i])
        rescale_b = float(saved[(sid, acc)]["rescale_b"]) if saved is not None else float(blend[i]) / n
        box_map = {
            str(z): boxes[(sid, acc, z)]
            for z in zs
            if (sid, acc, z) in boxes
        }
        patients.append(
            {
                "sid": sid if sid not in duplicate else f"{sid}::{acc}",
                "subject": sid,
                "acc": acc,
                "y": y,
                "nz": int(nz),
                "rows": rows_px,
                "cols": cols_px,
                "s_det": float(detector_scores[i]),
                "s_max": float(maxvit_scores[i]),
                "s_blend": s_blend,
                "rank_d": int(rank_d[i]),
                "rank_m": int(rank_m[i]),
                "rescale_d": float(rank_d[i]) / n,
                "rescale_m": float(rank_m[i]) / n,
                "rescale_b": rescale_b,
                "part_d": part_d,
                "part_m": part_m,
                "driver": driver,
                "drive_z": int(drive_z),
                "top_d": _topk(gi_d, TOP_D),
                "top_m": _topk(gi_m, TOP_M),
                "z": zs,
                "d": [None if d is None else round(float(d), 6) for _, _, d in rows],
                "p": [None if m is None else round(float(m), 6) for _, m, _ in rows],
                "gi": sorted(int(z) for z in gi),
                "boxes": box_map,
                "report": reports.get(acc, ""),
            }
        )

    n_bleed = sum(p["y"] == 1 for p in patients)
    n_labeled = sum(p["y"] is not None for p in patients)
    print(
        f"[review] {n} studies, images {n_images}/{n}, "
        f"boxes {'yes' if boxes else 'no'}, labels {n_labeled}/{n}",
        flush=True,
    )
    return {
        "meta": {
            "n": n,
            "n_bleed": n_bleed,
            "n_control": n_labeled - n_bleed,
            "labeled": n_labeled > 0,
            "has_reports": any(p["report"] for p in patients),
            "has_images": n_images > 0,
            "w_maxvit": W_MAX,
            "w_detector": 1.0 - W_MAX,
            "maxvit": "noisy-OR of the highest 8 GI-slice probabilities",
            "detector": "mean of the highest 10 GI-slice scores",
            "blend": "0.4 * rank(MaxViT) + 0.6 * rank(detector), rank 1 = lowest",
            "rescale_patient": "cohort rank / n",
            "rescale_slice": "-log10(1 - score)",
        },
        "patients": patients,
    }


class Renderer:
    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.cache: OrderedDict[tuple[str, str, int, str], bytes] = OrderedDict()
        self.lock = threading.Lock()

    def jpeg(self, subject: str, acc: str, z: int, phase: str) -> bytes | None:
        if self.root is None or phase not in PHASES:
            return None
        key = (subject, acc, int(z), phase)
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
                return hit
            made = self._render(subject, acc, int(z), phase)
            if made is None:
                return None
            self.cache[key] = made
            while len(self.cache) > 192:
                self.cache.popitem(last=False)
            return made

    def _render(self, subject: str, acc: str, z: int, phase: str) -> bytes | None:
        path = self.root / subject / acc / phase / f"{z:04d}.dcm"
        if not path.is_file():
            return None
        import pydicom
        from PIL import Image

        ds = pydicom.dcmread(str(path))
        hu = ds.pixel_array.astype(np.float32)
        hu = hu * float(getattr(ds, "RescaleSlope", 1) or 1)
        hu = hu + float(getattr(ds, "RescaleIntercept", 0) or 0)
        if hu.ndim != 2:
            return None
        shown = np.clip((hu - (-160.0)) / (240.0 - (-160.0)), 0.0, 1.0)
        im = Image.fromarray((shown * 255.0).astype(np.uint8), mode="L")
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return buf.getvalue()


def serve(catalog: dict, root: Path | None, host: str, port: int) -> None:
    by_study = {(p["subject"], p["acc"]): p for p in catalog["patients"]}
    renderer = Renderer(root)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            msg = fmt % args
            if " /img/" in msg:
                return
            print(f"[review] {self.address_string()} {msg}", flush=True)

        def _send(self, code: int, body: bytes, content_type: str, cache: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = unquote(self.path.split("?", 1)[0])
            try:
                if path in ("/", "/index.html"):
                    self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8", "no-cache")
                    return
                if path == "/api/catalog":
                    self._send(200, json.dumps(catalog).encode(), "application/json", "no-cache")
                    return
                if path.startswith("/img/"):
                    parts = [unquote(p) for p in path.strip("/").split("/")]
                    if len(parts) != 5 or not parts[4].endswith(".jpg"):
                        self._send(404, b"not found", "text/plain", "no-cache")
                        return
                    _, subject, acc, z_s, filename = parts
                    phase = filename[:-4]
                    if subject in ("", ".", "..") or acc in ("", ".", "..") or phase not in PHASES or not z_s.isdigit():
                        self._send(404, b"not found", "text/plain", "no-cache")
                        return
                    patient = by_study.get((subject, acc))
                    if patient is None or int(z_s) < 0 or int(z_s) >= int(patient["nz"]):
                        self._send(404, b"not found", "text/plain", "no-cache")
                        return
                    made = renderer.jpeg(subject, acc, int(z_s), phase)
                    if made is None:
                        self._send(404, b"not found", "text/plain", "no-cache")
                        return
                    self._send(200, made, "image/jpeg", "public, max-age=86400")
                    return
                self._send(404, b"not found", "text/plain", "no-cache")
            except Exception as exc:
                print(f"[review] {path} {type(exc).__name__}: {exc}", flush=True)
                try:
                    self._send(500, f"error: {type(exc).__name__}".encode(), "text/plain", "no-cache")
                except Exception:
                    pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"[review] Open http://{host}:{port}/", flush=True)
    if host in ("0.0.0.0", "::"):
        print(f"[review] From another machine use this host's address and port {port}", flush=True)
    httpd.serve_forever()


def _find_gi(data: Path | None, explicit: str) -> Path | None:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"No GI occupancy file at {path}")
        return path
    if data is not None and (data / "gi_occupancy.json").is_file():
        return data / "gi_occupancy.json"
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="Folder with slices.csv, and boxes.csv and scores.csv if you have them")
    p.add_argument("--data", default="", help="Preprocessing folder (the one inference was given). Needed to show the scan.")
    p.add_argument("--gi", default="", help="gi_occupancy.json. Default: <data>/gi_occupancy.json. Ignored when scores.csv exists.")
    p.add_argument("--cap", type=int, default=0, help="Same GI slice count used by aggregation. Ignored when scores.csv exists.")
    p.add_argument("--labels", default="", help="Optional CSV: Subject, label. 1 is bleed, 0 is control.")
    p.add_argument("--reports", default="", help="Optional CSV: Accession, report.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    results = Path(args.results)
    data = Path(args.data) if args.data else None
    if data is not None and not data.exists():
        raise SystemExit(f"No preprocessing folder at {data}")
    if data is not None:
        try:
            import pydicom  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            raise SystemExit("Showing the scans needs pydicom and pillow. Run: pip install -r requirements.txt")
    for label, text in (("--labels", args.labels), ("--reports", args.reports)):
        if text and not Path(text).is_file():
            raise SystemExit(f"{label} file not found: {text}")
    catalog = build_catalog(
        results,
        data,
        Path(args.labels) if args.labels else None,
        Path(args.reports) if args.reports else None,
        _find_gi(data, args.gi),
        args.cap,
    )
    serve(catalog, slice_root(data), args.host, args.port)


if __name__ == "__main__":
    main()
