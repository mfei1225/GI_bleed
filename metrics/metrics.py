"""Score a finished run. Does not fit a threshold on the evaluated studies.

    python metrics.py --scores /data/site/results/scores.csv --labels labels.csv

`labels.csv` needs Subject and label. 1 is bleed, 0 is control.
Every study must have the same `n_scored` when the scores were written with a slice cap.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise SystemExit("Need both bleeds and controls")
    wins = (pos[:, None] > neg[None, :]).astype(np.float64)
    ties = (pos[:, None] == neg[None, :]).astype(np.float64)
    return float((wins + 0.5 * ties).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", required=True, help="scores.csv from aggregation")
    parser.add_argument("--labels", required=True, help="CSV with Subject and label")
    parser.add_argument("--out", default="", help="Optional JSON summary")
    args = parser.parse_args()

    labels = {}
    with Path(args.labels).open(newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["Subject"].strip()] = int(row["label"])
    rows = []
    with Path(args.scores).open(newline="") as handle:
        for row in csv.DictReader(handle):
            sid = row["Subject"].strip()
            if sid not in labels:
                continue
            rows.append(row)
    if len(rows) != len(labels):
        raise SystemExit(f"Matched {len(rows)} scored studies to {len(labels)} labels")
    counts = {int(row["n_scored"]) for row in rows}
    y = np.array([labels[row["Subject"].strip()] for row in rows])
    summary = {
        "n": len(rows),
        "n_bleed": int(y.sum()),
        "n_scored": sorted(counts),
        "equal_slices": len(counts) == 1,
        "auc": {
            "maxvit": _auc(y, np.array([float(row["maxvit_score"]) for row in rows])),
            "detector": _auc(y, np.array([float(row["detector_score"]) for row in rows])),
            "blend": _auc(y, np.array([float(row["blend_score"]) for row in rows])),
        },
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
