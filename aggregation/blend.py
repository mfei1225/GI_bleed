"""Fit only on MGB out-of-fold rows, or apply frozen models without labels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

FEATURES = ["detector_logit", "maxvit_logit", "detector_lse", "maxvit_lse",
            "axial_agreement", "joint_lesion"]


def key(row):
    return row["Subject"], row["Accession"]


def settings(row):
    return (float(row["step_mm"]), int(row["cap"]), float(row["temperature"]))


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fit(rows, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y = {key(r): int(r["y"]) for r in labels}
    if len(y) != len(labels) or set(y.values()) != {0, 1}:
        raise ValueError("Need unique binary training labels")
    if not rows or any(r["source"] != "oof" for r in rows):
        raise ValueError("Fitting requires training OOF exports, not test or site rows")
    models = []
    for config in sorted(set(map(settings, rows))):
        batch = [r for r in rows if settings(r) == config]
        if set(map(key, batch)) != set(y) or len(batch) != len(y):
            raise ValueError("OOF feature and training label keys must match exactly")
        x = np.array([[float(r[k]) for k in FEATURES] for r in batch])
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=1., max_iter=1000).fit(
            scaler.transform(x), [y[key(r)] for r in batch])
        coef = model.coef_[0] / scaler.scale_
        models.append(dict(settings=config, weights=dict(zip(FEATURES, coef.tolist())),
                           intercept=float(model.intercept_[0] - coef @ scaler.mean_),
                           n=len(batch), n_gi_masks=sum(int(r["gi_mask"]) for r in batch)))
    return models


def apply(rows, models):
    lookup = {tuple(m["settings"]): m for m in models}
    for row in rows:
        if row["source"] == "oof":
            raise ValueError("Use independent evaluation data for the frozen model")
        model = lookup[settings(row)]
        logit = model["intercept"] + sum(w * float(row[k]) for k, w in model["weights"].items())
        row["logistic_score"] = float(np.exp(-np.logaddexp(0., -logit)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fit-labels", type=Path)
    action.add_argument("--apply", type=Path)
    args = parser.parse_args()
    rows = read(args.features)
    if args.fit_labels:
        models = fit(rows, read(args.fit_labels))
        with args.out.open("x") as f:
            json.dump(models, f, indent=2, allow_nan=False)
    else:
        apply(rows, json.loads(args.apply.read_text()))
        with args.out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
