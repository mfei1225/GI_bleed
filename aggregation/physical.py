"""Physical sampling and exam-level features. No labels or cohort ranks."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Box(NamedTuple):
    fold: int
    score: float
    xyxy: tuple[float, float, float, float]


def positions(ipp, nz):
    a = np.asarray(ipp["axial_positions_mm"], dtype=float)
    if a.shape != (nz,) or nz < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid axial positions or inconsistent slice count")
    if not (np.all(np.diff(a) > 0) or np.all(np.diff(a) < 0)):
        raise ValueError("Positions must be strictly monotonic")
    return np.abs(a - a[0])


def sample(mm, gi, step, cap=None):
    """Nearest acquired center per target; no duplicate or synthesized slices."""
    z = np.array(sorted(gi), dtype=int)
    if not len(z) or z[0] < 0 or z[-1] >= len(mm):
        raise ValueError("Invalid GI slice indices")
    if step:
        if not np.isfinite(step) or step < 0.1:
            raise ValueError("Use 0 (native) or a step of at least 0.1 mm")
        grid = np.arange(mm[z[0]], mm[z[-1]] + 1e-6, step)
        right = np.searchsorted(mm, grid).clip(1, len(mm) - 1)
        nearest = np.where(mm[right] - grid < grid - mm[right - 1], right, right - 1)
        z = np.intersect1d(z, nearest)
    if cap is not None:
        if cap < 2:
            raise ValueError("Slice cap must be at least two")
        if len(z) > cap:
            z = z[np.linspace(0, len(z) - 1, cap).round().astype(int)]
    return z


def iou(a, b):
    x, y, r, s = a
    u, v, w, h = b
    inter = max(0., min(r, w) - max(x, u)) * max(0., min(s, h) - max(y, v))
    return inter / ((r - x) * (s - y) + (w - u) * (h - v) - inter) if inter else 0.


def evidence(boxes, nfold):
    """Keep a maximum and the strongest spatially matched mean across folds."""
    peak = max((b.score for b in boxes), default=0.)
    if nfold == 1 or not boxes:
        return peak, peak
    consensus = 0.
    for anchor in boxes:
        votes = {}
        for b in boxes:
            if iou(anchor.xyxy, b.xyxy) >= 0.3:
                votes[b.fold] = max(votes.get(b.fold, 0.), b.score)
        consensus = max(consensus, sum(votes.values()) / nfold)
    return peak, consensus


def lesion_score(zs, mm, boxes, probs, width=10., max_gap=5.1):
    """Greedy same-location tracks on consecutive centers in a physical window.

    Require two centers. Unsupported positions inside the window contribute
    zero. The classifier has axial but not in-plane localization.
    """
    best, joint = 0., 0.
    for i, z in enumerate(zs[:-1]):
        if not boxes.get(z):
            continue
        end = np.searchsorted(mm[zs], mm[z] + width + 1e-6, side="right")
        for b in boxes[z]:
            last, total, paired = b, b.score, b.score * probs[z]
            for j in range(i + 1, end):
                other = zs[j]
                if mm[other] - mm[zs[j - 1]] > max_gap:
                    break
                match = max((c for c in boxes.get(other, ()) if iou(last.xyxy, c.xyxy) >= .2),
                            key=lambda c: c.score, default=None)
                if match is None:
                    break
                total += match.score
                paired += match.score * probs[other]
                best = max(best, total / (end - i))
                joint = max(joint, paired / (end - i))
                last = match
    return best, joint


def pooled(values, k, temperature):
    a = np.clip(values, 1e-6, 1 - 1e-6)
    logits = np.log(a) - np.log1p(-a)
    peak = logits.max()
    lse = peak + temperature * np.log(np.exp((logits - peak) / temperature).mean())
    return np.sort(logits)[-k:].mean(), lse


def score(zs, mm, boxes, probs, votes, temperature):
    m = np.array([probs[z] for z in zs])
    d, consensus = np.array([votes[z] for z in zs]).T
    dt, dl = pooled(d, 10, temperature)
    mt, ml = pooled(m, 8, temperature)
    lesion, joint = lesion_score(zs, mm, boxes, probs)
    return dict(n_scored=len(zs), detector_top10=np.sort(d)[-10:].mean(),
                consensus_top10=np.sort(consensus)[-10:].mean(),
                maxvit_noisy8=1. - np.prod(1. - np.sort(m)[-8:]),
                detector_logit=dt, maxvit_logit=mt, detector_lse=dl, maxvit_lse=ml,
                axial_agreement=np.sort(m * d)[-5:].mean(), lesion=lesion, joint_lesion=joint)
