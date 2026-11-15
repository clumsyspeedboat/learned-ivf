"""Curve arithmetic of docs/EXPERIMENTS.md section 5. Library only."""
from __future__ import annotations

import math

import numpy as np

NO_OVERLAP = "NO_OVERLAP"
UNREACHED = "UNREACHED"
SUPPORTED, CONTRADICTED, TIE, INCONCLUSIVE = "SUPPORTED", "CONTRADICTED", "TIE", "INCONCLUSIVE"


def make_curve(points):
    """points: iterable of (work, recall). Sorted by work, recall made monotone (running max)."""
    best: dict[float, float] = {}
    for w, r in points:
        if w is None or r is None or not (w > 0) or math.isnan(w) or math.isnan(r):
            continue
        best[float(w)] = max(best.get(float(w), -1.0), float(r))
    ws = sorted(best)
    rs = np.maximum.accumulate([best[w] for w in ws]) if ws else []
    return np.array(ws, dtype=float), np.array(rs, dtype=float)


def interp_recall(curve, w):
    """Recall at work w: linear in log(w); None outside the curve's own range."""
    ws, rs = curve
    if len(ws) == 0 or w < ws[0] * (1 - 1e-12) or w > ws[-1] * (1 + 1e-12):
        return None
    if len(ws) == 1:
        return float(rs[0])
    return float(np.interp(math.log(w), np.log(ws), rs))


def matched_work_delta(a, b):
    """Mean of r_A(g) - r_B(g) over 7 log-spaced works in the overlap, or NO_OVERLAP."""
    lo = max(a[0][0], b[0][0]) if len(a[0]) and len(b[0]) else None
    hi = min(a[0][-1], b[0][-1]) if len(a[0]) and len(b[0]) else None
    if lo is None or hi < 1.10 * lo:
        return NO_OVERLAP
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), 7))
    diffs = [interp_recall(a, g) - interp_recall(b, g) for g in grid]
    return float(np.mean(diffs))


def work_at_recall(curve, target):
    """Work where the curve first reaches `target` (inverse interpolation in log work), or None."""
    ws, rs = curve
    if len(ws) == 0 or rs[-1] < target:
        return None
    i = int(np.argmax(rs >= target))
    if i == 0 or rs[i] == target:
        return float(ws[i])
    r0, r1 = rs[i - 1], rs[i]
    f = (target - r0) / (r1 - r0)
    return float(math.exp(math.log(ws[i - 1]) + f * (math.log(ws[i]) - math.log(ws[i - 1]))))


def work_ratio_at_recall(a, b, target):
    wa, wb = work_at_recall(a, target), work_at_recall(b, target)
    if wa is None or wb is None:
        return UNREACHED
    return wa / wb


def verdict(deltas):
    """deltas: per-seed dR values (floats). SUPPORTED / CONTRADICTED / TIE / INCONCLUSIVE."""
    vals = [d for d in deltas if not isinstance(d, str)]
    if not vals:
        return INCONCLUSIVE
    if all(d > 0.005 for d in vals):
        return SUPPORTED
    if all(d < -0.005 for d in vals):
        return CONTRADICTED
    if abs(sum(vals) / len(vals)) <= 0.005 and all(abs(d) <= 0.01 for d in vals):
        return TIE
    return INCONCLUSIVE
