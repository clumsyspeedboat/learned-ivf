"""Curve arithmetic: recall-vs-work curves, work at a recall, recall at a work. Library only."""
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


# ---------------------------------------------------------------------------------------------------------
# Final run: paired bootstrap over test queries, verdicts with intervals, Holm (PLAN sections 5 and 9).
# ---------------------------------------------------------------------------------------------------------
N_BOOT = 1000
MIN_BAND_FINAL = 1.5
TIE_MARGIN = 0.005
NOT_SUPPORTED_HOLM = "NOT_SUPPORTED_HOLM"


def curve_delta(a, b, *, min_band: float = 1.10):
    """``matched_work_delta`` with the shared-band floor as a parameter (final run: 1.5)."""
    if not (len(a[0]) and len(b[0])):
        return NO_OVERLAP
    lo, hi = max(a[0][0], b[0][0]), min(a[0][-1], b[0][-1])
    if hi < min_band * lo:
        return NO_OVERLAP
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), 7))
    return float(np.mean([interp_recall(a, g) - interp_recall(b, g) for g in grid]))


def resample_counts(n_queries: int, n_boot: int, seed) -> np.ndarray:
    """(n_boot, n_queries) multiplicities of one shared set of bootstrap resamples (float32)."""
    rng = np.random.default_rng(seed)
    out = np.empty((int(n_boot), int(n_queries)), dtype=np.float32)
    for b in range(int(n_boot)):
        out[b] = np.bincount(rng.integers(0, n_queries, n_queries), minlength=n_queries)
    return out


def bootstrap_contrast(ops_a, ops_b, *, n_boot: int = N_BOOT, seed=0, targets=(0.90, 0.95),
                       min_band: float = MIN_BAND_FINAL) -> dict:
    """Paired bootstrap of A vs B on one (corpus, seed).

    ``ops_x`` = (work, per_query_recall): ``work`` has one value per operating point, ``per_query_recall`` has
    shape (n_ops, n_test_queries) with the same query order for A and B. The same resample of queries is used
    for both methods; the curves are rebuilt in every resample (work is the operating point's mean work).
    Returns the point estimates, 95% percentile intervals and one-sided p-values (share of resamples with
    dR <= 0, resp. >= 0, plus one over resamples plus one).
    """
    wa, ra = np.asarray(ops_a[0], dtype=float), np.asarray(ops_a[1], dtype=np.float32)
    wb, rb = np.asarray(ops_b[0], dtype=float), np.asarray(ops_b[1], dtype=np.float32)
    if ra.shape[1] != rb.shape[1]:
        raise ValueError("A and B must be evaluated on the same queries")
    n = ra.shape[1]
    point_a, point_b = make_curve(zip(wa, ra.mean(axis=1))), make_curve(zip(wb, rb.mean(axis=1)))
    point = curve_delta(point_a, point_b, min_band=min_band)
    out: dict = {"dR": point, "n_boot": int(n_boot), "WR": {}}
    for t in targets:
        out["WR"][t] = {"point": work_ratio_at_recall(point_a, point_b, t)}
    if isinstance(point, str):
        out.update(status=NO_OVERLAP, dR_ci=None, p_greater=None, p_less=None, n_valid=0)
        return out
    counts = resample_counts(n, n_boot, seed)
    mean_a, mean_b = counts @ ra.T / n, counts @ rb.T / n  # (n_boot, n_ops)
    deltas, ratios = [], {t: [] for t in targets}
    for b in range(int(n_boot)):
        ca, cb = make_curve(zip(wa, mean_a[b])), make_curve(zip(wb, mean_b[b]))
        d = curve_delta(ca, cb, min_band=min_band)
        if isinstance(d, str):
            continue
        deltas.append(d)
        for t in targets:
            r = work_ratio_at_recall(ca, cb, t)
            if not isinstance(r, str):
                ratios[t].append(r)
    deltas = np.asarray(deltas)
    nv = int(deltas.size)
    out["n_valid"] = nv
    out["dR_ci"] = (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))) if nv else None
    out["p_greater"] = (1 + int(np.sum(deltas <= 0))) / (nv + 1)
    out["p_less"] = (1 + int(np.sum(deltas >= 0))) / (nv + 1)
    for t in targets:
        r = np.asarray(ratios[t])
        out["WR"][t]["ci"] = (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if r.size else None
    out["status"] = "OK"
    return out


def verdict_ci(per_seed: list[dict], *, tie: float = TIE_MARGIN) -> str:
    """Verdict of one contrast on one corpus from its per-seed ``bootstrap_contrast`` results.

    SUPPORTED: seed-mean dR > +tie and every seed's interval excludes 0 (above); CONTRADICTED: symmetric;
    TIE: |seed-mean dR| <= tie; NO_OVERLAP: the shared band is under 1.5x in any seed; else INCONCLUSIVE.
    """
    if not per_seed or any(r["status"] == NO_OVERLAP for r in per_seed):
        return NO_OVERLAP
    mean = float(np.mean([r["dR"] for r in per_seed]))
    if mean > tie and all(r["dR_ci"][0] > 0 for r in per_seed):
        return SUPPORTED
    if mean < -tie and all(r["dR_ci"][1] < 0 for r in per_seed):
        return CONTRADICTED
    if abs(mean) <= tie:
        return TIE
    return INCONCLUSIVE


def combined_p(per_seed: list[dict], direction: str = "greater") -> float:
    """One p per (prediction, corpus): the maximum over seeds of the one-sided bootstrap p.

    direction: "greater" (A predicted better), "less" (A predicted worse) or "two-sided" (2 min(p_g, p_l), <= 1).
    """
    ps = []
    for r in per_seed:
        if r["status"] == NO_OVERLAP:
            return 1.0
        if direction == "greater":
            ps.append(r["p_greater"])
        elif direction == "less":
            ps.append(r["p_less"])
        elif direction == "two-sided":
            ps.append(min(1.0, 2.0 * min(r["p_greater"], r["p_less"])))
        else:
            raise ValueError(f"unknown direction {direction!r}")
    return max(ps)


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    """Holm's step-down correction. Returns {key: (adjusted_p, rejected)}; adjusted p is monotone and <= 1."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], str(kv[0])))
    m = len(items)
    out, running = {}, 0.0
    still_rejecting = True
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        still_rejecting = still_rejecting and p <= alpha / (m - i)
        out[key] = (running, still_rejecting)
    return out


def confirmed(verdict: str, holm_rejected: bool) -> str:
    """A prediction is reported SUPPORTED only if its verdict and its Holm-adjusted test both say so."""
    if verdict == SUPPORTED and not holm_rejected:
        return NOT_SUPPORTED_HOLM
    return verdict
