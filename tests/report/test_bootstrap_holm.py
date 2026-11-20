"""Paired bootstrap, verdicts with intervals and Holm on toy curves with known answers."""
from __future__ import annotations

import numpy as np
import pytest

from report import curves as C

N = 2000


def _ops(levels, works, seed, n=N):
    """Per-query recall (n_ops, n) with the given mean at each operating point (Bernoulli draws)."""
    rng = np.random.default_rng(seed)
    return np.asarray(works, dtype=float), np.stack([(rng.random(n) < p).astype(np.float32) for p in levels])


WORKS = [100, 200, 400, 800, 1600]
BASE = [0.55, 0.70, 0.82, 0.90, 0.95]


def test_point_estimate_and_interval_for_a_known_gap():
    a = _ops([p + 0.05 for p in BASE], WORKS, 1)
    b = _ops(BASE, WORKS, 2)
    r = C.bootstrap_contrast(a, b, n_boot=300, seed=7)
    assert r["status"] == "OK" and 0.03 < r["dR"] < 0.07
    lo, hi = r["dR_ci"]
    assert 0 < lo < r["dR"] < hi
    assert r["p_greater"] < 0.01 and r["p_less"] > 0.9
    assert r["WR"][0.90]["point"] < 1.0  # A reaches 0.90 with less work than B
    assert r["WR"][0.90]["ci"][0] <= r["WR"][0.90]["point"] <= r["WR"][0.90]["ci"][1]


def test_identical_curves_give_a_tie_with_an_interval_around_zero():
    a = _ops(BASE, WORKS, 3)
    r = C.bootstrap_contrast(a, a, n_boot=200, seed=1)
    assert r["dR"] == 0.0 and r["dR_ci"] == (0.0, 0.0)  # the same resample is used for A and B
    assert C.verdict_ci([r, r, r]) == C.TIE


def test_same_resample_for_both_methods_and_seeded():
    a, b = _ops(BASE, WORKS, 4), _ops(BASE, WORKS, 5)
    r1 = C.bootstrap_contrast(a, b, n_boot=100, seed=11)
    r2 = C.bootstrap_contrast(a, b, n_boot=100, seed=11)
    assert r1["dR_ci"] == r2["dR_ci"] and r1["p_greater"] == r2["p_greater"]
    assert (C.resample_counts(50, 10, 3) == C.resample_counts(50, 10, 3)).all()
    assert (C.resample_counts(50, 10, 3).sum(axis=1) == 50).all()


def test_no_overlap_when_the_shared_work_band_is_under_one_and_a_half():
    a = _ops(BASE[:2], [100, 120], 6)
    b = _ops(BASE[2:4], [110, 125], 7)
    r = C.bootstrap_contrast(a, b, n_boot=50, seed=1)
    assert r["status"] == C.NO_OVERLAP and C.verdict_ci([r]) == C.NO_OVERLAP


def test_verdicts():
    def res(d, lo, hi):
        return {"status": "OK", "dR": d, "dR_ci": (lo, hi)}

    assert C.verdict_ci([res(0.03, 0.01, 0.05)] * 3) == C.SUPPORTED
    assert C.verdict_ci([res(0.03, 0.01, 0.05), res(0.03, -0.001, 0.06), res(0.03, 0.01, 0.05)]) == C.INCONCLUSIVE
    assert C.verdict_ci([res(-0.03, -0.05, -0.01)] * 3) == C.CONTRADICTED
    assert C.verdict_ci([res(0.004, -0.01, 0.02)] * 3) == C.TIE
    assert C.verdict_ci([res(0.03, 0.01, 0.05), {"status": C.NO_OVERLAP}]) == C.NO_OVERLAP


def test_combined_p_is_the_maximum_over_seeds_and_two_sided_doubles():
    rs = [{"status": "OK", "p_greater": 0.01, "p_less": 0.99}, {"status": "OK", "p_greater": 0.03, "p_less": 0.97}]
    assert C.combined_p(rs) == 0.03
    assert C.combined_p(rs, "less") == 0.99
    assert C.combined_p(rs, "two-sided") == pytest.approx(0.06)
    assert C.combined_p(rs + [{"status": C.NO_OVERLAP}]) == 1.0


def test_holm_known_values():
    out = C.holm({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
    assert out["a"] == (pytest.approx(0.03), True)       # 3 * 0.01
    assert out["c"] == (pytest.approx(0.06), False)      # 2 * 0.03 = 0.06 > 0.05: stop here
    assert out["b"] == (pytest.approx(0.06), False)      # monotone: max(0.06, 1 * 0.04)
    # step-down stops at the first failure even if a later p is small relative to its own threshold
    out = C.holm({"x": 0.02, "y": 0.021, "z": 0.022, "w": 0.0001})
    assert out["w"][1] is True and out["x"][1] is False and out["y"][1] is False


def test_holm_turns_a_nominal_supported_into_not_supported():
    """Four predictions, each nominally significant (p = 0.02 < 0.05) and each SUPPORTED by its interval rule;
    Holm with m = 4 needs p <= 0.0125 for the first, so none survives."""
    sup = {"status": "OK", "dR": 0.03, "dR_ci": (0.01, 0.05), "p_greater": 0.02, "p_less": 0.98}
    family = {f"pred{i}/glove": C.combined_p([sup, sup, sup]) for i in range(4)}
    adj = C.holm(family)
    for key, p in family.items():
        verdict = C.verdict_ci([sup, sup, sup])
        assert verdict == C.SUPPORTED and p < 0.05
        assert C.confirmed(verdict, adj[key][1]) == C.NOT_SUPPORTED_HOLM
    # with one prediction in the family the same evidence is confirmed
    one = C.holm({"pred0/glove": 0.02})
    assert C.confirmed(C.SUPPORTED, one["pred0/glove"][1]) == C.SUPPORTED
    assert C.confirmed(C.CONTRADICTED, False) == C.CONTRADICTED
