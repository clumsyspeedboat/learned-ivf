"""Final operating points (PLAN section 6) and the final sweep set."""
from __future__ import annotations

import cli_run_competitiveness as r
from measurement_contract import FINAL_ADAPTIVE_M_BASE, FINAL_FIXED_PROBES
from method_registry import grid_cell_ids


def test_fixed_and_adaptive_lists():
    assert FINAL_FIXED_PROBES == (1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 100, 150, 200)
    assert FINAL_ADAPTIVE_M_BASE == (1, 2, 3, 5, 8, 12, 20, 30)
    assert 150 in FINAL_FIXED_PROBES and 200 in FINAL_FIXED_PROBES and 30 in FINAL_ADAPTIVE_M_BASE


def test_adaptive_schedule_rule():
    pts = r._query_operating_points("LIVF+PQ", "final")
    assert [p["m_base"] for p in pts] == list(FINAL_ADAPTIVE_M_BASE)
    assert all(p["m_max"] == 4 * p["m_base"] + 10 for p in pts)
    assert len({p["operating_point_id"] for p in pts}) == 8
    assert all("entropy_scale" not in p for p in pts)  # calibrated per m_base at serving


def test_family_per_cell():
    for cell in grid_cell_ids():
        pts = r._query_operating_points(cell, "final")
        if cell.endswith("-fix"):
            assert [p["probe_depth"] for p in pts] == list(FINAL_FIXED_PROBES)
            assert all(p["m_base"] == p["m_max"] == p["probe_depth"] for p in pts)
        else:
            assert [p["m_base"] for p in pts] == list(FINAL_ADAPTIVE_M_BASE)
    for rid in ("Recipe-NoCascade", "Recipe-C10", "Recipe-RandomCopies"):
        assert [p["probe_depth"] for p in r._query_operating_points(rid, "final")] == list(FINAL_FIXED_PROBES)
    rank = r._query_operating_points("LIVF+PQ-RankAlloc050", "final")
    assert [p["operating_point_id"] for p in rank][:2] == ["rank-1", "rank-2"] and len(rank) == 13
    for rid in ("LIVF+PQ-SoftmaxCE", "LIVF+PQ-Capped", "LIVF+PQ-DistEntropy", "LIVF+PQ-Tau050"):
        assert [p["m_base"] for p in r._query_operating_points(rid, "final")] == list(FINAL_ADAPTIVE_M_BASE)


def test_default_sweeps_are_unchanged_and_baselines_keep_theirs():
    assert r._query_operating_points("LIVF+PQ") == r._query_operating_points("LIVF+PQ", "default")
    assert r._query_operating_points("LIVF+PQ")[0]["operating_point_id"] == "economy"
    assert r._query_operating_points("BLISS", "final") == r._ROUTER_PROBE_SWEEP
    assert r.classical_sweep("IVFPQ+R", "final") == r.classical_sweep("IVFPQ+R", "dense")
    assert r.rerank_depths("IVFPQ+R", "final") == (64, 128, 256, 512)
