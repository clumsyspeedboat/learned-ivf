"""Final report helpers: effect pairs, the confirmatory family, K11's timing filter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from method_registry import METHODS, grid_cell_ids
from report import final_report as fr

REPO = Path(__file__).resolve().parents[2]


def test_effect_pairs_cover_every_combination_of_the_other_factors():
    assert len(fr.effect_pairs("P", "K", "L")) == 12          # copies x routing x probe
    assert len(fr.effect_pairs("C", "near", "none")) == 8     # partition x routing x probe
    assert len(fr.effect_pairs("R", "cent", "mlp")) == 12
    assert len(fr.effect_pairs("N", "fix", "adapt")) == 12
    pairs = fr.effect_pairs("P", "K", "L")
    assert ("Grid-K-conf-mlp-adapt", "LIVF+PQ") in pairs        # Grid-L-conf-mlp-adapt is the main cell
    assert all("Grid-L-conf-mlp-adapt" not in x for pair in pairs for x in pair)
    ids = set(grid_cell_ids()) | {"LIVF+PQ"}
    assert all(a in ids and b in ids for a, b in pairs)
    fixed = fr.effect_pairs("P", "K", "L", {"R": "cent"})
    assert len(fixed) == 6 and all("-cent-" in a and "-cent-" in b for a, b in fixed if b != "LIVF+PQ")


def test_the_confirmatory_family_is_the_plan_9_list():
    keys = [k for k, *_ in fr.predictions()]
    assert keys == ["partition", "copies-near", "copies-conf", "near-vs-conf", "fixed-vs-adaptive", "routing",
                    "recipe-vs-livf", "recipe-vs-ivfpqr", "random-copies", "dist-entropy"]
    directions = {k: d for k, _, _, d, _ in fr.predictions()}
    assert directions["routing"] == "two-sided" and directions["partition"] == "greater"
    for key, desc, pairs, direction, kind in fr.predictions():
        for a, b in pairs:
            assert a in METHODS and b in METHODS, (key, a, b)
        assert fr.comparable(pairs[0][0]) and fr.comparable(pairs[0][1])  # nothing against FastScan or ScaNN


def test_summarize_and_k11_timing_filter():
    ok = {"status": "OK", "dR": 0.02, "deltas": np.array([0.01, 0.02, 0.03, 0.0])}
    s = fr.summarize([ok, ok, None])
    assert s["n_pairs"] == 2 and abs(s["dR"] - 0.02) < 1e-12
    assert s["p_greater"] == 0.4 and s["p_less"] == 1.0   # (1 + #{<= 0}) / (4 + 1), (1 + #{>= 0}) / (4 + 1)
    assert fr.summarize([None])["status"] == "NO_OVERLAP"
    sys.path.insert(0, str(REPO / "scripts"))
    from final_repeat import is_timing

    for k in ("qps_batch_256", "batch1_latency_ms", "faiss_search_s", "query_mem_delta_mb", "experiment_dir",
              "build_total_s", "request_hash", "cpu_time_ms_per_query_batch_256"):
        assert is_timing(k), k
    for k in ("recall_at_10", "avg_computations", "work_total", "operating_point_id", "work_routing_rule",
              "avg_probe_count", "candidates_before_prefilter"):
        assert not is_timing(k), k
