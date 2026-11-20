"""Serving controls: capped lists, rank-allocated probes, same-list no-copies, geometric recipe."""
from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pytest

import methods.router_family as rf
from datasets import LearnedDataset
from measurement_contract import FIXED_PROBE_SWEEP
from methods.router_family import (
    FitState,
    RouterConfig,
    RouterFamily,
    RouterWeights,
    _capacity_capped_primaries,
    _copy_targets_excluding_primary,
    _full_index_lookups,
    _rank_probe_counts,
    _route_queries,
    make_router_method,
)


def _weights(dim: int, partitions: int, seed: int = 1) -> RouterWeights:
    rng = np.random.default_rng(seed)
    return RouterWeights(
        W1=rng.standard_normal((dim, 32)).astype(np.float32) * 0.3,
        b1=np.zeros(32, dtype=np.float32),
        W2=rng.standard_normal((32, partitions)).astype(np.float32) * 0.3,
        b2=np.zeros(partitions, dtype=np.float32),
    )


def _cfg(**kw) -> RouterConfig:
    base = dict(
        dataset="glove10k", method="t", init_mode="ivf", repetitions=1, min_reps=1, partitions=16,
        assignment_strategy="confidence_threshold", assignment_threshold=0.75, max_assignments=3,
        reassign_batch_size=257, seed=0,
    )
    base.update(kw)
    return RouterConfig(**base)


def _rank_fn_from(ranking_full):
    return lambda ids: ranking_full[ids]


def test_capacity_cap_toy_example():
    # 12 vectors, 3 lists, cap 4. Everyone prefers list 0, then 1, then 2.
    cand = np.tile(np.array([0, 1, 2], dtype=np.int32), (12, 1))
    prob = np.linspace(0.1, 0.9, 12).astype(np.float32)
    assign, info = _capacity_capped_primaries(cand, prob, 4, partitions=3)
    assert np.bincount(assign, minlength=3).max() <= 4
    assert info["overflow_points"] == 0 and info["fallback_points"] == 0
    # The four most confident vectors (ids 8..11) are visited first and get list 0.
    assert set(np.flatnonzero(assign == 0)) == {8, 9, 10, 11}
    assert set(np.flatnonzero(assign == 1)) == {4, 5, 6, 7}
    # Ties are broken by vector id.
    tied, _ = _capacity_capped_primaries(cand, np.full(12, 0.5, np.float32), 4, partitions=3)
    assert set(np.flatnonzero(tied == 0)) == {0, 1, 2, 3}


def test_capacity_fallback_is_exact_and_follows_the_full_ranking():
    # Only two candidate lists (0, 1) per vector, cap 4, three lists: 4 vectors have no free candidate.
    cand = np.tile(np.array([0, 1], dtype=np.int32), (12, 1))
    prob = np.linspace(0.1, 0.9, 12).astype(np.float32)
    full = np.tile(np.array([0, 1, 2], dtype=np.int32), (12, 1))
    full[:4] = [1, 2, 0]  # the four least confident vectors rank list 2 second, list 0 third
    assign, info = _capacity_capped_primaries(cand, prob, 4, partitions=3, rank_fn=_rank_fn_from(full))
    assert np.bincount(assign, minlength=3).max() <= 4 and info["overflow_points"] == 0
    assert info["fallback_points"] == 4
    # Lists 0 and 1 fill with ids 11..4; ids 0..3 fall back; list 1 is full, so the highest-ranked
    # non-full list in their order [1, 2, 0] is list 2.
    assert np.all(assign[:4] == 2)
    assert sorted(info["fallback_ranks"].tolist()) == [1, 1, 1, 1]


def test_capacity_without_pressure_equals_top1():
    rng = np.random.default_rng(0)
    cand = np.stack([rng.permutation(8)[:4] for _ in range(100)]).astype(np.int32)
    prob = rng.random(100).astype(np.float32)
    assign, info = _capacity_capped_primaries(cand, prob, 100, partitions=8)
    assert np.array_equal(assign, cand[:, 0]) and info["fallback_points"] == 0


def test_copy_targets_skip_the_primary():
    rng = np.random.default_rng(0)
    top = np.stack([rng.permutation(16)[:3] for _ in range(500)]).astype(np.int32)
    for primary in (top[:, 0], top[:, 1], top[:, 2], rng.integers(0, 16, 500).astype(np.int32)):
        lists = _copy_targets_excluding_primary(top, primary, 2)
        assert lists.shape == (500, 2)
        assert not np.any(lists == primary[:, None])
        for row, t, p in zip(lists, top, primary):
            assert list(row) == [v for v in t if v != p][:2]


@pytest.mark.parametrize("m", FIXED_PROBE_SWEEP)
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_rank_allocation_budget_and_monotone(m, alpha):
    rng = np.random.default_rng(1)
    ref = np.quantile(rng.gamma(2.0, 1.0, 5000), np.linspace(0, 1, 1001))
    counts = _rank_probe_counts(ref, ref, m=m, alpha=alpha, partitions=64)
    assert abs(counts.mean() - m) <= 0.05 * m
    assert counts.min() >= 1 and counts.max() <= min(64, 3 * m)
    ent = np.sort(rng.gamma(2.0, 1.0, 2000))
    c2 = _rank_probe_counts(ent, ref, m=m, alpha=alpha, partitions=64)
    assert np.all(np.diff(c2) >= 0)


def _toy_state(cfg, dim=8, parts=16):
    rng = np.random.default_rng(3)
    w = _weights(dim, parts)
    cents = rng.standard_normal((parts, dim)).astype(np.float32)
    ref = np.quantile(rng.gamma(2.0, 1.0, 3000), np.linspace(0, 1, 1001))
    state = FitState(
        exp_dir=None, weights=[w], lookups=[], point_to_buckets=np.zeros((1, 1), np.int32),
        train_seconds=0.0, index_seconds=0.0, ivf_centroids=cents, entropy_reference=ref,
    )
    return state, rng


def test_route_queries_rank_and_kmeans():
    cfg = _cfg(probing_strategy="fixed", probe_depth=7, query_routing="kmeans_centroids")
    state, rng = _toy_state(cfg)
    q = rng.standard_normal((50, 8)).astype(np.float32)
    topm, counts, _ = _route_queries(q, state, cfg, probe_depth=7, m_cap=16, adaptive_probing=False, metric=cfg.metric)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # glove10k is a cosine corpus
    d2 = ((unit(q)[:, None, :] - unit(state.ivf_centroids)[None]) ** 2).sum(-1)
    assert np.array_equal(topm[:, 0, :], np.argsort(d2, axis=1)[:, :16])
    assert np.all(counts == 7)  # the geometric recipe probes a fixed count
    cfg2 = replace(cfg, query_routing="router", probe_allocation="entropy_rank")
    _, counts2, ent = _route_queries(q, state, cfg2, probe_depth=7, m_cap=16, adaptive_probing=False, metric=cfg.metric)
    assert np.array_equal(counts2, _rank_probe_counts(ent, state.entropy_reference, m=7, alpha=0.5, partitions=16))


@pytest.mark.parametrize("pq", [False, True])
def test_both_serving_loops_share_probe_counts_and_rankings(monkeypatch, pq):
    src = inspect.getsource(RouterFamily.evaluate)
    assert src.count("_route_queries(") == 2  # one call per serving loop
    for routing, alloc in (("router", "entropy_rank"), ("kmeans_centroids", "formula")):
        cfg = _cfg(
            probing_strategy="fixed", probe_allocation=alloc, probe_depth=5, m_base=5, m_max=5,
            query_routing=routing, pq_enabled=pq, k=5, query_batch_size=16,
        )
        state, rng = _toy_state(cfg)
        captured: dict[str, list] = {}

        def fake_exact(*, queries, topm, probe_counts, **kw):
            captured.setdefault("topm", []).append(np.array(topm))
            captured.setdefault("counts", []).append(np.array(probe_counts))
            n = queries.shape[0]
            return np.zeros((n, 5), np.int32), np.ones(n, np.int32), {}

        def fake_pq(*, queries, topm, probe_counts, **kw):
            captured.setdefault("topm", []).append(np.array(topm))
            captured.setdefault("counts", []).append(np.array(probe_counts))
            n = queries.shape[0]
            z = np.zeros(n, np.float32)
            return np.zeros((n, 5), np.int32), np.ones(n, np.int32), np.ones(n, np.int32), np.ones(n, np.int32), z, z, {}

        monkeypatch.setattr(rf, "_search_exact_batch", fake_exact)
        monkeypatch.setattr(rf, "_search_lrivfpq_batch", fake_pq)
        monkeypatch.setattr(rf, "_require_cpp_backend", lambda *_: None)
        data = rng.standard_normal((100, 8)).astype(np.float32)
        queries = rng.standard_normal((40, 8)).astype(np.float32)
        bundle = LearnedDataset("glove10k", data, np.zeros((100, 5), np.int32), data, queries,
                                np.zeros((40, 5), np.int32), None)
        state.lookups = [(np.zeros(17, np.int64), np.zeros(0, np.int32))]
        RouterFamily(cfg).evaluate(bundle, state, probe_depth=5, compute_quality=False)
        counts = np.concatenate(captured["counts"])
        topm = np.concatenate(captured["topm"])
        ref_topm, ref_counts, _ = _route_queries(
            queries, state, cfg, probe_depth=5,
            m_cap=min(16, 15) if alloc == "entropy_rank" else 5, adaptive_probing=False, metric=cfg.metric,
        )
        assert np.array_equal(counts, ref_counts)
        assert np.array_equal(topm, ref_topm)


def test_defaults_are_unchanged():
    cfg = make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg
    assert cfg.primary_assignment == "router_top1"
    assert cfg.probe_allocation == "formula"
    assert cfg.query_routing == "router"
    assert cfg.copies_enabled is True
    assert RouterConfig(dataset="glove10k", method="x", init_mode="ivf").capacity_factor == 1.2


def test_router_top1_lookup_matches_substituted_path_without_copies():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 8)).astype(np.float32)
    w = _weights(8, 16)
    base = _cfg()
    lookups, p2b = _full_index_lookups(x, [w], base)
    nocopy, p2b2 = _full_index_lookups(x, [w], replace(base, copies_enabled=False))
    assert np.array_equal(p2b[:, 0], p2b2[:, 0])
    assert nocopy[0][1].shape[0] == 3000
    # Capped lists keep the copy count of LR-IVF on the same router and never put the primary twice.
    stats, cstats = [], []
    base_stats: list = []
    _full_index_lookups(x, [w], base, stats=base_stats)
    capped, p2c = _full_index_lookups(
        x, [w], replace(base, primary_assignment="capacity_capped"), stats=stats, capacity_out=cstats
    )
    assert stats[0]["replicated_points"] == base_stats[0]["replicated_points"]
    assert stats[0]["extra_copies"] == base_stats[0]["extra_copies"]
    assert cstats[0]["max_list"] <= cstats[0]["cap"] and cstats[0]["overflow_points"] == 0
    off, ids = capped[0]
    for lst in range(16):
        members = ids[off[lst]:off[lst + 1]]
        assert len(members) == len(set(members.tolist()))


def test_repaired_and_recipe_spend_the_lr_ivf_copy_budget():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 8)).astype(np.float32)
    w = _weights(8, 16)
    base = _cfg()
    base_stats: list = []
    _full_index_lookups(x, [w], base, stats=base_stats)
    km = rng.integers(0, 16, 3000).astype(np.int32)
    for cfg in (
        replace(base, primary_assignment="capacity_capped", assignment_strategy="geometric_spill_budget_matched"),
        replace(base, primary_assignment="kmeans", assignment_strategy="geometric_spill_budget_matched"),
    ):
        st: list = []
        _, p2b = _full_index_lookups(x, [w], cfg, stats=st, kmeans_list_ids=km)
        assert st[0]["extra_copies"] == base_stats[0]["extra_copies"]
        if cfg.primary_assignment == "kmeans":
            assert np.array_equal(p2b[:, 0], km)


def test_new_ids_are_registered_checkpoint_ablations():
    import cli_run_competitiveness as runner
    from method_registry import canonical_method_id

    for m in ("LRIVF+PQ-CappedLists", "LRIVF+PQ-RankProbe", "LRIVF+PQ-RankProbeA1",
              "LRIVF+PQ-NoCopiesSameLists", "LRIVF+PQ-Repaired", "GeoRecipe+PQ"):
        assert canonical_method_id(m) == m
        assert m in runner._CHECKPOINT_ABLATIONS and m in runner._QUERY_SWEEP_METHODS
        assert m in rf._ABLATION_BEHAVIOR_FIELDS
        assert make_router_method(m, "glove10k").cfg.method == m
    wide = [p["operating_point_id"] for p in runner._query_operating_points("LRIVF+PQ-NoCopiesSameLists")]
    assert wide[-3:] == ["wide-1", "wide-2", "wide-3"]
    assert "wide-1" not in [p["operating_point_id"] for p in runner._query_operating_points("LRIVF+PQ")]


@pytest.mark.parametrize("campaign,count", [("addon", 112), ("addon-smoke", 10), ("paper", 176), ("smoke", 21), ("addon2", 134),
                                            ("addon2-smoke", 19), ("qps", 64)])
def test_plan_cell_counts(tmp_path, campaign, count):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, str(repo / "pipeline" / "plan.py"), "--campaign", campaign, "--runs-root", str(tmp_path)],
        check=True, capture_output=True,
    )
    lines = (tmp_path / campaign / "plan" / "cells.tsv").read_text().splitlines()
    assert len(lines) - 1 == count
    if campaign.startswith("addon"):
        rows = [line.split("\t") for line in lines[1:]]
        for study, d, m, seed, _prof, _stamp, deps in rows:
            if study == "decomposition":
                assert f"/main/{d}/lrivf-pq/seed{seed}.done" in deps
        assert all("GeoRecipe+PQ" != r[2] or r[4] == "lrivf" for r in rows)


def test_qps_plan_gives_new_checkpoint_methods_their_own_lrivfpq_dependency(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, str(repo / "pipeline" / "plan.py"), "--campaign", "qps", "--runs-root", str(tmp_path)],
        check=True, capture_output=True,
    )
    rows = [l.split("\t") for l in (tmp_path / "qps" / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    seen = {r[2] for r in rows}
    assert {"LRIVF+PQ-Repaired", "GeoRecipe+PQ"} <= seen
    for r in rows:
        if r[2] in ("LRIVF+PQ-Repaired", "GeoRecipe+PQ", "LRIVF+PQ-GeoSpillReplicate"):
            assert f"/qps/stamps/main/{r[1]}/lrivf-pq/seed0.done" in r[6]


def test_addon2_plan_composition_and_dependencies(tmp_path):
    import subprocess
    import sys
    from collections import Counter
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(repo / "pipeline" / "plan.py"), "--campaign", "addon2",
                    "--runs-root", str(tmp_path)], check=True, capture_output=True)
    rows = [l.split("\t") for l in (tmp_path / "addon2" / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    by_method = Counter(r[2] for r in rows)
    assert by_method["LRIVF+PQ"] == 10 and by_method["IVFPQFS+R"] == 4 and by_method["GeoRecipe+PQ-C25"] == 10
    assert by_method["Factorial-KMeansLists-MLP"] == 10 and by_method["LRIVF+PQ-NoCascade"] == 10
    assert sum(v for k, v in by_method.items() if k.startswith("LRIVF+PQ-") and k[9] in "TR" and k != "LRIVF+PQ-NoCascade") == 8
    for study, d, m, seed, prof, stamp, deps in rows:
        if study == "decomposition":
            assert f"/main/{d}/lrivf-pq/seed{seed}.done" in deps
        if m.startswith(("GeoRecipe", "Factorial-")):
            assert prof == "lrivf"
    mk = (tmp_path / "addon2" / "plan" / "cells.mk").read_text()
    assert mk.count(" dense\n") == 16
