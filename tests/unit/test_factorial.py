"""Recipe copy budgets and the partition x routing factorial."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import methods.router_family as rf
from methods.router_family import (
    FitState,
    RouterConfig,
    _full_index_lookups,
    _load_shared_pq,
    _route_queries,
    _shared_kmeans_init,
    make_router_method,
)
from test_addon_v2 import _cfg, _weights


def _data(n=3000, d=8, parts=16):
    rng = np.random.default_rng(0)
    return rng.standard_normal((n, d)).astype(np.float32), rng.integers(0, parts, n).astype(np.int32)


@pytest.mark.parametrize("fraction", [0.0, 0.10, 0.25, 0.50])
def test_copy_fraction_budget_arithmetic(fraction):
    x, km = _data()
    cfg = replace(_cfg(), primary_assignment="kmeans", assignment_strategy="geometric_spill_budget_matched",
                  copy_fraction=fraction)
    st: list = []
    lookups, p2b = _full_index_lookups(x, [_weights(8, 16)], cfg, stats=st, kmeans_list_ids=km)
    budget = round(fraction * 3000)
    assert st[0]["budget_points"] == budget
    assert st[0]["extra_copies"] == budget * (cfg.max_assignments - 1)
    assert st[0]["total_postings"] == 3000 + st[0]["extra_copies"]
    assert st[0]["copy_fraction"] == fraction
    assert lookups[0][1].shape[0] == st[0]["total_postings"]
    assert np.array_equal(p2b[:, 0], km)


def test_inherited_budget_override_is_used_for_shared_init_cells():
    x, km = _data()
    cfg = replace(_cfg(), primary_assignment="kmeans", assignment_strategy="geometric_spill_budget_matched")
    st: list = []
    _full_index_lookups(x, [_weights(8, 16)], cfg, stats=st, kmeans_list_ids=km, budget_points_override=123)
    assert st[0]["budget_points"] == 123 and st[0]["extra_copies"] == 246


def test_argmax_primaries_equal_main_primaries_and_budget():
    x, _ = _data()
    w = _weights(8, 16)
    main_stats: list = []
    _, main_p2b = _full_index_lookups(x, [w], _cfg(), stats=main_stats)
    cfg = replace(_cfg(), argmax_primaries=True, assignment_strategy="geometric_spill_budget_matched")
    st: list = []
    _, p2b = _full_index_lookups(x, [w], cfg, stats=st)
    assert np.array_equal(p2b[:, 0], main_p2b[:, 0])
    assert st[0]["budget_points"] == main_stats[0]["budget_points"]


def test_list_centroid_routing_returns_nearest_list_mean():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 8)).astype(np.float32)
    prim = rng.integers(0, 6, 400).astype(np.int32)
    cfg = replace(_cfg(partitions=8, probing_strategy="fixed", probe_depth=3, m_base=3, m_max=3),
                  query_routing="list_centroids")
    view = rf._geo_view(x, cfg.metric)
    cents, valid = rf._list_centroids(view, prim, 8)
    cents[~valid] = np.nan  # lists 6 and 7 are empty
    state = FitState(exp_dir=None, weights=[_weights(8, 8)], lookups=[], point_to_buckets=prim[:, None],
                     train_seconds=0.0, index_seconds=0.0, list_centroids=cents)
    q = rng.standard_normal((30, 8)).astype(np.float32)
    topm, counts, _ = _route_queries(q, state, cfg, probe_depth=3, m_cap=3, adaptive_probing=False, metric=cfg.metric)
    qv = rf._geo_view(q, cfg.metric)
    means = np.stack([view[prim == i].mean(0) for i in range(6)])
    d2 = ((qv[:, None, :] - means[None]) ** 2).sum(-1)
    assert np.array_equal(topm[:, 0, :], np.argsort(d2, axis=1)[:, :3])
    assert not np.any(topm >= 6)  # empty lists are never routed to


def test_reassign_interval_zero_keeps_the_initial_assignment():
    rng = np.random.default_rng(0)
    n, d, parts = 512, 8, 8
    train = rng.standard_normal((n, d)).astype(np.float32)
    nbr = rng.integers(0, n, (n, 5)).astype(np.int32)
    init = rng.integers(0, parts, n).astype(np.int32)
    cfg = _cfg(partitions=parts, epochs=2, batch_size=128, hidden=16, reassign_interval=0, k=5)
    out, _ = rf._fit_single_rep(0, train, nbr, init, cfg)
    assert np.array_equal(out, init)


def test_shared_init_loads_kmeans_and_pq_state(tmp_path):
    rng = np.random.default_rng(0)
    cents = rng.standard_normal((8, 6)).astype(np.float32)
    train = rng.standard_normal((200, 6)).astype(np.float32)
    cfg = _cfg(partitions=8)
    init = _shared_kmeans_init(train, cents, cfg)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # glove10k is cosine
    assert init.assignments.shape == (1, 200) and np.array_equal(init.ivf_centroids, cents)
    d2 = ((unit(train)[:, None] - cents[None]) ** 2).sum(-1)
    assert np.array_equal(init.assignments[0], np.argmin(d2, axis=1))
    cb = rng.standard_normal((2, 4, 3)).astype(np.float32)
    codes = rng.integers(0, 4, (200, 2)).astype(np.uint8)
    np.save(tmp_path / "pq_codebooks.npy", cb)
    np.save(tmp_path / "pq_codes.npy", codes)
    got = _load_shared_pq(tmp_path, replace(cfg, pq_bits=2))
    assert np.array_equal(got[0], cb) and np.array_equal(got[1], codes)
    assert np.array_equal(got[3], np.arange(6))


def test_factorial_cells_differ_only_in_declared_decisions():
    base = make_router_method("LRIVF+PQ", "glove10k").cfg
    km_mlp = make_router_method("Factorial-KMeansLists-MLP", "glove10k").cfg
    ll_cent = make_router_method("Factorial-LearnedLists-Centroid", "glove10k").cfg
    ll_mlp = make_router_method("Factorial-LearnedLists-MLP", "glove10k").cfg
    recipe = make_router_method("GeoRecipe+PQ", "glove10k").cfg
    assert km_mlp.reassign_interval == 0 and km_mlp.train_from_shared_init and km_mlp.query_routing == "router"
    assert ll_cent.query_routing == "list_centroids" and ll_cent.primary_assignment == "router_top1"
    assert ll_mlp.query_routing == "router" and ll_mlp.argmax_primaries
    for cfg in (km_mlp, ll_cent, ll_mlp, recipe):
        assert cfg.probing_strategy == "fixed" and cfg.assignment_strategy == "geometric_spill_budget_matched"
        assert cfg.epochs == base.epochs and cfg.hidden == base.hidden and cfg.router_loss == base.router_loss
    for m in ("GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50", "GeoRecipe+PQ-NoCascade"):
        assert make_router_method(m, "glove10k").cfg.query_routing == "kmeans_centroids"
    assert make_router_method("GeoRecipe+PQ-NoCascade", "glove10k").cfg.pq_prefilter_enabled is False
    assert make_router_method("LRIVF+PQ-R2", "glove10k").cfg.max_assignments == 2
    assert make_router_method("LRIVF+PQ-Tau090", "glove10k").cfg.assignment_threshold == 0.9


@pytest.mark.parametrize("method", [
    "GeoRecipe+PQ", "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50",
    "GeoRecipe+PQ-NoCascade", "Factorial-KMeansLists-MLP", "Factorial-LearnedLists-Centroid",
    "Factorial-LearnedLists-MLP", "LRIVF+PQ-Tau050", "LRIVF+PQ-Tau090", "LRIVF+PQ-R2", "LRIVF+PQ-R4",
])
def test_causal_contract_of_every_new_checkpoint_ablation(method):
    import json
    from dataclasses import asdict

    full = make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg
    variant = make_router_method(method, "glove10k", seed=0).cfg
    source = json.loads(json.dumps(asdict(full), default=str))
    contract = rf._ablation_config_contract(source_cfg=source, resolved_cfg=variant)
    assert contract["status"] == "validated"
    assert set(contract["actual_behavior_fields"]) == set(rf._ABLATION_BEHAVIOR_FIELDS[method])
