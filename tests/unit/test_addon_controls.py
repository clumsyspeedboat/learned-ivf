"""Reviewer add-on: budget-matched replication controls, registry roles, MRPT wiring."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from method_registry import (
    LRIVFPQ_ABLATION_VARIANTS,
    ADDON_ABLATION_METHODS,
    ADDON_BASELINES,
    ADDON_LOSS_VARIANTS,
    COMPETITIVENESS_METHODS,
    canonical_method_id,
)
from methods.router_family import (
    GEO_CALIBRATION_SAMPLE,
    REPLICATION_CONTROL_STRATEGIES,
    RouterConfig,
    RouterWeights,
    _ablation_config_contract,
    _build_geo_signal,
    _full_index_lookups,
    _geometric_query_entropy,
    _list_centroids,
    _replication_control_copies,
    _water_fill_quota,
    make_router_method,
)


def _cfg(strategy: str, partitions: int = 16, seed: int = 0) -> RouterConfig:
    return RouterConfig(
        dataset="glove10k", method="t", init_mode="ivf", repetitions=1, min_reps=1,
        partitions=partitions, assignment_strategy=strategy, assignment_threshold=0.75,
        max_assignments=3, reassign_batch_size=257, seed=seed,
    )


def _weights(dim: int, partitions: int, seed: int = 1, skew: float = 0.0) -> RouterWeights:
    rng = np.random.default_rng(seed)
    b2 = np.zeros(partitions, dtype=np.float32)
    b2[0] = skew  # a popular list, so load-aware placement has something to fix
    return RouterWeights(
        W1=rng.standard_normal((dim, 32)).astype(np.float32) * 0.3,
        b1=np.zeros(32, dtype=np.float32),
        W2=rng.standard_normal((32, partitions)).astype(np.float32) * 0.3,
        b2=b2,
    )


def _postings(lookup) -> list[set[int]]:
    offsets, ids = lookup
    return [set(ids[offsets[p]:offsets[p + 1]].tolist()) for p in range(offsets.shape[0] - 1)]


def test_water_fill_spends_exact_budget_on_smallest_lists():
    rng = np.random.default_rng(0)
    base = np.array([10, 2, 5, 0, 7])
    available = np.array([4, 9, 9, 1, 3])
    for budget in range(0, int(available.sum()) + 3):
        quota = _water_fill_quota(base, available, budget, rng)
        assert quota.sum() == min(budget, available.sum())
        assert np.all(quota >= 0) and np.all(quota <= available)
    quota = _water_fill_quota(base, available, 6, rng)
    assert quota[0] == 0  # the largest list gets nothing while smaller ones can still grow
    assert quota[3] == 1  # the empty list takes all it can


# Random and load-aware copy into the router's own top-3; geometric spilling has its own test.
@pytest.mark.parametrize("strategy", ["random_budget_matched", "load_aware_budget_matched"])
def test_controls_match_confidence_budget_and_stay_in_router_top3(strategy):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3000, 24)).astype(np.float32)
    w = _weights(24, 16, skew=1.5)
    stats_conf: list[dict] = []
    stats_ctrl: list[dict] = []
    conf_lookups, conf_p2b = _full_index_lookups(x, [w], _cfg("confidence_threshold"), stats=stats_conf)
    ctrl_lookups, ctrl_p2b = _full_index_lookups(x, [w], _cfg(strategy), stats=stats_ctrl)
    assert stats_conf[0]["extra_copies"] > 0
    assert stats_ctrl[0]["extra_copies"] == stats_conf[0]["extra_copies"] == stats_ctrl[0]["copy_budget"]
    assert conf_lookups[0][1].shape == ctrl_lookups[0][1].shape  # same total postings
    np.testing.assert_array_equal(conf_p2b, ctrl_p2b)  # primary list unchanged
    # Every point is in its top-1 list exactly once, and copies only go to its own top-3 lists.
    from methods.router_family import _router_forward, _topk_sorted
    top3 = _topk_sorted(_router_forward(x, w), 3)
    members = _postings(ctrl_lookups[0])
    for point in range(0, x.shape[0], 37):
        lists = {p for p, ids in enumerate(members) if point in ids}
        assert top3[point, 0] in lists and lists <= set(top3[point].tolist())
    offsets, ids = ctrl_lookups[0]
    for p in range(16):
        chunk = ids[offsets[p]:offsets[p + 1]]
        assert np.unique(chunk).shape[0] == chunk.shape[0]  # no duplicate copy in one list


def test_load_aware_is_flatter_than_random_and_controls_are_deterministic():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4000, 24)).astype(np.float32)
    w = _weights(24, 16, skew=2.0)
    sizes = {}
    for strategy in ("random_budget_matched", "load_aware_budget_matched"):
        stats: list[dict] = []
        lookups, _ = _full_index_lookups(x, [w], _cfg(strategy), stats=stats)
        again, _ = _full_index_lookups(x, [w], _cfg(strategy))
        np.testing.assert_array_equal(lookups[0][1], again[0][1])
        sizes[strategy] = np.diff(lookups[0][0])
    assert sizes["load_aware_budget_matched"].max() <= sizes["random_budget_matched"].max()
    other_seed, _ = _full_index_lookups(x, [w], _cfg("random_budget_matched", seed=1))
    assert not np.array_equal(other_seed[0][1], _full_index_lookups(x, [w], _cfg("random_budget_matched"))[0][0][1])


def test_control_requires_multi_assignment():
    with pytest.raises(ValueError):
        _full_index_lookups(
            np.zeros((10, 4), np.float32), [_weights(4, 4)], replace(_cfg("random_budget_matched", 4), max_assignments=1)
        )
    top = np.tile(np.arange(3, dtype=np.int32), (10, 1))
    with pytest.raises(ValueError):
        _replication_control_copies(top, np.ones(10, np.float32), _cfg("confidence_threshold", 4), 0)


@pytest.mark.parametrize(
    "method,strategy",
    [("LRIVF+PQ-RandomReplicate", "random_budget_matched"),
     ("LRIVF+PQ-LoadAwareReplicate", "load_aware_budget_matched"),
     ("LRIVF+PQ-GeoSpillReplicate", "geometric_spill_budget_matched")],
)
def test_control_variants_change_only_the_assignment_strategy(method, strategy):
    from dataclasses import asdict
    import json

    full = make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg
    variant = make_router_method(method, "glove10k", seed=0).cfg
    assert variant.assignment_strategy == strategy
    assert variant.max_assignments == full.max_assignments and variant.assignment_threshold == full.assignment_threshold
    source = json.loads(json.dumps(asdict(full), default=str))
    contract = _ablation_config_contract(source_cfg=source, resolved_cfg=variant)
    assert contract["actual_behavior_fields"] == ["assignment_strategy"]


def test_addon_methods_stay_out_of_the_frozen_main_matrix():
    for method in (
        "LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate", "LRIVF+PQ-GeoSpillReplicate",
        "LRIVF+PQ-GeoEntropyProbe", "LRIVF+PQ-SoftmaxCE", "MRPT",
    ):
        assert canonical_method_id(method) == method
        assert method not in COMPETITIVENESS_METHODS and method not in LRIVFPQ_ABLATION_VARIANTS
    assert ADDON_BASELINES == ("MRPT",)
    assert set(ADDON_ABLATION_METHODS) >= {
        "LRIVF+PQ-NoMultiAssign", "LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate",
        "LRIVF+PQ-GeoSpillReplicate", "LRIVF+PQ-GeoEntropyProbe",
    }
    assert ADDON_LOSS_VARIANTS == ("LRIVF+PQ-SoftmaxCE", "LRIVF+PQ-Epochs60", "LRIVF+PQ-Hidden1024")
    assert "LRIVF+PQ-SoftmaxCE" not in ADDON_ABLATION_METHODS  # trains its own router


def test_mrpt_is_wired_into_the_runner():
    import cli_run_competitiveness as runner

    assert runner._CLASSICAL_SWEEPS["MRPT"] == (50, 70, 80, 90, 95, 99)
    assert {
        "LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate",
        "LRIVF+PQ-GeoSpillReplicate", "LRIVF+PQ-GeoEntropyProbe",
    } <= runner._CHECKPOINT_ABLATIONS
    # The loss variant trains its own router and is swept like the method itself.
    assert "LRIVF+PQ-SoftmaxCE" not in runner._CHECKPOINT_ABLATIONS
    assert runner._query_operating_points("LRIVF+PQ-SoftmaxCE") == runner._query_operating_points("LRIVF+PQ")


def test_geometric_spill_spends_the_budget_on_nearest_non_primary_lists():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((3000, 24)).astype(np.float32)
    w = _weights(24, 16, skew=1.0)
    conf_stats: list[dict] = []
    geo_stats: list[dict] = []
    _full_index_lookups(x, [w], _cfg("confidence_threshold"), stats=conf_stats)
    lookups, p2b = _full_index_lookups(x, [w], _cfg("geometric_spill_budget_matched"), stats=geo_stats)
    again, _ = _full_index_lookups(x, [w], _cfg("geometric_spill_budget_matched"))
    np.testing.assert_array_equal(lookups[0][1], again[0][1])  # deterministic, no RNG involved
    assert geo_stats[0]["extra_copies"] == conf_stats[0]["extra_copies"] == geo_stats[0]["copy_budget"]
    assert 0.0 <= geo_stats[0]["jaccard_with_router_confidence"] <= 1.0 and geo_stats[0]["geo_tau"] > 0
    members = _postings(lookups[0])
    # Replicated points sit in their primary list plus their two nearest other lists (glove10k is
    # cosine, so distances are taken on the unit sphere).
    from methods.router_family import _centroid_sq_dists, _geo_view

    view = _geo_view(x, "cosine")
    centroids, valid = _list_centroids(view, p2b[:, 0], 16)
    c_norm2 = np.where(valid, np.sum(centroids * centroids, axis=1), np.inf).astype(np.float32)
    d2 = _centroid_sq_dists(view, centroids, c_norm2)
    replicated = [pt for pt in range(x.shape[0]) if sum(pt in ids for ids in members) > 1]
    assert len(replicated) * 2 == geo_stats[0]["extra_copies"]
    for point in replicated[:: max(1, len(replicated) // 50)]:
        lists = {p for p, ids in enumerate(members) if point in ids}
        order = [p for p in np.argsort(d2[point], kind="stable") if p != p2b[point, 0]]
        assert lists == {int(p2b[point, 0]), int(order[0]), int(order[1])}


def test_list_centroids_are_primary_list_means():
    x = np.arange(24, dtype=np.float32).reshape(6, 4)
    assign = np.array([0, 0, 2, 2, 2, 0])
    centroids, valid = _list_centroids(x, assign, 3)
    np.testing.assert_allclose(centroids[0], x[[0, 1, 5]].mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(centroids[2], x[[2, 3, 4]].mean(axis=0), rtol=1e-6)
    assert valid.tolist() == [True, False, True]


def test_geometric_probe_signal_matches_router_entropy_distribution():
    from methods.router_family import _router_entropy_avg

    rng = np.random.default_rng(13)
    x = rng.standard_normal((GEO_CALIBRATION_SAMPLE + 5000, 24)).astype(np.float32)
    w = _weights(24, 16, skew=0.5)
    cfg = replace(_cfg("confidence_threshold"), probing_strategy="entropy_adaptive", probing_signal="geometric")
    _, p2b = _full_index_lookups(x, [w], cfg)
    geo = _build_geo_signal(x, p2b, [w], cfg)
    assert geo["centroids"].shape == (16, 24) and float(geo["tau"][0]) > 0
    # On held-out points from the same distribution the mapped geometric entropy has the router
    # entropy's distribution (within sampling error), so the probe schedule spends the same budget.
    held_out = rng.standard_normal((5000, 24)).astype(np.float32)
    mapped = _geometric_query_entropy(held_out, geo, "cosine")
    router = _router_entropy_avg(held_out, [w])
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert abs(np.quantile(mapped, q) - np.quantile(router, q)) < 0.05 * float(np.log(16))
    # ... while the ranking of queries is geometric, not the router's.
    assert np.corrcoef(np.argsort(np.argsort(mapped)), np.argsort(np.argsort(router)))[0, 1] < 0.999


def test_geo_entropy_probe_changes_only_the_probing_signal():
    from dataclasses import asdict
    import json

    full = make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg
    variant = make_router_method("LRIVF+PQ-GeoEntropyProbe", "glove10k", seed=0).cfg
    assert variant.probing_signal == "geometric" and full.probing_signal == "router"
    source = json.loads(json.dumps(asdict(full), default=str))
    contract = _ablation_config_contract(source_cfg=source, resolved_cfg=variant)
    assert contract["actual_behavior_fields"] == ["probing_signal"]


def test_softmax_ce_variant_differs_from_the_method_only_in_the_loss():
    from dataclasses import asdict

    full = asdict(make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg)
    variant = asdict(make_router_method("LRIVF+PQ-SoftmaxCE", "glove10k", seed=0).cfg)
    diff = {key for key in full if full[key] != variant[key]}
    assert diff == {"method", "router_loss"} and variant["router_loss"] == "softmax_ce"


@pytest.mark.parametrize("loss", ["bce", "softmax_ce"])
def test_router_graph_builds_and_trains_under_either_loss(loss):
    tf = pytest.importorskip("tensorflow")
    from methods.router_family import _build_graph

    rng = np.random.default_rng(0)
    n, d, parts, k = 64, 8, 4, 3
    ops = _build_graph(
        tf, d=d, hidden=16, partitions=parts, assign=rng.integers(0, parts, n), neighbors_per_item=k,
        weight_init="truncated_normal", clamp_targets=False, label_smoothing=0.0, learning_rate=1e-2,
        top_k=2, router_loss=loss,
    )
    with tf.compat.v1.Session(graph=ops["graph"]) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        feed = {
            ops["x_pl"]: rng.standard_normal((16, d)).astype(np.float32),
            ops["neighbors_pl"]: rng.integers(0, n, 16 * k).astype(np.int64),
        }
        first = sess.run(ops["loss"], feed)
        for _ in range(30):
            sess.run(ops["optimiser"], feed)
        assert np.isfinite(first) and sess.run(ops["loss"], feed) < first
    with pytest.raises(ValueError):
        _build_graph(
            tf, d=d, hidden=16, partitions=parts, assign=rng.integers(0, parts, n), neighbors_per_item=k,
            weight_init="truncated_normal", clamp_targets=False, label_smoothing=0.0, learning_rate=1e-2,
            top_k=2, router_loss="hinge",
        )
