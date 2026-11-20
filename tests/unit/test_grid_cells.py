"""Grid cells and single changes: ids, build rules and the K4-K7 equalities on a toy corpus."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import cli_run_competitiveness as runner
import methods.router_family as rf
from method_registry import GRID_TRAINING_CELL, METHODS, grid_cell_ids as reg_grid_ids
from methods.router_family import _full_index_lookups, make_router_method
from test_addon_v2 import _weights

N, D, L = 2400, 8, 16


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, D)).astype(np.float32)
    km = rng.integers(0, L, N).astype(np.int32)
    return x, km, _weights(D, L)


def _cfg(cell):
    cfg = make_router_method(cell, "glove10k", seed=0).cfg
    return replace(cfg, partitions=L, repetitions=1, min_reps=1)


def _lookups(cell, toy, budget):
    x, km, w = toy
    cfg = _cfg(cell)
    st: list = []
    kw = {}
    if cfg.primary_assignment == "kmeans":
        kw = dict(kmeans_list_ids=km, budget_points_override=budget)
    lookups, p2b = _full_index_lookups(x, [w], cfg, stats=st, **kw)
    return lookups, p2b, st[0]


@pytest.fixture(scope="module")
def main(toy):
    x, _, w = toy
    st: list = []
    _, p2b = _full_index_lookups(x, [w], _cfg("LIVF+PQ"), stats=st)
    return p2b, st[0]


def test_ids_registry_and_runner_agree():
    ids = rf.grid_cell_ids()
    assert len(ids) == 23 and len(set(ids)) == 23 and ids == reg_grid_ids()
    assert "Grid-L-conf-mlp-adapt" not in ids  # that cell is LIVF+PQ itself
    assert all(i in METHODS and i in runner._CHECKPOINT_ABLATIONS for i in ids)
    assert METHODS["Grid-K-near-cent-fix"].display_name == "Geometric recipe"
    assert runner.checkpoint_source(GRID_TRAINING_CELL) == "LIVF+PQ"
    frozen = [i for i in ids if i.startswith("Grid-K-") and runner.checkpoint_source(i) == GRID_TRAINING_CELL]
    # k-means cells that use a router: MLP routing or low-confidence copies, minus the training cell itself
    assert len(frozen) == 7
    router_free = [i for i in ids if rf.grid_router_free(i)]
    assert sorted(router_free) == sorted(
        f"Grid-K-{c}-cent-{n}" for c in ("none", "near") for n in ("fix", "adapt"))
    assert all(runner.checkpoint_source(i) == "LIVF+PQ" for i in router_free)
    for i in frozen:  # ablations of the frozen cell never inherit its training switches
        assert {"train_from_shared_init", "reassign_interval"} <= rf._ABLATION_BEHAVIOR_FIELDS[i]
        assert not _cfg(i).train_from_shared_init
    cfg = _cfg(GRID_TRAINING_CELL)
    assert cfg.train_from_shared_init and cfg.reassign_interval == 0


def test_single_change_ids_and_old_ids():
    from method_registry import FINAL_ADDON_ID, FINAL_SINGLE_CHANGES_L_IVF, FINAL_SINGLE_CHANGES_RECIPE

    assert len(FINAL_SINGLE_CHANGES_L_IVF) == 10 and len(FINAL_SINGLE_CHANGES_RECIPE) == 5
    for mid, *_ in (*FINAL_SINGLE_CHANGES_L_IVF, *FINAL_SINGLE_CHANGES_RECIPE):
        assert mid in METHODS
        cfg = make_router_method(mid, "glove10k", seed=0).cfg
        assert cfg.method == mid
        old = FINAL_ADDON_ID.get(mid)
        if old:  # reused unchanged: the same behaviour fields as the add-on id
            old_cfg = make_router_method(old, "glove10k", seed=0).cfg
            assert replace(cfg, method=old_cfg.method) == old_cfg
    assert make_router_method("LIVF+PQ-AsTrained", "glove10k").cfg.primary_assignment == "as_trained"
    assert make_router_method("Recipe-RandomCopies", "glove10k").cfg.assignment_strategy == "random_geometric_budget_matched"


def test_k4_k5_siblings_share_lists_and_copies_byte_for_byte(toy, main):
    _, mstats = main
    budget = mstats["budget_points"]
    for p in ("K", "L"):
        for c in ("none", "near", "conf"):
            cells = [f"Grid-{p}-{c}-{r}-{n}" for r in ("cent", "mlp") for n in ("fix", "adapt")]
            cells = [x for x in cells if x in rf.grid_cell_ids()]
            ref_lookups, ref_p2b, _ = _lookups(cells[0], toy, budget)
            for cell in cells[1:]:
                lk, p2b, _ = _lookups(cell, toy, budget)
                assert np.array_equal(p2b, ref_p2b), cell
                assert np.array_equal(lk[0][0], ref_lookups[0][0]) and np.array_equal(lk[0][1], ref_lookups[0][1]), cell


def test_k6_every_copying_cell_has_exactly_b_copied_points(toy, main):
    _, mstats = main
    b = mstats["budget_points"]
    assert b > 0
    for cell in rf.grid_cell_ids():
        _, _, st = _lookups(cell, toy, b)
        if "-none-" in cell:
            assert st["extra_copies"] == 0, cell
        else:
            assert st["budget_points"] == b and st["replicated_points"] == b, cell
            assert st["extra_copies"] == b * (_cfg(cell).max_assignments - 1), cell
    # recipe random copies: exactly B random points
    _, _, st = _lookups("Recipe-RandomCopies", toy, b)
    assert st["replicated_points"] == b and st["extra_copies"] == 2 * b


def test_k7_learned_partition_cells_serve_the_main_argmax(toy, main):
    main_p2b, mstats = main
    for cell in rf.grid_cell_ids():
        if cell.startswith("Grid-L-"):
            _, p2b, _ = _lookups(cell, toy, mstats["budget_points"])
            assert np.array_equal(p2b[:, 0], main_p2b[:, 0]), cell
    # L-conf copies are L-IVF's own rule: same lists as the main cell, byte for byte
    x, _, w = toy
    main_lk, _ = _full_index_lookups(x, [w], _cfg("LIVF+PQ"))
    lk, _, _ = _lookups("Grid-L-conf-cent-fix", toy, mstats["budget_points"])
    assert np.array_equal(np.sort(lk[0][1]), np.sort(main_lk[0][1]))
    assert lk[0][1].shape[0] == main_lk[0][1].shape[0]


def test_k_conf_copies_are_the_lowest_router_confidence_points(toy, main):
    x, km, w = toy
    _, mstats = main
    b = mstats["budget_points"]
    cfg = _cfg("Grid-K-conf-cent-fix")
    st: list = []
    lk, p2b = _full_index_lookups(x, [w], cfg, stats=st, kmeans_list_ids=km, budget_points_override=b)
    from methods.router_family import _router_forward, _top1_probabilities

    p1 = _top1_probabilities(_router_forward(x, w))
    expected = set(np.argsort(p1, kind="stable")[:b].tolist())
    ids = lk[0][1]  # point id of every posting
    # points that appear in more than one list
    counts = np.bincount(ids, minlength=N)
    assert set(np.flatnonzero(counts > 1).tolist()) == expected
    assert np.array_equal(p2b[:, 0], km)


def test_as_trained_serves_the_stored_final_assignment(toy):
    x, _, w = toy
    trained = np.random.default_rng(5).integers(0, L, N).astype(np.int32)
    cfg = _cfg("LIVF+PQ-AsTrained")
    _, p2b = _full_index_lookups(x, [w], cfg, trained_list_ids=trained)
    assert np.array_equal(p2b[:, 0], trained)
    with pytest.raises(ValueError):
        _full_index_lookups(x, [w], cfg, trained_list_ids=trained[:10])


def test_centroid_probe_signal_and_serving_scale(toy):
    x, _, _ = toy
    cfg = _cfg("Grid-K-near-cent-adapt")
    assert cfg.probing_signal == "centroid" and cfg.entropy_scale_auto_serving and cfg.probing_strategy == "entropy_adaptive"
    prim = np.random.default_rng(1).integers(0, L, N).astype(np.int32)
    geo = rf._build_geo_signal(x, prim[:, None], [toy[2]], cfg)
    assert np.array_equal(geo["src_quantiles"], geo["dst_quantiles"])  # not mapped onto the router's entropy
    raw = rf._geometric_query_entropy(x[:50], geo, cfg.metric)
    d2 = rf._centroid_sq_dists(rf._geo_view(x[:50], cfg.metric), geo["centroids"], geo["c_norm2"])
    assert np.allclose(raw, rf._geometric_softmax_stats(d2, float(geo["tau"][0]))[0], atol=1e-6)
    bundle = type("B", (), {"router_train": x})()
    sample = rf._routing_entropy_sample(bundle, [toy[2]], geo, cfg)
    assert sample.shape == (2000,) and np.all(sample >= 0)


def test_index_size_ids():
    from method_registry import FINAL_INDEX_SIZES

    assert FINAL_INDEX_SIZES == rf.INDEX_SIZES == (512, 2048)
    for size in (512, 2048):
        main = make_router_method(f"LIVF+PQ-L{size}", "glove", seed=0).cfg
        rec = make_router_method(f"Recipe-L{size}", "glove", seed=0).cfg
        assert main.index_partitions == rec.index_partitions == size
        small = {512: 32, 2048: 128}[size]  # the 10k smoke corpora
        assert make_router_method(f"LIVF+PQ-L{size}", "glove10k").cfg.index_partitions == small
        assert make_router_method(f"Recipe-L{size}", "glove10k").cfg.index_partitions == small
        assert main.assignment_strategy == "confidence_threshold" and main.method == f"LIVF+PQ-L{size}"
        assert rec.primary_assignment == "kmeans" and rec.query_routing == "kmeans_centroids"
        assert f"LIVF+PQ-L{size}" in runner._TRAINED_VARIANTS and f"Recipe-L{size}" in runner._CHECKPOINT_ABLATIONS
        assert runner.checkpoint_source(f"Recipe-L{size}") == f"LIVF+PQ-L{size}"
        assert "partitions" not in rf._ABLATION_BEHAVIOR_FIELDS[f"Recipe-L{size}"]
        assert [p["probe_depth"] for p in runner._query_operating_points(f"Recipe-L{size}", "final")][-1] == 200
        assert runner._query_operating_points(f"LIVF+PQ-L{size}", "final")[0]["operating_point_id"] == "adapt-1"
        assert f"LIVF+PQ-L{size}" in METHODS and f"Recipe-L{size}" in METHODS


def test_postings_are_in_canonical_id_order_within_each_list():
    ids = np.array([0, 1, 2, 3, 2, 0, 1])           # copies appended after the primaries
    lists = np.array([1, 0, 1, 0, 0, 0, 1])
    offsets, post = rf._build_inverted_multi(ids, lists, 2)
    assert offsets.tolist() == [0, 4, 7]
    assert post[:4].tolist() == [0, 1, 2, 3] and post[4:].tolist() == [0, 1, 2]
    # the same lists built through interleaved insertion give the same bytes
    perm = np.array([5, 0, 3, 1, 6, 2, 4])
    _, post2 = rf._build_inverted_multi(ids[perm], lists[perm], 2)
    assert np.array_equal(post, post2)
