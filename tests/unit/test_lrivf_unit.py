from __future__ import annotations

import json
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lrivf import LRIVFConfig, LRIVFPQConfig, make_lrivf, make_lrivfpq
from datasets import LearnedDataset
from index_manifest import write_index_manifest
from measurement_contract import (
    AVG_COMPUTATIONS_MODE_HNSW,
    AVG_COMPUTATIONS_MODE_IVF,
    hnsw_candidate_stats,
    ivf_candidate_stats,
)
import methods.lira_runtime as lira_runtime
from methods.router_family import (
    FitState,
    RouterConfig,
    RouterFamily,
    RouterWeights,
    _adaptive_keep_fraction,
    _build_inverted,
    _build_pq_artifacts,
    _collect_candidates,
    _exact_scores_for_ids,
    _full_index_lookups,
    _query_buffer,
    make_router_method,
)
from pq import FaissPQEngine, packed_code_size, unpack_pq_codes
from tests.helpers import routing_weights


def test_make_lrivfpq_applies_user_controls() -> None:
    index = make_lrivfpq(
        "glove10k",
        config=LRIVFPQConfig(
            seed=7,
            confidence_threshold=0.61,
            max_assignments=4,
            m_base=3,
            m_max=33,
            entropy_scale=4.5,
            reassign_interval=9,
            pq_m=8,
            pq_bits=4,
        ),
    )
    assert isinstance(index, RouterFamily)
    assert index.cfg.method == "LRIVF+PQ"
    assert index.cfg.assignment_threshold == pytest.approx(0.61)
    assert index.cfg.max_assignments == 4
    assert index.cfg.m_base == 3
    assert index.cfg.m_max == 33
    assert index.cfg.entropy_scale == pytest.approx(4.5)
    assert index.cfg.reassign_interval == 9
    assert index.cfg.pq_enabled is True
    assert index.cfg.pq_m == 8
    assert index.cfg.pq_bits == 4
    assert index.cfg.seed == 7


def test_lira_online_eval_restores_standard_serving_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess

    captured: dict[str, str] = {}

    def fake_run(cmd, *, env, check, text, capture_output):
        del cmd, check, text, capture_output
        captured.update(env)
        return subprocess.CompletedProcess([], 0, stdout='{"qps": 1.0}\n')

    monkeypatch.setenv("LRIVF_SERVING_THREADS", "32")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setattr(lira_runtime.subprocess, "run", fake_run)
    result = lira_runtime.run_lira_selected_online_eval(
        lira_runtime.LiraConfig(dataset="glove10k", n_bkt=4),
        tmp_path,
        data_root=tmp_path,
        threshold=0.5,
    )

    assert result == {"qps": 1.0}
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        assert captured[key] == "32"


def test_public_factories_keep_method_identities_separate() -> None:
    lrivf = make_lrivf("glove10k", config=LRIVFConfig(seed=3))
    lrivfpq = make_lrivfpq("glove10k", config=LRIVFPQConfig(seed=3))

    assert lrivf.cfg.method == "LRIVF" and lrivf.cfg.pq_enabled is False
    assert lrivfpq.cfg.method == "LRIVF+PQ" and lrivfpq.cfg.pq_enabled is True
    with pytest.raises(TypeError, match="make_lrivfpq"):
        make_lrivf("glove10k", config=LRIVFPQConfig())




@pytest.mark.parametrize(
    ("method_name", "expected"),
    [
        ("LRIVF", {"method": "LRIVF", "pq_enabled": False, "reassign_interval": 5, "max_assignments": 3}),
        ("LRIVF+PQ-NoCascade", {"method": "LRIVF+PQ-NoCascade", "pq_enabled": True, "reassign_interval": 5, "max_assignments": 3}),
        ("LRIVF+PQ", {"method": "LRIVF+PQ", "pq_enabled": True, "reassign_interval": 5, "max_assignments": 3}),
    ],
)
def test_make_router_method_variants(method_name: str, expected: dict[str, object]) -> None:
    method = make_router_method(method_name, "glove10k", seed=11)
    assert method.cfg.method == expected["method"]
    assert method.cfg.repetitions == 1
    assert method.cfg.min_reps == 1
    assert method.cfg.ivf_permute_reps is False
    assert method.cfg.assignment_strategy == "confidence_threshold"
    assert method.cfg.probing_strategy == "entropy_adaptive"
    assert method.cfg.assignment_threshold == pytest.approx(0.75)
    assert method.cfg.max_assignments == expected["max_assignments"]
    assert method.cfg.pq_enabled is expected["pq_enabled"]
    assert method.cfg.reassign_interval == expected["reassign_interval"]
    assert method.cfg.seed == 11


@pytest.mark.parametrize("retired", ["LRIVF-Static", "LRIVF-A4", "LRIVF-m80"])
def test_retired_variants_are_not_runnable(retired: str) -> None:
    with pytest.raises(ValueError, match="Unsupported router method"):
        make_router_method(retired, "glove10k", seed=0)


def test_router_method_factory_has_no_generic_mmax_override() -> None:
    signature = inspect.signature(make_router_method)

    assert "m_max" not in signature.parameters


def test_lrivfpq_ablation_configs_are_decision_complete() -> None:
    no_cascade = make_router_method("LRIVF+PQ-NoCascade", "gist", seed=0)
    full = make_router_method("LRIVF+PQ", "gist", seed=0)

    for method in (no_cascade, full):
        # Probing matches the exact-scoring LRIVF schedule with a reachable
        # tail cap: ceiling m_base + 1.718 * lambda ~= 22, so m_max=20 binds.
        assert method.cfg.m_base == 5
        assert method.cfg.m_max == 20
        assert method.cfg.entropy_scale == pytest.approx(10.0)
        assert method.cfg.entropy_scale_auto is False
        assert method.cfg.pq_enabled is True
        assert method.cfg.pq_m_strategy == "diagnostic"
        assert method.cfg.diagnostic_planner_enabled is True
        # prefix rule: pq_m // 2 clamped to [8, 32] (gist pq_m=96 -> 32)
        assert method.cfg.pq_prefilter_subquantizers == 32
        assert method.cfg.pq_bits == 6
        assert method.cfg.pq_m == 240  # byte-budgeted planner: GIST gets its planned M
        assert method.cfg.pq_m_max is None

    assert no_cascade.cfg.method == "LRIVF+PQ-NoCascade"
    assert no_cascade.cfg.pq_prefilter_enabled is False
    assert no_cascade.cfg.adaptive_keep_enabled is False
    assert no_cascade.cfg.difficulty_keep_enabled is False

    assert full.cfg.method == "LRIVF+PQ"
    assert full.cfg.pq_prefilter_enabled is True
    assert full.cfg.adaptive_keep_enabled is True
    assert full.cfg.difficulty_keep_enabled is True
    assert full.cfg.adaptive_keep_min_fraction == pytest.approx(0.30)
    assert full.cfg.adaptive_keep_max_fraction == pytest.approx(0.88)


def test_removed_lrivfpq_variants_are_not_public_factory_surface() -> None:
    removed = [
        "LRIVF+PQ-Probe+PQ",
        "LRIVF+PQ-Prefilter+PQ",
        "LRIVF+PQ-AutoPQ+PQ",
        "LRIVF+PQ-b6",
        "LRIVF+PQ-b4",
        "LRIVF+PQ-Planner+PQ",
        "LRIVF+PQ-PlannerKeep+PQ",
        "LRIVF+PQ-PlannerKeep+PQ-b6",
        "LRIVF+PQ-NoPlanner",
        "LRIVF+PQ-NoDifficultyKeep",
        "LRIVF-m80",
        "LRIVF+PQ-m80",
        "MLP-IVF",
        "MLP-IVFPQ",
    ]
    for name in removed:
        with pytest.raises(ValueError):
            make_router_method(name, "glove10k", seed=0)


def test_difficulty_aware_keep_uses_prefix_ambiguity_signal() -> None:
    cfg = make_router_method("LRIVF+PQ", "glove10k", seed=0).cfg
    low = _adaptive_keep_fraction(entropy=0.0, probe_count=cfg.m_base, cfg=cfg, m_cap=cfg.m_max, prefix_pq_ambiguity=0.0)
    high = _adaptive_keep_fraction(entropy=0.0, probe_count=cfg.m_base, cfg=cfg, m_cap=cfg.m_max, prefix_pq_ambiguity=1.0)
    assert high > low


def test_full_index_lookups_duplicates_only_low_confidence_points(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = RouterConfig(
        dataset="glove10k",
        method="LRIVF",
        init_mode="ivf",
        repetitions=1,
        partitions=4,
        assignment_strategy="confidence_threshold",
        assignment_threshold=0.75,
        max_assignments=3,
        reassign_batch_size=16,
        seed=0,
    )
    index_train = np.zeros((3, 2), dtype=np.float32)
    dummy_weights = [
        RouterWeights(
            W1=np.zeros((2, 1), dtype=np.float32),
            b1=np.zeros(1, dtype=np.float32),
            W2=np.zeros((1, 4), dtype=np.float32),
            b2=np.zeros(4, dtype=np.float32),
        )
    ]

    def fake_forward(_x: np.ndarray, _weights: RouterWeights) -> np.ndarray:
        return np.array(
            [
                [10.0, -10.0, -10.0, -10.0],
                [0.1, 0.0, -0.1, -10.0],
                [1.8, 1.7, 1.9, -10.0],
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr("methods.router_family._router_forward", fake_forward)
    lookups, point_to_buckets = _full_index_lookups(index_train, dummy_weights, cfg)

    offsets, ids = lookups[0]
    bucket_members = {}
    for bucket in range(cfg.index_partitions):
        bucket_members[bucket] = ids[offsets[bucket] : offsets[bucket + 1]].tolist()

    assert point_to_buckets[:, 0].tolist() == [0, 0, 2]
    assert bucket_members[0] == [0, 1, 2]
    assert sorted(bucket_members[1]) == [1, 2]
    assert sorted(bucket_members[2]) == [1, 2]
    assert bucket_members[3] == []
    assert int(offsets[-1]) == 7


def test_evaluate_uses_entropy_adaptive_probe_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = RouterConfig(
        dataset="sift",
        method="LRIVF",
        init_mode="ivf",
        repetitions=1,
        partitions=4,
        hidden=1,
        k=1,
        min_reps=1,
        query_batch_size=8,
        probing_strategy="entropy_adaptive",
        m_base=1,
        m_max=4,
        entropy_scale=6.0,
        seed=0,
    )
    router = RouterFamily(cfg)
    bundle = LearnedDataset(
        dataset="sift",
        router_train=np.zeros((4, 2), dtype=np.float32),
        router_neighbors=np.zeros((4, 1), dtype=np.int32),
        index_train=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        queries=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        # true L2 nearest: query 0 -> point 0, query 1 -> point 1 (the native
        # path scores exactly, unlike the mocked scorer this test once used)
        eval_neighbors=np.array([[0], [1]], dtype=np.int32),
        sample_ids=None,
    )
    state = FitState(
        exp_dir=tmp_path,
        weights=[
            RouterWeights(
                W1=np.zeros((2, 1), dtype=np.float32),
                b1=np.zeros(1, dtype=np.float32),
                W2=np.zeros((1, 4), dtype=np.float32),
                b2=np.zeros(4, dtype=np.float32),
            )
        ],
        lookups=[_build_inverted(np.array([0, 1, 2, 3], dtype=np.int32), 4)],
        point_to_buckets=np.array([[0], [1], [2], [3]], dtype=np.int32),
        train_seconds=0.0,
        index_seconds=0.0,
    )
    def fake_forward(batch: np.ndarray, _weights: RouterWeights) -> np.ndarray:
        assert batch.shape[0] == 2
        return np.array(
            [
                [12.0, -12.0, -12.0, -12.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr("methods.router_family._router_forward", fake_forward)

    result = router.evaluate(bundle, state, probe_depth=2, diagnostic=True)
    # Confident query 0 probes m_base=1 list (1 candidate); uniform-entropy
    # query 1 saturates at m_max=4 lists (4 candidates). The probe budget is
    # observable through the native path's per-query diagnostics.
    assert result.per_query is not None
    assert [row["probe_count"] for row in result.per_query] == [1, 4]
    assert [row["candidates_after"] for row in result.per_query] == [1, 4]
    assert result.avg_computations == pytest.approx(2.5)
    assert result.recall_at_10 == pytest.approx(1.0)


def test_query_buffer_matches_full_and_nonfull_dataset_modes() -> None:
    raw_full, buffer_full = _query_buffer(
        index_full_dataset=True,
        n_points=10_000,
        repetitions=4,
        probe_depth=10,
        partitions=100,
        min_reps=2,
        k=10,
    )
    raw_subset, buffer_subset = _query_buffer(
        index_full_dataset=False,
        n_points=10_000,
        repetitions=4,
        probe_depth=10,
        partitions=100,
        min_reps=2,
        k=10,
    )

    assert raw_full == raw_subset == 4000
    assert buffer_full == 3072
    assert buffer_subset == 8000


def test_collect_candidates_ignores_out_of_range_bucket_ids() -> None:
    lookups = [_build_inverted(np.array([0, 1, 0], dtype=np.int32), 2)]
    candidates = _collect_candidates(
        np.array([[0, 5, -1]], dtype=np.int32),
        lookups=lookups,
        min_reps=1,
        buffer=16,
    )
    assert candidates.tolist() == [0, 2]


def test_exact_scores_for_cosine_use_normalized_inner_product() -> None:
    train_view = np.array(
        [
            [0.6, 0.8],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    query_vec = np.array([0.6, 0.8], dtype=np.float32)
    scores = _exact_scores_for_ids(
        train_view=train_view,
        train_sq_norms=None,
        query_vec=query_vec,
        ids=np.array([0, 1], dtype=np.int32),
        metric="cosine",
    )
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.6)


def test_lira_replay_reconstructs_selected_intermediate_part(monkeypatch: pytest.MonkeyPatch) -> None:
    initial_data_to_buckets = np.array([[0, -1], [1, -1]], dtype=np.int32)
    initial_cluster_ids = [[0], [1], [], []]
    data_scores = np.zeros((2, 4), dtype=np.float32)
    data_predicts = np.array([[True, True, False, False], [True, False, False, False]])
    calls: list[tuple[int, int]] = []

    def fake_apply(
        _data_scores: np.ndarray,
        _data_predicts: np.ndarray,
        _sorted_ids: np.ndarray,
        data_to_buckets: np.ndarray,
        cluster_ids: list[list[int]],
        *,
        n_mul: int,
        begin: int,
        end: int,
    ) -> None:
        calls.append((begin, end))
        bucket = 2 + len(calls) - 1
        data_to_buckets[0, 1] = bucket
        cluster_ids[bucket].append(0)

    monkeypatch.setattr(lira_runtime, "_apply_redundancy_by_model", fake_apply)

    cfg = lira_runtime.LiraConfig(dataset="glove10k", n_bkt=4, repa_step=3)
    replayed_buckets, replayed_clusters = lira_runtime._replay_repartition_state(
        initial_data_to_buckets,
        initial_cluster_ids,
        data_scores,
        data_predicts,
        cfg,
        selected_part=2,
    )

    assert calls == [(0, 1), (1, 2)]
    assert replayed_buckets[0, 1] == 3
    assert replayed_clusters[3] == [0]


def test_nvidia_smi_parser_accepts_rows_with_units(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = "0, 143 MiB\n1, 12 MiB\n"

    monkeypatch.setattr(lira_runtime.subprocess, "check_output", lambda *args, **kwargs: raw)

    idx, detail = lira_runtime._pick_idle_cuda_index_via_nvidia_smi()
    assert idx == 1
    assert "12 MB" in detail


def test_index_manifest_separates_shared_vectors_from_index_overhead(tmp_path: Path) -> None:
    exp_dir = tmp_path / "manifest_case"
    (exp_dir / "models").mkdir(parents=True)
    (exp_dir / "staging" / "lookups").mkdir(parents=True)
    np.save(exp_dir / "staging" / "train.npy", np.zeros((4, 2), dtype=np.float32))
    np.save(exp_dir / "staging" / "index.npy", np.zeros((4, 2), dtype=np.float32))
    np.save(exp_dir / "staging" / "point_to_buckets.npy", np.zeros((4, 1), dtype=np.int32))
    np.save(exp_dir / "staging" / "lookups" / "rep0_offsets.npy", np.array([0, 2, 4], dtype=np.int64))
    np.save(exp_dir / "staging" / "lookups" / "rep0_ids.npy", np.array([0, 1, 2, 3], dtype=np.int32))
    np.savez(
        exp_dir / "models" / "router_weights.npz",
        W1=np.zeros((1, 2, 1), dtype=np.float32),
        b1=np.zeros((1, 1), dtype=np.float32),
        W2=np.zeros((1, 1, 2), dtype=np.float32),
        b2=np.zeros((1, 2), dtype=np.float32),
    )

    manifest_path = write_index_manifest(exp_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["shared_vector_payload_mb"] > 0.0
    assert manifest["serving_footprint_mb"] > manifest["index_overhead_mb"]
    assert manifest["index_overhead_mb"] > 0.0
    assert any(row["component"] == "serving_staging" for row in manifest["index_overhead_components"])


def test_index_manifest_classifies_serving_and_nonserving_components(tmp_path: Path) -> None:
    exp_dir = tmp_path / "manifest_components"
    (exp_dir / "models").mkdir(parents=True)
    (exp_dir / "staging" / "lookups").mkdir(parents=True)
    (exp_dir / "staging" / "lira_inner_indexes").mkdir(parents=True)
    (exp_dir / "data").mkdir(parents=True)

    np.save(exp_dir / "staging" / "train.npy", np.zeros((2, 2), dtype=np.float32))
    np.save(exp_dir / "staging" / "index.npy", np.zeros((2, 2), dtype=np.float32))
    np.save(exp_dir / "staging" / "point_to_buckets.npy", np.zeros((2, 1), dtype=np.int32))
    np.save(exp_dir / "staging" / "lookups" / "rep0_offsets.npy", np.array([0, 1, 2], dtype=np.int64))
    np.save(exp_dir / "staging" / "lookups" / "rep0_ids.npy", np.array([0, 1], dtype=np.int32))
    (exp_dir / "staging" / "lira_inner_indexes" / "bucket0.bin").write_bytes(b"inner-index")
    (exp_dir / "data" / "lira_threshold_part0.csv").write_text("threshold,nprobe\n0.1,4\n", encoding="utf-8")
    np.savez(
        exp_dir / "models" / "router_weights.npz",
        W1=np.zeros((1, 2, 1), dtype=np.float32),
        b1=np.zeros((1, 1), dtype=np.float32),
        W2=np.zeros((1, 1, 2), dtype=np.float32),
        b2=np.zeros((1, 2), dtype=np.float32),
    )

    manifest = json.loads(write_index_manifest(exp_dir).read_text(encoding="utf-8"))

    components = {row["component"] for row in manifest["components"]}
    serving_components = {row["component"] for row in manifest["serving_components"]}
    overhead_components = {row["component"] for row in manifest["index_overhead_components"]}

    assert "lira_data" in components
    assert "lira_data" not in serving_components
    assert "lira_data" not in overhead_components
    assert "lira_inner_indexes" in serving_components
    assert "models" in serving_components
    assert "lookups" in serving_components
    assert manifest["shared_vector_payload_mb"] > 0.0
    assert manifest["serving_footprint_mb"] > manifest["index_overhead_mb"]




def test_candidate_stats_modes_are_explicit() -> None:
    list_sizes = np.array([3, 5, 7], dtype=np.int64)
    probe_lists = np.array([[0, 1], [1, 2]], dtype=np.int64)
    ivf_stats = ivf_candidate_stats(list_sizes, probe_lists)
    assert ivf_stats.mean == pytest.approx(10.0)
    assert ivf_stats.minimum == pytest.approx(8.0)
    assert ivf_stats.maximum == pytest.approx(12.0)
    assert ivf_stats.mode == AVG_COMPUTATIONS_MODE_IVF

    hnsw_stats = hnsw_candidate_stats(42.0, 6)
    assert hnsw_stats.mean == pytest.approx(7.0)
    assert hnsw_stats.minimum == pytest.approx(7.0)
    assert hnsw_stats.maximum == pytest.approx(7.0)
    assert hnsw_stats.mode == AVG_COMPUTATIONS_MODE_HNSW


def test_native_adc_score_supports_non_8bit_table_widths() -> None:
    import methods.router_family as router_family

    assert router_family._NATIVE_BACKEND == "cpp"

    rng = np.random.default_rng(0)
    for ksub in (2, 16, 256):
        table_stack = rng.normal(size=(3, 4, ksub)).astype(np.float32)
        table_idx = rng.integers(0, 3, size=20, dtype=np.intp)
        codes = rng.integers(0, ksub, size=(20, 4), dtype=np.uint8)
        expected = table_stack[table_idx[:, None], np.arange(4)[None, :], codes].sum(axis=1)
        actual = router_family._adc_score_native(
            np.ascontiguousarray(table_stack),
            np.ascontiguousarray(table_idx),
            np.ascontiguousarray(codes),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_native_adc_score_reads_packed_subbyte_codes() -> None:
    import methods.router_family as router_family

    assert router_family._NATIVE_BACKEND == "cpp"

    rng = np.random.default_rng(2)
    for bits in (4, 6):
        ksub = 1 << bits
        m = 5
        table_stack = rng.normal(size=(2, m, ksub)).astype(np.float32)
        table_idx = rng.integers(0, 2, size=17, dtype=np.intp)
        unpacked = rng.integers(0, ksub, size=(17, m), dtype=np.uint8)
        packed = np.zeros((17, packed_code_size(m, bits)), dtype=np.uint8)
        for j in range(m):
            bit_off = j * bits
            byte_idx = bit_off // 8
            shift = bit_off % 8
            values = unpacked[:, j].astype(np.uint16)
            packed[:, byte_idx] |= ((values << shift) & 0xFF).astype(np.uint8)
            spill = shift + bits - 8
            if spill > 0:
                packed[:, byte_idx + 1] |= (values >> (bits - spill)).astype(np.uint8)
        expected = table_stack[table_idx[:, None], np.arange(m)[None, :], unpacked].sum(axis=1)
        actual = router_family._adc_score_native(
            np.ascontiguousarray(table_stack),
            np.ascontiguousarray(table_idx),
            np.ascontiguousarray(packed),
            m,
            bits,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_batched_pq_serving_scores_full_probed_union_for_single_repetition(tmp_path: Path) -> None:
    pytest.importorskip("faiss")

    index_train = np.array(
        [
            [10.0, 10.0],
            [9.0, 9.0],
            [8.0, 8.0],
            [7.0, 7.0],
            [6.0, 6.0],
            [5.0, 5.0],
            [4.0, 4.0],
            [3.0, 3.0],
            [2.0, 2.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    bundle = LearnedDataset(
        dataset="sift",
        router_train=index_train,
        router_neighbors=np.arange(10, dtype=np.int32).reshape(10, 1),
        index_train=index_train,
        queries=np.array([[0.0, 0.0]], dtype=np.float32),
        eval_neighbors=np.array([[9]], dtype=np.int32),
        sample_ids=None,
    )
    cfg = RouterConfig(
        dataset="sift",
        method="LRIVF+PQ",
        init_mode="ivf",
        repetitions=1,
        partitions=2,
        hidden=2,
        k=1,
        min_reps=1,
        probe_depth=2,
        probing_strategy="fixed",
        query_batch_size=8,
        pq_enabled=True,
        pq_m=1,
        pq_bits=1,
        return_candidates_k=10,
        seed=0,
    )
    weights = RouterWeights(
        W1=np.zeros((2, 2), dtype=np.float32),
        b1=np.zeros(2, dtype=np.float32),
        W2=np.zeros((2, 2), dtype=np.float32),
        b2=np.array([1.0, 0.0], dtype=np.float32),
    )
    lookups = [
        (
            np.array([0, 4, 8], dtype=np.int64),
            np.array([9, 0, 1, 2, 9, 3, 4, 5], dtype=np.int32),
        )
    ]
    codebooks = np.zeros((1, 2, 2), dtype=np.float32)
    codes = np.zeros((10, 1), dtype=np.uint8)
    state = FitState(
        exp_dir=tmp_path,
        weights=[weights],
        lookups=lookups,
        point_to_buckets=np.zeros((10, 1), dtype=np.int32),
        train_seconds=0.0,
        index_seconds=0.0,
        ivf_centroids=np.zeros((2, 2), dtype=np.float32),
        ivf_list_ids=np.zeros(10, dtype=np.int32),
        pq_codebooks=codebooks,
        pq_codes=codes,
        pq_engine=FaissPQEngine.from_codebooks(codebooks, bits=1),
    )

    result = RouterFamily(cfg).evaluate(bundle, state, probe_depth=2, diagnostic=True)

    # Single-repetition serving must score the full union of the probed
    # lists: buckets {9,0,1,2} and {9,3,4,5} deduplicate to 7 candidates.
    # (Frequency-aware truncation remains the contract for repeated-lookup
    # methods and is covered by the collect_candidates_cpp test.)
    assert result.avg_computations == pytest.approx(7.0)
    assert result.recall_at_10 == pytest.approx(1.0)
    assert result.per_query is not None
    assert result.per_query[0]["candidates_after"] == 7


def test_batched_pq_serving_emits_native_per_query_ambiguity(tmp_path: Path) -> None:
    pytest.importorskip("faiss")

    rng = np.random.default_rng(3)
    index_train = rng.normal(size=(64, 4)).astype(np.float32)
    bundle = LearnedDataset(
        dataset="sift",
        router_train=index_train,
        router_neighbors=np.arange(64, dtype=np.int32).reshape(64, 1),
        index_train=index_train,
        queries=index_train[:2].copy(),
        eval_neighbors=np.array([[0], [1]], dtype=np.int32),
        sample_ids=None,
    )
    cfg = RouterConfig(
        dataset="sift",
        method="LRIVF+PQ",
        init_mode="ivf",
        repetitions=1,
        partitions=2,
        hidden=2,
        k=1,
        min_reps=1,
        probe_depth=2,
        probing_strategy="fixed",
        query_batch_size=8,
        pq_enabled=True,
        pq_m=2,
        pq_bits=2,
        pq_prefilter_enabled=True,
        pq_prefilter_subquantizers=1,
        pq_prefilter_min_candidates=1,
        adaptive_keep_enabled=True,
        difficulty_keep_enabled=True,
        adaptive_keep_min_fraction=0.25,
        adaptive_keep_max_fraction=0.75,
        return_candidates_k=8,
        seed=0,
    )
    weights = RouterWeights(
        W1=np.zeros((4, 2), dtype=np.float32),
        b1=np.zeros(2, dtype=np.float32),
        W2=np.zeros((2, 2), dtype=np.float32),
        b2=np.array([1.0, 0.0], dtype=np.float32),
    )
    assign = (np.arange(64, dtype=np.int32) % 2).astype(np.int32)
    lookups = [_build_inverted(assign, 2)]
    centroids = np.stack([index_train[assign == 0].mean(0), index_train[assign == 1].mean(0)])
    pq_codebooks, pq_codes, pq_engine, pq_dim_perm = _build_pq_artifacts(
        index_train, centroids=centroids.astype(np.float32), list_ids=assign, cfg=cfg
    )
    state = FitState(
        exp_dir=tmp_path,
        weights=[weights],
        lookups=lookups,
        point_to_buckets=assign[:, None],
        train_seconds=0.0,
        index_seconds=0.0,
        ivf_centroids=centroids.astype(np.float32),
        ivf_list_ids=assign,
        pq_codebooks=pq_codebooks,
        pq_codes=pq_codes,
        pq_engine=pq_engine,
        pq_dim_perm=pq_dim_perm,
    )

    result = RouterFamily(cfg).evaluate(bundle, state, probe_depth=2, diagnostic=True)

    assert result.per_query is not None
    for row in result.per_query:
        # Native path computes a per-query prefix ambiguity in [0, 1] and a
        # realized keep fraction inside the configured keep range.
        assert 0.0 <= row["prefix_pq_ambiguity"] <= 1.0
        assert 0.25 - 1e-6 <= row["keep_fraction"] <= 0.75 + 1e-6
    assert result.avg_prefix_ambiguity is not None


def test_faiss_pq_engine_keeps_sub_byte_codes_packed() -> None:
    pytest.importorskip("faiss")

    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 12)).astype(np.float32)
    for bits in (4, 5, 6, 7, 8):
        engine = FaissPQEngine(12, 3, bits)
        engine.train(x[:500], seed=0)
        codes = engine.encode(x[500:520])
        packed = engine._pq.compute_codes(x[500:520])
        assert codes.shape == (20, 3 if bits == 8 else packed_code_size(3, bits))
        np.testing.assert_array_equal(codes, packed.reshape(codes.shape))
        decoded_faiss = engine._pq.decode(packed)
        codebooks = engine.get_codebooks()
        unpacked = unpack_pq_codes(codes, m=engine.m, bits=bits)
        decoded_local = np.concatenate(
            [codebooks[i, unpacked[:, i]] for i in range(unpacked.shape[1])],
            axis=1,
        )
        np.testing.assert_allclose(decoded_local, decoded_faiss, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(engine.decode_serving_codes(codes), decoded_faiss, rtol=0.0, atol=0.0)


def test_collect_candidates_cpp_is_deterministic_with_truncation() -> None:
    import methods.router_family as router_family

    assert router_family._NATIVE_BACKEND == "cpp"

    rng = np.random.default_rng(1)
    lookups = [
        _build_inverted(rng.integers(0, 8, size=50, dtype=np.int32), 8)
        for _ in range(3)
    ]
    topm = rng.integers(0, 8, size=(3, 4), dtype=np.int32)
    actual = _collect_candidates(topm, lookups=lookups, min_reps=2, buffer=20)

    gathered = []
    for rep, row in enumerate(topm):
        offsets, ids = lookups[rep]
        for bucket in row:
            gathered.extend(ids[offsets[bucket] : offsets[bucket + 1]].tolist())
    uniq, freq = np.unique(np.asarray(gathered, dtype=np.int32), return_counts=True)
    mask = freq >= 2
    expected = uniq[mask]
    expected_freq = freq[mask]
    order = np.lexsort((expected, -expected_freq))[:20]
    np.testing.assert_array_equal(actual, expected[order].astype(np.int32, copy=False))


def test_collect_candidates_has_no_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import methods.router_family as router_family

    monkeypatch.setattr(router_family, "_HAS_NATIVE_OPS", False)
    monkeypatch.setattr(router_family, "_CPP_IMPORT_ERROR", ImportError("missing test backend"))
    with pytest.raises(RuntimeError, match="no Python/Cython fallback"):
        _collect_candidates(
            np.zeros((1, 1), dtype=np.int32),
            lookups=[(np.array([0, 0], dtype=np.int64), np.empty(0, dtype=np.int32))],
            min_reps=1,
            buffer=1,
        )
