from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from artifacts import write_json
from cli_run_competitiveness import _validate_checkpoint_compatibility
from method_registry import (
    COMPETITIVENESS_METHODS,
    LRIVFPQ_ABLATION_VARIANTS,
    METHODS,
    canonical_method_id,
)
from measurement_contract import (
    PROPOSED_QUERY_SCHEDULES,
    distance_scoring_equivalent_work,
    ivf_candidate_stats,
    serving_payload_metrics,
    summarize_timing_trials,
    timing_contract_metrics,
)
from methods.router_family import (
    _ablation_config_contract,
    _resolve_ablation_from_checkpoint,
    make_router_method,
)
from methods.bliss import Bliss
from methods.lira import Lira
from run_contract import (
    build_run_request,
    dataset_fingerprint,
    mark_completed_cell,
    validate_completed_cell,
    write_run_request,
)


def test_work_equivalent_resumes_survivors_without_double_counting_prefix() -> None:
    value = distance_scoring_equivalent_work(
        dimension=100,
        exact_candidates=256,
        candidates_before_prefix=53_245,
        candidates_after_prefix=32_456,
        pq_m=25,
        prefix_m=12,
    )
    assert value == pytest.approx(256 + 53_245 * 12 / 100 + 32_456 * 13 / 100)
    assert value == pytest.approx(10_864.68)


def test_timing_contract_selects_median_wall_trial_and_reports_iqr() -> None:
    summary = summarize_timing_trials(
        batch_size=256,
        query_count=100,
        warmup_queries=32,
        wall_seconds=[2.0, 1.0, 3.0],
        process_cpu_seconds=[4.0, 3.0, 5.0],
    )
    assert summary.selected_trial == 0
    assert summary.wall_seconds_median == pytest.approx(2.0)
    assert summary.wall_seconds_iqr == pytest.approx(1.0)
    assert summary.qps_median == pytest.approx(50.0)


def test_timing_contract_rejects_mismatched_modes_or_warmups() -> None:
    def summary(batch_size: int, warmup_queries: int):
        return summarize_timing_trials(
            batch_size=batch_size,
            query_count=100,
            warmup_queries=warmup_queries,
            wall_seconds=[1.0, 1.1, 0.9],
            process_cpu_seconds=[2.0, 2.1, 1.9],
        )

    with pytest.raises(ValueError, match="batch-1 and batch-256"):
        timing_contract_metrics(batch1=summary(2, 32), batch256=summary(256, 32))
    with pytest.raises(ValueError, match="warm-up"):
        timing_contract_metrics(batch1=summary(1, 16), batch256=summary(256, 32))


def test_measurement_contract_rejects_invalid_accounting_inputs() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        serving_payload_metrics(serialized_artifacts_mb=-1.0)
    with pytest.raises(ValueError, match="candidate counts"):
        distance_scoring_equivalent_work(dimension=100, exact_candidates=-1.0)
    with pytest.raises(ValueError, match="survivors"):
        distance_scoring_equivalent_work(
            dimension=100,
            candidates_before_prefix=10,
            candidates_after_prefix=11,
            pq_m=8,
            prefix_m=4,
        )


def test_storage_contract_counts_one_canonical_corpus_only_when_required() -> None:
    exact = serving_payload_metrics(
        serialized_artifacts_mb=20.0,
        external_vector_payload_mb=400.0,
        canonical_vector_payload_mb=400.0,
        requires_full_vectors=True,
    )
    codes_only = serving_payload_metrics(
        serialized_artifacts_mb=25.0,
        external_vector_payload_mb=0.0,
        canonical_vector_payload_mb=400.0,
        requires_full_vectors=False,
    )
    assert exact["total_serving_payload_mb"] == pytest.approx(420.0)
    assert exact["incremental_structure_mb"] == pytest.approx(20.0)
    assert exact["index_size_without_vectors_mb"] == pytest.approx(20.0)
    assert exact["index_size_with_vectors_mb"] == pytest.approx(420.0)
    assert exact["required_serving_payload_mb"] == pytest.approx(420.0)
    assert codes_only["total_serving_payload_mb"] == pytest.approx(25.0)
    assert codes_only["incremental_structure_mb"] == pytest.approx(25.0)
    assert codes_only["index_size_without_vectors_mb"] == pytest.approx(25.0)
    assert codes_only["index_size_with_vectors_mb"] == pytest.approx(425.0)
    assert codes_only["required_serving_payload_mb"] == pytest.approx(25.0)


def test_query_schedules_have_distinct_reachable_caps() -> None:
    assert [schedule.operating_point_id for schedule in PROPOSED_QUERY_SCHEDULES] == [
        "economy",
        "economy-balanced",
        "balanced",
        "balanced-recall",
        "recall-oriented",
    ]
    for schedule in PROPOSED_QUERY_SCHEDULES:
        assert schedule.m_base < schedule.m_max <= schedule.analytical_ceiling


def test_lira_economy_threshold_cannot_collapse_quality_for_zero_work() -> None:
    points = Lira("glove10k")._threshold_points(
        [
            {"threshold": 0.99, "nprobe": 0.0, "recall10_at_10": 0.0, "avg_computations": 0.0},
            {"threshold": 0.75, "nprobe": 6.0, "recall10_at_10": 0.76, "avg_computations": 50.0},
            {"threshold": 0.50, "nprobe": 10.0, "recall10_at_10": 0.80, "avg_computations": 100.0},
            {"threshold": 0.25, "nprobe": 18.0, "recall10_at_10": 0.90, "avg_computations": 220.0},
        ]
    )
    assert [point_id for point_id, _ in points] == [
        "threshold-economy",
        "threshold-selected",
        "threshold-recall",
    ]
    assert points[0][1]["recall10_at_10"] == pytest.approx(0.76)
    assert points[1][1]["nprobe"] == pytest.approx(10.0)
    assert points[2][1]["recall10_at_10"] == pytest.approx(0.90)




def test_ivf_candidate_accounting_ignores_quantizer_padding() -> None:
    stats = ivf_candidate_stats(
        np.asarray([10, 20, 30], dtype=np.int64),
        np.asarray([[0, 2, -1], [1, -1, -1]], dtype=np.int64),
    )
    assert stats.mean == pytest.approx(30.0)
    assert stats.minimum == pytest.approx(20.0)
    assert stats.maximum == pytest.approx(40.0)


def test_release_method_surface_has_one_identity_for_every_final_variant() -> None:
    assert set(LRIVFPQ_ABLATION_VARIANTS) == {
        "LRIVF+PQ-NoMultiAssign",
        "LRIVF+PQ-FixedProbe",
        "LRIVF+PQ-NoCascade",
        "LRIVF+PQ-StandardCodes",
    }
    with pytest.raises(ValueError):
        canonical_method_id("LRIVF-PQ")
    assert METHODS["LRIVF"].display_name == "LR-IVF (exact)"
    assert METHODS["LRIVF+PQ"].display_name == "LR-IVF"
    assert METHODS["LRIVF"].family == "lrivf"
    assert METHODS["LRIVF+PQ"].family == "lrivfpq"
    assert METHODS["IVFPQ"].requires_full_vectors is False
    assert METHODS["IVFPQ+R"].requires_full_vectors is True
    assert METHODS["LRIVF+PQ"].requires_full_vectors is True
    assert METHODS["LRIVF+PQ-CodesOnly"].requires_full_vectors is False
    assert METHODS["LRIVF+PQ-CodesOnly"].exact_rerank is False
    assert "LRIVF+PQ-CodesOnly" in COMPETITIVENESS_METHODS
    for method_id in (*COMPETITIVENESS_METHODS, *LRIVFPQ_ABLATION_VARIANTS):
        spec = METHODS[method_id]
        assert spec.display_name
        assert spec.serving_mode




def test_each_causal_ablation_changes_only_its_declared_surface() -> None:
    full = make_router_method("LRIVF+PQ", "sift", seed=2).cfg
    no_multi = make_router_method("LRIVF+PQ-NoMultiAssign", "sift", seed=2).cfg
    fixed = make_router_method("LRIVF+PQ-FixedProbe", "sift", seed=2).cfg
    no_cascade = make_router_method("LRIVF+PQ-NoCascade", "sift", seed=2).cfg
    standard = make_router_method("LRIVF+PQ-StandardCodes", "sift", seed=2).cfg

    assert no_multi.assignment_strategy == "single"
    assert no_multi.max_assignments == 1
    assert fixed.probing_strategy == "fixed"
    assert fixed.probe_depth == 7
    assert no_cascade.pq_prefilter_enabled is False
    assert no_cascade.pq_m == full.pq_m and no_cascade.pq_bits == full.pq_bits
    assert standard.pq_bits == 8 and standard.pq_m == 16
    assert standard.pq_prefilter_enabled is full.pq_prefilter_enabled
    for variant in (no_multi, fixed, no_cascade, standard):
        assert variant.seed == full.seed
        assert variant.init_mode == full.init_mode
        assert variant.hidden == full.hidden
        assert variant.epochs == full.epochs
        assert variant.prepare_k == full.prepare_k


def test_checkpoint_resolution_preserves_one_causal_ablation_axis() -> None:
    full = make_router_method("LRIVF+PQ", "gist", seed=1).cfg
    source = json.loads(json.dumps({
        **full.__dict__,
        "pq_m": 96,
        "pq_bits": 6,
        "pq_prefilter_subquantizers": 32,
        "adaptive_keep_min_fraction": 0.41,
        "adaptive_keep_max_fraction": 0.91,
    }))
    for method in (
        "LRIVF+PQ-NoMultiAssign",
        "LRIVF+PQ-FixedProbe",
        "LRIVF+PQ-NoCascade",
        "LRIVF+PQ-StandardCodes",
    ):
        resolved = _resolve_ablation_from_checkpoint(
            make_router_method(method, "gist", seed=1).cfg,
            source,
        )
        contract = _ablation_config_contract(source_cfg=source, resolved_cfg=resolved)
        assert contract["status"] == "validated"
        assert resolved.adaptive_keep_min_fraction == pytest.approx(0.41)
        assert resolved.adaptive_keep_max_fraction == pytest.approx(0.91)
        if method == "LRIVF+PQ-StandardCodes":
            assert (resolved.pq_m, resolved.pq_bits) == (16, 8)
        else:
            assert (resolved.pq_m, resolved.pq_bits) == (96, 6)


def test_resume_marker_is_hash_and_artifact_strict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    dataset_root = data_root / "glove10k"
    dataset_root.mkdir(parents=True)
    for name in ("train.npy", "queries.npy", "neighbors100.npy"):
        (dataset_root / name).write_bytes(name.encode())
    monkeypatch.setattr("run_contract.git_state", lambda _root: {
        "git_sha": "abc", "git_branch": "test", "git_dirty": False,
        "git_diff_sha256": None, "git_status": [],
    })
    monkeypatch.setattr("run_contract.runtime_source_manifest", lambda _root: {"schema_version": 1, "files": [], "fingerprint": "source-a"})
    monkeypatch.setattr("run_contract.runtime_environment_identity", lambda: {"fingerprint": "environment-a"})
    request = build_run_request(
        repo_root=tmp_path,
        data_root=data_root,
        dataset="glove10k",
        method_id="IVF",
        requested_method="IVF",
        seed=0,
        config={"nprobe": 10},
        study="competitiveness",
    )
    exp_dir = tmp_path / "cell"
    write_run_request(exp_dir, request)
    for name in (
        "config.json",
        "index_manifest.json",
        "competitiveness_summary.json",
        "timing_breakdown.json",
        "candidate_budget_breakdown.json",
    ):
        write_json(exp_dir / name, {"ok": True})
    mark_completed_cell(exp_dir, request, {"result": 1})
    assert validate_completed_cell(exp_dir, request) == (True, "validated")
    (exp_dir / "index_manifest.json").unlink()
    valid, reason = validate_completed_cell(exp_dir, request)
    assert not valid and "index_manifest.json" in reason


def test_dataset_fingerprint_ignores_metadata_only_rewrites(tmp_path: Path) -> None:
    dataset_root = tmp_path / "glove10k"
    dataset_root.mkdir()
    paths = []
    for name in ("train.npy", "queries.npy", "neighbors100.npy"):
        path = dataset_root / name
        path.write_bytes(f"stable-{name}".encode())
        paths.append(path)

    before = dataset_fingerprint("glove10k", tmp_path)
    for offset, path in enumerate(paths, start=1):
        payload = path.read_bytes()
        path.write_bytes(payload)
        previous_mtime = int(before["files"][offset - 1]["mtime_ns"])
        os.utime(path, ns=(previous_mtime + offset, previous_mtime + offset))
    after_rewrite = dataset_fingerprint("glove10k", tmp_path)

    assert before["fingerprint"] == after_rewrite["fingerprint"]
    assert before["identity"] == after_rewrite["identity"]
    assert [item["mtime_ns"] for item in before["files"]] != [
        item["mtime_ns"] for item in after_rewrite["files"]
    ]

    paths[1].write_bytes(b"changed-query-content")
    after_content_change = dataset_fingerprint("glove10k", tmp_path)
    assert after_content_change["fingerprint"] != before["fingerprint"]


def test_checkpoint_reuse_rejects_code_or_dataset_drift(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    source = {
        "request_hash": "source-hash",
        "dataset": "glove10k",
        "seed": 0,
        "dataset_fingerprint": "data-a",
        "runtime_source_fingerprint": "source-a",
        "runtime_environment_fingerprint": "environment-a",
    }
    write_json(checkpoint / "run_request.json", source)
    write_json(checkpoint / "RUN_DONE.json", {"request_hash": "source-hash"})
    _validate_checkpoint_compatibility(checkpoint, dict(source))
    changed = {**source, "dataset_fingerprint": "data-b"}
    with pytest.raises(RuntimeError, match="dataset_fingerprint"):
        _validate_checkpoint_compatibility(checkpoint, changed)








def test_learned_control_wrapper_exposes_checkpoint_reuse() -> None:
    import inspect

    signature = inspect.signature(Bliss.run_competitiveness)
    assert "router_checkpoint_dir" in signature.parameters


def test_every_checkpoint_sharing_method_accepts_the_checkpoint_kwarg() -> None:
    """Guard the wrapper signatures the campaign actually calls.

    ``cli_run_competitiveness`` injects ``router_checkpoint_dir`` for every
    method in these sets. A public wrapper that forwards to ``_LRIVFVariant``
    but omits the parameter raises ``TypeError`` only once the campaign reaches
    that cell -- hours or days in. The method list is derived from the CLI's own
    sets so a newly added checkpoint-sharing method cannot escape this check.
    """

    import inspect

    from cli_run_competitiveness import (
        _CHECKPOINT_ABLATIONS,
        _SHARED_MADAPT_INDEX_MODES,
        _TRAINED_ROUTER_SOURCES,
        _make_method,
    )

    sharing = sorted(
        _CHECKPOINT_ABLATIONS | _SHARED_MADAPT_INDEX_MODES | set(_TRAINED_ROUTER_SOURCES)
    )
    assert sharing, "expected at least one checkpoint-sharing method"

    for method_id in sharing:
        instance = _make_method(method_id, "glove10k", seed=0)
        for entry_point in ("run_competitiveness", "run_competitiveness_sweep"):
            call = getattr(instance, entry_point, None)
            if call is None:
                continue
            parameters = inspect.signature(call).parameters
            assert "router_checkpoint_dir" in parameters, (
                f"{method_id}.{entry_point}() cannot accept router_checkpoint_dir; "
                "the campaign injects it and would fail at run time"
            )
