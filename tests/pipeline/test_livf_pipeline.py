from __future__ import annotations

from pathlib import Path

import pytest

from livf import LIVFConfig, LIVFPQConfig, make_livf, make_livfpq
from measurement_contract import (
    AVG_COMPUTATIONS_MODE_PQ_CASCADE,
    AVG_COMPUTATIONS_MODE_ROUTER,
    INDEX_OVERHEAD_MODE,
    QUERY_MEM_MODE_ISOLATED,
)
from methods.router_family import QueryResult, RouterConfig, RouterFamily
from tests.helpers import tiny_fit_state, tiny_l2_bundle


def test_livf_evaluate_pipeline_returns_perfect_recall(tmp_path: Path) -> None:
    bundle = tiny_l2_bundle()
    cfg = RouterConfig(
        dataset="sift",
        method="LIVF",
        init_mode="ivf",
        repetitions=1,
        partitions=2,
        hidden=2,
        k=1,
        min_reps=1,
        query_batch_size=8,
        probe_depth=1,
        probing_strategy="fixed",
        pq_enabled=False,
        seed=0,
    )
    state = tiny_fit_state(tmp_path / "livf", pq_enabled=False)
    result = RouterFamily(cfg).evaluate(bundle, state, probe_depth=1)
    assert result.recall_at_10 == pytest.approx(1.0)
    # single-repetition serving scores the full union of the probed list (2 points per bucket)
    assert result.avg_computations == pytest.approx(2.0)
    assert result.qps is not None and result.qps > 0


def test_livfpq_pq_evaluate_pipeline_returns_perfect_recall(tmp_path: Path) -> None:
    bundle = tiny_l2_bundle()
    cfg = RouterConfig(
        dataset="sift",
        method="LIVF+PQ",
        init_mode="ivf",
        repetitions=1,
        partitions=2,
        hidden=2,
        k=1,
        min_reps=1,
        query_batch_size=8,
        probe_depth=1,
        probing_strategy="fixed",
        pq_enabled=True,
        pq_m=2,
        pq_bits=1,
        return_candidates_k=2,
        seed=0,
    )
    state = tiny_fit_state(tmp_path / "livfpq", pq_enabled=True)
    result = RouterFamily(cfg).evaluate(bundle, state, probe_depth=1)
    assert result.recall_at_10 == pytest.approx(1.0)
    # single-repetition serving scores the full union of the probed list (2 points per bucket)
    assert result.avg_computations == pytest.approx(2.0)
    assert result.qps is not None and result.qps > 0


@pytest.mark.parametrize("pq_enabled", [False, True], ids=["livf", "livfpq"])
def test_run_competitiveness_pipeline_emits_paper_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pq_enabled: bool,
) -> None:
    bundle = tiny_l2_bundle()
    router = (
        make_livfpq("sift", config=LIVFPQConfig())
        if pq_enabled
        else make_livf("sift", config=LIVFConfig())
    )
    exp_dir = tmp_path / ("livfpq" if pq_enabled else "livf")
    state = tiny_fit_state(exp_dir, pq_enabled=pq_enabled)

    def fake_load(*_args: object, **_kwargs: object):
        return bundle

    def fake_fit(self: RouterFamily, loaded, run_dir: Path, *, data_root: Path):
        assert loaded is bundle
        assert run_dir == exp_dir
        return state

    def fake_isolated_query_memory(**_kwargs: object) -> dict[str, float]:
        return {
            "query_mem_delta_mb_isolated": 1.5,
            "isolated_avg_computations": 999.0,
            "isolated_qps": 888.0,
        }

    def fake_evaluate(
        self: RouterFamily,
        loaded,
        fit_state,
        *,
        probe_depth: int,
        diagnostic: bool = False,
        query_limit: int | None = None,
        compute_quality: bool = True,
    ) -> QueryResult:
        assert loaded is bundle
        assert fit_state is state
        assert probe_depth == int(self.cfg.probe_depth)
        assert query_limit is None or query_limit == bundle.queries.shape[0]
        assert compute_quality is diagnostic
        return QueryResult(
            probe_depth=probe_depth,
            recall_at_10=0.9,
            avg_computations=12.0,
            computation_min=5.0,
            computation_max=20.0,
            qps=34.0,
            query_mem_delta_mb=0.25,
            timing_breakdown={
                "probe_s": 0.1,
                "prefilter_s": 0.2,
                "adc_s": 0.3,
                "rerank_s": 0.4,
                "total_s": 1.0,
            },
            candidates_before_prefilter=24.0,
            exact_rerank_count=8.0,
            avg_probe_count=float(probe_depth),
            query_cpu_s=0.01,
            per_query=[
                {"recall": 1.0, "candidates_after": 10, "candidates_before": 20, "rerank_count": 7},
                {"recall": 0.8, "candidates_after": 14, "candidates_before": 28, "rerank_count": 9},
            ],
        )

    monkeypatch.setattr("methods.router_family.load_learned_dataset", fake_load)
    monkeypatch.setattr(RouterFamily, "fit", fake_fit)
    monkeypatch.setattr(RouterFamily, "evaluate", fake_evaluate)
    monkeypatch.setattr("methods.router_family._isolated_query_memory", fake_isolated_query_memory)

    row = router.run_competitiveness(data_root=tmp_path, exp_dir=exp_dir, force_prepare=False)

    assert row["method"] == ("LIVF+PQ" if pq_enabled else "LIVF")
    assert row["recall_at_10"] == pytest.approx(0.9)
    assert row["avg_computations"] == pytest.approx(12.0)
    assert row["qps"] == pytest.approx(34.0)
    assert row["qps_batch_256"] == pytest.approx(34.0)
    assert row["qps_batch_1"] == pytest.approx(34.0)
    assert row["isolated_qps"] == pytest.approx(888.0)
    assert row["isolated_avg_computations"] == pytest.approx(999.0)
    assert row["avg_computations_mode"] == (
        AVG_COMPUTATIONS_MODE_PQ_CASCADE if pq_enabled else AVG_COMPUTATIONS_MODE_ROUTER
    )
    assert row["index_size_mode"] == INDEX_OVERHEAD_MODE
    assert row["index_size_mb"] == pytest.approx(row["index_overhead_mb"])
    assert row["query_mem_delta_mode"] == QUERY_MEM_MODE_ISOLATED
    assert row["query_mem_delta_mb"] == pytest.approx(1.5)
    assert row["native_backend"]
    assert row["timing_total_s"] == pytest.approx(1.0)
    assert row["candidates_before_prefilter"] == pytest.approx(24.0)
    assert row["exact_rerank_count"] == pytest.approx(8.0)
    assert Path(str(row["experiment_dir"])) == exp_dir
    assert (exp_dir / "timing_breakdown.json").exists()
    assert (exp_dir / "candidate_budget_breakdown.json").exists()
    assert (exp_dir / "per_query_debug.csv").exists()
