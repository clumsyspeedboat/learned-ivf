"""ScaNN baseline: wiring (always) and a tiny end-to-end build (only where the scann package imports)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import cli_run_competitiveness as runner
from method_registry import METHODS
from pipeline import plan

REPO = Path(__file__).resolve().parents[2]


def test_scann_is_a_qps_only_classical_baseline():
    assert "ScaNN" in METHODS
    assert runner.classical_sweep("ScaNN") == (3, 5, 7, 10, 14, 20, 30, 50)
    assert "ScaNN" in plan.QPS_METHODS
    for campaign in ("paper", "addon", "addon2", "addon2-smoke", "addon-smoke"):
        assert all(m != "ScaNN" for _, _, m, _ in plan.matrix(campaign))
    assert sum(1 for c in plan.matrix("qps") if c[2] == "ScaNN") == len(plan.DATASETS)


def test_scann_fields_stay_empty_for_work_metrics():
    from report.collect import work_columns
    row = {"avg_computations": None, "distance_scoring_equivalent_work": None, "candidates_before_prefilter": None}
    assert work_columns("ScaNN", row) == {"work_scoring_equivalent": "", "work_postings": "", "work_reported": ""}


def test_scann_index_files_count_as_serving_payload(tmp_path):
    from index_manifest import build_index_manifest
    d = tmp_path / "staging" / "scann"
    d.mkdir(parents=True)
    (d / "dataset.npy").write_bytes(b"x" * 4096)
    (d / "ah_codebook.pb").write_bytes(b"y" * 100)
    manifest = build_index_manifest(tmp_path)
    assert manifest["serving_footprint_bytes"] == 4196


def test_scann_builds_and_reports_recall_without_work(tmp_path):
    sys.path.insert(0, str(REPO / "build" / "pydeps-scann"))
    try:
        import scann  # noqa: F401
    except Exception:
        pytest.skip("scann is not importable in this interpreter")
    from methods.scann_baseline import Scann
    from methods.faiss_baselines import FaissConfig
    rng = np.random.default_rng(0)
    train = rng.normal(size=(2000, 16)).astype(np.float32)
    queries = train[:50] + 0.01 * rng.normal(size=(50, 16)).astype(np.float32)
    method = Scann(FaissConfig(dataset="glove10k", index_seed=0))
    neighbors = np.argsort(-(queries @ train.T), axis=1)[:, :100].astype(np.int32)
    from tests.helpers import write_converted_queries
    write_converted_queries(tmp_path, "glove10k", queries, neighbors)
    rows = method.run_sweep(train, queries, neighbors, tmp_path / "x", data_root=tmp_path, operating_points=(3, 10))
    assert [r["operating_point_id"] for r in rows] == ["num_leaves_to_search-3", "num_leaves_to_search-10"]
    assert rows[1]["recall_at_10"] >= rows[0]["recall_at_10"] > 0.0
    assert all(r["avg_computations"] is None and r["distance_scoring_equivalent_work"] is None for r in rows)
    assert all(r["qps_batch_256"] > 0 and r["qps_batch_1"] > 0 for r in rows)


def test_scann_without_soar_is_registered_and_wired():
    from methods.scann_baseline import Scann, ScannNoSoar

    assert "ScaNN-NoSOAR" in METHODS
    assert runner.classical_sweep("ScaNN-NoSOAR") == runner.classical_sweep("ScaNN") == (3, 5, 7, 10, 14, 20, 30, 50)
    assert ScannNoSoar.name == "ScaNN-NoSOAR" and ScannNoSoar.use_soar is False and Scann.use_soar is True
    method = runner._make_method("ScaNN-NoSOAR", "glove10k", seed=0)
    assert isinstance(method, ScannNoSoar)


def test_scann_without_soar_builds_without_soar_arguments(tmp_path):
    sys.path.insert(0, str(REPO / "build" / "pydeps-scann"))
    try:
        import scann  # noqa: F401
    except Exception:
        pytest.skip("scann is not importable in this interpreter")
    import json
    from methods.scann_baseline import ScannNoSoar
    from methods.faiss_baselines import FaissConfig
    from tests.helpers import write_converted_queries

    rng = np.random.default_rng(0)
    train = rng.normal(size=(1500, 16)).astype(np.float32)
    queries = train[:40] + 0.01 * rng.normal(size=(40, 16)).astype(np.float32)
    neighbors = np.argsort(-(queries @ train.T), axis=1)[:, :100].astype(np.int32)
    write_converted_queries(tmp_path, "glove10k", queries, neighbors)
    method = ScannNoSoar(FaissConfig(dataset="glove10k", index_seed=0))
    rows = method.run_sweep(train, queries, neighbors, tmp_path / "x", data_root=tmp_path, operating_points=(5,))
    meta = json.loads((tmp_path / "x" / "staging" / "scann_meta.json").read_text())
    assert meta["soar"] is False and rows[0]["scann_soar"] is False and rows[0]["method"] == "ScaNN-NoSOAR"
