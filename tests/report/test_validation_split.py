"""Query split, validation-only files and the coverage rule."""
from __future__ import annotations

import json

import numpy as np
import pytest

import datasets as ds
from report import collect, coverage
from report.curves import NO_OVERLAP, make_curve


def test_split_is_deterministic_20_percent_and_disjoint():
    v1, t1 = ds.make_query_split(10_000)
    v2, t2 = ds.make_query_split(10_000)
    assert (v1 == v2).all() and (t1 == t2).all()
    assert len(v1) == 2000 and len(t1) == 8000
    assert not set(v1.tolist()) & set(t1.tolist())
    assert sorted(set(v1.tolist()) | set(t1.tolist())) == list(range(10_000))
    expected = np.sort(np.random.default_rng(20261120).permutation(10_000)[:2000])
    assert (v1 == expected).all()


def test_split_file_written_once_and_loaders_use_it(tmp_path):
    root = tmp_path
    (root / "glove10k").mkdir()
    q = np.random.default_rng(0).normal(size=(500, 8)).astype(np.float32)
    nb = np.tile(np.arange(100, dtype=np.int32), (500, 1))
    np.save(root / "glove10k" / "queries.npy", q)
    np.save(root / "glove10k" / "neighbors100.npy", nb)
    path = ds.ensure_query_split("glove10k", root, 500)
    before = path.read_bytes()
    assert ds.ensure_query_split("glove10k", root, 500) == path and path.read_bytes() == before
    with pytest.raises(RuntimeError):
        ds.ensure_query_split("glove10k", root, 400)
    vq, vn = ds.load_validation_queries("glove10k", root)
    val_idx, test_idx = ds.load_query_split("glove10k", root, 500)
    assert vq.shape == (100, 8) and (vq == q[val_idx]).all() and vn.shape == (100, 100)
    assert len(test_idx) == 400


def test_collect_refuses_validation_files(tmp_path):
    good = tmp_path / "competitiveness_summary.json"
    good.write_text("[]")
    assert collect.read_result_json(good) == []
    bad = tmp_path / "val_results.json"
    bad.write_text("[]")
    with pytest.raises(ValueError):
        collect.read_result_json(bad)


def test_coverage_rule():
    wide = make_curve([(10, 0.5), (20, 0.8), (40, 0.92), (80, 0.97)])
    other = make_curve([(12, 0.5), (25, 0.85), (50, 0.93), (100, 0.98)])
    assert coverage.coverage_decision(wide, other)[0] == coverage.COVERED
    narrow = make_curve([(10, 0.5), (12, 0.95)])
    assert coverage.coverage_decision(wide, narrow)[0] == NO_OVERLAP  # band under 1.5x
    low = make_curve([(10, 0.5), (40, 0.85), (80, 0.88)])
    d, why = coverage.coverage_decision(wide, low)
    assert d == NO_OVERLAP and "reaches only" in why
    assert coverage.coverage_decision(wide, make_curve([]))[0] == NO_OVERLAP


def test_coverage_and_verdicts_use_the_same_work_column(tmp_path):
    from report import final_report

    assert coverage.WORK_COLUMN == final_report.WORK == "work_total"
    # validation rows are put on that axis; incomparable methods get none
    exp = tmp_path / "exp"
    exp.mkdir()
    rows = [{"operating_point_id": "a", "recall_at_10": 0.9, "work_total": 120.0, "work_scan": 100.0,
             "distance_scoring_equivalent_work": 100.0, "work_comparable": True},
            {"operating_point_id": "b", "recall_at_10": 0.9, "work_total": 50.0, "work_comparable": False}]
    (exp / "val_results.json").write_text(json.dumps(rows))
    stamp = tmp_path / "stamps" / "main" / "glove" / "m" / "seed0.done"
    stamp.parent.mkdir(parents=True)
    stamp.write_text(json.dumps({"experiment_dir": str(exp), "method_id": "LIVF+PQ", "dataset": "glove", "seed": 0,
                                 "study": "main"}))
    got = coverage.load_validation_rows(tmp_path)
    assert [r["work"] for r in got] == [120.0, ""]


def test_validation_rows_use_the_diagnostic_counters_of_test_rows():
    """Validation work is measured like test work: diagnostic evaluation, no fallback to nominal counters."""
    import types

    import pytest

    from methods import router_family as rf

    calls = []
    fake = types.SimpleNamespace(
        cfg=types.SimpleNamespace(dataset="glove10k", method="LIVF+PQ", seed=0, probe_depth=5),
        evaluate=lambda bundle, state, probe_depth, diagnostic=False: calls.append(diagnostic) or "result",
        _scoring_work=lambda result, bundle: 1.0,
        _total_work=lambda result, bundle: types.SimpleNamespace(as_row=lambda: {}),
    )
    bundle = types.SimpleNamespace(queries=__import__("numpy").zeros((3, 2)))
    with pytest.raises(AttributeError):  # the fake result has no fields; only the call matters
        rf.RouterFamily._validation_row(fake, bundle, None, "adapt-5")
    assert calls == [True]

    # without diagnostic counters the total work refuses to fall back to probe_depth or to zero re-ranks
    cfg = types.SimpleNamespace(query_routing="router", hidden=512, repetitions=1, probing_signal="router",
                                index_partitions=128, pq_enabled=True, pq_m=25, pq_prefilter_enabled=True,
                                pq_prefilter_subquantizers=8, probe_depth=5,
                                probing_strategy="entropy_adaptive", probe_allocation="formula")
    qr = rf.QueryResult(probe_depth=5, recall_at_10=0.9, avg_computations=100.0, computation_min=0.0,
                        computation_max=0.0, qps=None, query_mem_delta_mb=0.0)
    b = types.SimpleNamespace(index_train=__import__("numpy").zeros((4, 100)))
    with pytest.raises(ValueError, match="diagnostic"):
        rf.RouterFamily._total_work(types.SimpleNamespace(cfg=cfg), qr, b)
