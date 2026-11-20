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
