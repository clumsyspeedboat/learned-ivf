"""Dense classical sweeps, FastScan sizing and re-rank depth."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import cli_run_competitiveness as runner
from methods.faiss_baselines import (
    RERANK_DEPTHS,
    fastscan_m,
    make_method,
    rerank_operating_point_id,
)


def test_dense_sweeps_are_supersets_of_default():
    for method_id, dense in runner._DENSE_CLASSICAL_SWEEPS.items():
        assert set(runner._CLASSICAL_SWEEPS[method_id]) <= set(dense), method_id
        assert runner.classical_sweep(method_id, "dense") == dense
        assert runner.classical_sweep(method_id, "default") == runner._CLASSICAL_SWEEPS[method_id]
    assert runner.classical_sweep("MRPT", "dense") == runner._CLASSICAL_SWEEPS["MRPT"]
    assert runner.rerank_depths("IVFPQ+R", "default") is None
    assert runner.rerank_depths("IVFPQ+R", "dense") == RERANK_DEPTHS == (64, 128, 256, 512)
    assert runner.rerank_depths("IVF", "dense") is None


@pytest.mark.parametrize("dim,m,expected", [(100, 25, 50), (128, 32, 64), (960, 240, 480), (96, 24, 48)])
def test_fastscan_uses_twice_the_subquantizers_when_the_dimension_allows(dim, m, expected):
    assert fastscan_m(dim, m) == expected
    assert fastscan_m(dim, m) // 2 <= m  # code bytes never exceed IVF-PQ+R's


def test_fastscan_falls_back_to_a_valid_divisor():
    m = fastscan_m(100, 7)  # 14 does not divide 100
    assert 100 % m == 0 and m % 2 == 0 and m // 2 <= 7


def test_rerank_operating_point_names():
    assert rerank_operating_point_id("nprobe", 20, 256) == "nprobe-20"
    assert rerank_operating_point_id("nprobe", 20, None) == "nprobe-20"
    assert rerank_operating_point_id("nprobe", 20, 64) == "nprobe-20-rr64"
    assert rerank_operating_point_id("nprobe", 7, 512) == "nprobe-7-rr512"


def test_work_grows_with_rerank_depth_and_names_follow(tmp_path):
    from datasets import load_search_dataset

    data_root = Path(__file__).resolve().parents[2] / "data"
    if not (data_root / "glove10k" / "train.npy").exists():
        pytest.skip("needs data/glove10k (make data)")
    train, queries, neighbors = load_search_dataset("glove10k", data_root)
    for name in ("IVFPQ+R", "IVFPQFS+R"):
        method = make_method(name, "glove10k")
        rows = method.run_sweep(train, queries, neighbors, tmp_path / name, data_root=data_root,
                                operating_points=(10,), rerank_depths=RERANK_DEPTHS)
        by_depth = {r["rerank_depth"]: r for r in rows}
        assert sorted(by_depth) == [64, 128, 256, 512]
        work = [by_depth[d]["distance_scoring_equivalent_work"] for d in (64, 128, 256, 512)]
        assert all(b > a for a, b in zip(work, work[1:]))
        assert [by_depth[d]["operating_point_id"] for d in (64, 128, 256, 512)] == [
            "nprobe-10-rr64", "nprobe-10-rr128", "nprobe-10", "nprobe-10-rr512"]
        assert method.rerank_depth is None
        if name == "IVFPQFS+R":
            assert by_depth[256]["pq_bits"] == 4 and by_depth[256]["pq_m"] == 50
