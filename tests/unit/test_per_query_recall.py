"""Every operating point stores per-query recall@10 (operating_points/<id>/per_query_recall.npy)."""
from __future__ import annotations

import numpy as np

from artifacts import write_per_query_recall


def test_write_per_query_recall(tmp_path):
    path = write_per_query_recall(tmp_path, "nprobe-10", [1.0, 0.5, 0.0])
    assert path == tmp_path / "operating_points" / "nprobe-10" / "per_query_recall.npy"
    arr = np.load(path)
    assert arr.dtype == np.float32 and arr.tolist() == [1.0, 0.5, 0.0]
