import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "report"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import addon2_report as r  # noqa: E402
import curves as cv  # noqa: E402
import hypotheses as hy  # noqa: E402


def _row(method, op, depth, work, recall):
    return {"dataset": "d", "method_id": method, "seed": "0", "operating_point_id": op, "rerank_depth": depth,
            "work_scoring_equivalent": str(work), "recall_at_10": str(recall)}


def test_all_depths_build_the_lower_work_envelope_and_rr256_keeps_depth_256():
    # Two depths at each of two nprobe values: depth 64 is cheaper at equal recall.
    rows = [
        _row("IVFPQ+R", "nprobe-10", 256, 100.0, 0.80),
        _row("IVFPQ+R", "nprobe-10-rr64", 64, 60.0, 0.80),
        _row("IVFPQ+R", "nprobe-20", 256, 200.0, 0.90),
        _row("IVFPQ+R", "nprobe-20-rr64", 64, 120.0, 0.88),
    ]
    env = hy.build_curves(rows, "work_scoring_equivalent")[("d", "IVFPQ+R", 0)]
    only256 = hy.build_curves(r.drop_non_default_depths(rows), "work_scoring_equivalent")[("d", "IVFPQ+R", 0)]
    assert cv.work_at_recall(env, 0.80) == 60.0 and cv.work_at_recall(only256, 0.80) == 100.0
    # recall is made monotone by the running maximum, so the envelope never reports more work than any single depth
    assert cv.work_at_recall(env, 0.88) <= cv.work_at_recall(only256, 0.88)
    assert len(r.drop_non_default_depths(rows)) == 2
