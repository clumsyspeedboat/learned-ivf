import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "report"))
import curves as c  # noqa: E402


def mk(pts):
    return c.make_curve(pts)


def test_interpolation_inside_range_and_outside_is_none():
    cur = mk([(10, 0.5), (1000, 0.9)])
    assert abs(c.interp_recall(cur, 100) - 0.7) < 1e-9  # log-midpoint
    assert c.interp_recall(cur, 5) is None
    assert c.interp_recall(cur, 2000) is None


def test_running_max_makes_recall_monotone():
    cur = mk([(10, 0.8), (100, 0.7), (1000, 0.9)])
    assert list(cur[1]) == [0.8, 0.8, 0.9]


def test_matched_work_delta_value_and_no_overlap():
    a = mk([(10, 0.6), (1000, 0.9)])
    b = mk([(10, 0.5), (1000, 0.8)])
    assert abs(c.matched_work_delta(a, b) - 0.1) < 1e-9
    far = mk([(5000, 0.9), (9000, 0.95)])
    assert c.matched_work_delta(a, far) == c.NO_OVERLAP
    narrow = mk([(1000, 0.9), (1050, 0.91)])
    assert c.matched_work_delta(a, narrow) == c.NO_OVERLAP  # overlap < 1.10x


def test_work_ratio_and_unreached():
    a = mk([(10, 0.5), (100, 0.9), (1000, 0.99)])
    b = mk([(20, 0.5), (200, 0.9), (2000, 0.99)])
    assert abs(c.work_ratio_at_recall(a, b, 0.9) - 0.5) < 1e-9
    low = mk([(10, 0.5), (100, 0.6)])
    assert c.work_ratio_at_recall(a, low, 0.9) == c.UNREACHED


def test_all_four_verdicts():
    assert c.verdict([0.02, 0.03, 0.01]) == c.SUPPORTED
    assert c.verdict([-0.02, -0.03, -0.01]) == c.CONTRADICTED
    assert c.verdict([0.004, -0.003, 0.002]) == c.TIE
    assert c.verdict([0.03, -0.02, 0.0]) == c.INCONCLUSIVE
