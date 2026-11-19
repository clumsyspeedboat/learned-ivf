import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "report"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import collect  # noqa: E402
import hypotheses as hy  # noqa: E402


def test_cascade_row_has_three_distinct_work_columns():
    row = {"avg_computations": 100.0, "distance_scoring_equivalent_work": 40.0, "candidates_before_prefilter": 250.0}
    assert collect.work_columns("LRIVF+PQ", row) == {
        "work_scoring_equivalent": 40.0, "work_postings": 250.0, "work_reported": 100.0}


def test_exact_row_uses_avg_computations_for_all_three():
    row = {"avg_computations": 500.0}
    assert collect.work_columns("IVF", row) == {
        "work_scoring_equivalent": 500.0, "work_postings": 500.0, "work_reported": 500.0}


def test_pq_row_without_equivalent_work_is_left_empty_not_filled():
    row = {"avg_computations": 500.0, "candidates_before_prefilter": 900.0}
    cols = collect.work_columns("IVFPQ+R", row)
    assert cols["work_scoring_equivalent"] == "" and cols["work_postings"] == 900.0


def test_missing_metric_curve_is_absent_not_substituted():
    rows = [{"dataset": "d", "method_id": "A", "seed": "0", "recall_at_10": "0.9", "work_scoring_equivalent": "",
             "work_reported": "10"}]
    assert not hy.build_curves(rows, "work_scoring_equivalent")
    assert hy.build_curves(rows, "work_reported")
