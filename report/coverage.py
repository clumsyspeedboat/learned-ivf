"""Coverage pre-flight on the validation split (PLAN section 6). The only reader of val_results.json.

For each pre-registered contrast (A vs B on one corpus and seed), using validation recall only: the work band
shared by both curves must span at least 1.5x and both curves must reach recall 0.90; otherwise the contrast
is NO_OVERLAP and no test verdict is computed for it. No test number is read here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from report.collect import stamps  # noqa: E402
from report.curves import NO_OVERLAP, make_curve  # noqa: E402

VALIDATION_FILE = "val_results.json"
MIN_BAND_RATIO = 1.5
TARGET_RECALL = 0.90
COVERED = "COVERED"
WORK_COLUMN = "work_total"  # the verdict axis (report/final_report.py uses the same column)


def load_validation_rows(root: Path) -> list[dict]:
    """Validation rows of every finished cell of a campaign, tagged with method_id, dataset and seed."""
    out: list[dict] = []
    for _, st in stamps(Path(root)):
        path = Path(st["experiment_dir"]) / VALIDATION_FILE
        if not path.exists():
            continue
        for r in json.loads(path.read_text(encoding="utf-8")):
            row = dict(r)
            row.update(method_id=st["method_id"], dataset=st["dataset"], seed=int(st["seed"]), study=st["study"])
            # rows of methods whose scoring the model cannot express (FastScan, ScaNN) get no coverage axis (K18)
            comparable = r.get("work_comparable", True) is not False
            w = r.get(WORK_COLUMN)
            row["work"] = w if comparable and w is not None else ""
            out.append(row)
    return out


def validation_curve(rows: list[dict], method_id: str, dataset: str, seed: int, work_key: str = "work"):
    pts = []
    for r in rows:
        if r["method_id"] == method_id and r["dataset"] == dataset and int(r["seed"]) == int(seed):
            w, rc = r.get(work_key), r.get("recall_at_10")
            if w in ("", None) or rc in ("", None):
                continue
            pts.append((float(w), float(rc)))
    return make_curve(pts)


def coverage_decision(curve_a, curve_b, *, target: float = TARGET_RECALL, min_ratio: float = MIN_BAND_RATIO) -> tuple[str, str]:
    """(COVERED | NO_OVERLAP, reason) from validation curves (work, recall)."""
    for name, (ws, rs) in (("A", curve_a), ("B", curve_b)):
        if len(ws) == 0:
            return NO_OVERLAP, f"curve {name} has no validation points"
    lo = max(curve_a[0][0], curve_b[0][0])
    hi = min(curve_a[0][-1], curve_b[0][-1])
    if hi < min_ratio * lo:
        return NO_OVERLAP, f"shared work band {hi / lo:.2f}x < {min_ratio}x"
    for name, (ws, rs) in (("A", curve_a), ("B", curve_b)):
        if float(rs.max()) < target:
            return NO_OVERLAP, f"curve {name} reaches only recall {float(rs.max()):.3f} < {target}"
    return COVERED, f"shared work band {hi / lo:.2f}x, both curves reach {target}"
