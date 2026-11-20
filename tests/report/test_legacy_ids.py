"""Old method ids (pre-rename) are mapped explicitly so the development campaigns still report."""
from __future__ import annotations

from pathlib import Path

import pytest

from method_registry import METHODS
from report.collect import LEGACY_METHOD_IDS, stamps

REPO = Path(__file__).resolve().parents[2]


def test_every_legacy_id_maps_to_a_registered_id():
    assert LEGACY_METHOD_IDS
    for old, new in LEGACY_METHOD_IDS.items():
        assert old != new
        assert "LRIVF" in old and "LRIVF" not in new
    registered = {v for v in LEGACY_METHOD_IDS.values() if v in METHODS}
    assert "LIVF+PQ" in registered and "LIVF" in registered


def test_smoke_campaign_stamps_resolve_to_current_ids():
    root = REPO / "runs" / "smoke"
    if not (root / "stamps").exists():
        pytest.skip("runs/smoke is not present")
    seen = [st["method_id"] for _, st in stamps(root)]
    assert seen and all(m in METHODS for m in seen)
