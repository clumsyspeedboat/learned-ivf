from __future__ import annotations

import sys
from pathlib import Path

import pytest


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


_CAMPAIGN_FREEZE_ENV = (
    "LRIVF_RUNTIME_FINGERPRINT",
    "LRIVF_RUNTIME_ENVIRONMENT_FINGERPRINT",
)


@pytest.fixture(autouse=True)
def _isolate_campaign_freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite hermetic against an active campaign environment.

    `run_paper.sh` exports the frozen runtime fingerprints before running the
    pytest stage, so any test that builds a run request from a synthetic
    manifest would otherwise be compared against the real campaign fingerprint
    and fail inside the campaign while passing standalone. Tests own their
    fixtures; the freeze belongs to the campaign, not to them.
    """

    for name in _CAMPAIGN_FREEZE_ENV:
        monkeypatch.delenv(name, raising=False)
