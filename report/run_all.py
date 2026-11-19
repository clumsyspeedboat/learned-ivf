"""collect -> list_balance -> inverse_ratio -> hypotheses -> figures; exit 1 if checks.md has FAIL."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root", required=True)
    a = ap.parse_args()
    runs = [("collect", []), ("list_balance", []), ("inverse_ratio", []),
            ("hypotheses", ["--work-metric", "scoring_equivalent"]),
            ("hypotheses", ["--work-metric", "postings"]), ("hypotheses", ["--work-metric", "reported"]),
            ("figures", [])]
    for script, extra in runs:
        rc = subprocess.call([sys.executable, str(HERE / f"{script}.py"), "--campaign-root", a.campaign_root,
                              "--data-root", a.data_root, *extra])
        if rc != 0:
            print(f"[run_all] {script} {' '.join(extra)} exited {rc}")
    checks = Path(a.campaign_root) / "exports" / "checks.md"
    if not checks.exists() or "FAIL" in checks.read_text():
        print("[run_all] checks FAILED")
        sys.exit(1)
    print("[run_all] all checks PASS")


if __name__ == "__main__":
    main()
