"""K11: serve the recipe cell of SIFT (seed 0) a second time over the same router checkpoint and compare.

The repeat runs in ``<campaign>-repeat`` with the main L-IVF cell linked in (the checkpoint), so it is a serving cell over
the same checkpoint. Router training is multithreaded and not bit-reproducible (the paper says so); a serving cell is.
Every column that is not a timing, memory or path column must be identical. Writes ``repeat_result.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
from report.collect import stamps  # noqa: E402

RECIPE = "Grid-K-near-cent-fix"
TIMING_MARKERS = ("qps", "latency", "time", "_s", "batch1_", "batch256_", "mem", "rss", "wall", "cpu", "experiment_dir",
                  "request_hash", "native_backend", "threads")


def is_timing(key: str) -> bool:
    k = key.lower()
    return any(m in k for m in TIMING_MARKERS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root", default="data")
    a = ap.parse_args()
    root = Path(a.campaign_root).resolve()
    cells = {}
    for _, st in stamps(root):
        cells[(st["dataset"], st["method_id"], int(st["seed"]))] = Path(st["experiment_dir"])
    ds = "sift" if ("sift", RECIPE, 0) in cells else "sift10k"
    def absolute(p: Path) -> Path:
        return p if p.is_absolute() else (REPO / p).resolve()

    main_dir, orig_dir = absolute(cells[(ds, "LIVF+PQ", 0)]), absolute(cells[(ds, RECIPE, 0)])
    rep_root = root.parent / f"{root.name}-repeat"
    link = rep_root / "experiments" / ds / main_dir.parent.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(main_dir.parent, target_is_directory=True)
    stamp = rep_root / "stamps" / "decomposition" / ds / "grid-k-near-cent-fix" / "seed0.done"
    if stamp.exists():
        stamp.unlink()
    r = subprocess.run(["bash", str(REPO / "scripts" / "cell.sh"), str(rep_root), "decomposition", ds, RECIPE, "0",
                        "livf", str(stamp), "final"], cwd=REPO, env={**os.environ, "DATA_ROOT": a.data_root})
    if r.returncode != 0:
        print("repeat cell failed", file=sys.stderr)
        return 1
    new_dir = next(absolute(Path(st["experiment_dir"])) for _, st in stamps(rep_root)
                   if st["method_id"] == RECIPE and st["dataset"] == ds)
    old = json.loads((orig_dir / "competitiveness_summary.json").read_text())
    new = json.loads((new_dir / "competitiveness_summary.json").read_text())
    diffs, compared = [], 0
    if len(old) != len(new):
        diffs.append(f"row count {len(old)} vs {len(new)}")
    for ro, rn in zip(old, new):
        for k in sorted(set(ro) | set(rn)):
            if is_timing(k):
                continue
            compared += 1
            if ro.get(k) != rn.get(k):
                diffs.append(f"{ro.get('operating_point_id')}/{k}: {ro.get(k)!r} vs {rn.get(k)!r}")
    out = {"identical": not diffs and compared > 0, "dataset": ds, "method": RECIPE, "compared": compared,
           "differences": diffs[:50], "original": str(orig_dir), "repeat": str(new_dir)}
    (rep_root / "repeat_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[final_repeat] {ds}/{RECIPE}: {compared} columns compared, {len(diffs)} differences")
    return 0 if out["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
