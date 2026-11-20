"""Run nothing heavy: check that a campaign plan can start."""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED = {
    "smoke": {"main": 10, "decomposition": 8, "variants": 3},
    "paper": {"main": 64, "decomposition": 96, "variants": 16},
    "qps": {"main": 64},
    "addon": {"main": 16, "decomposition": 96},
    "addon-smoke": {"main": 2, "decomposition": 8},
    "addon2": {"main": 26, "decomposition": 108},
    "addon2-smoke": {"main": 5, "decomposition": 14},
    # final: 96 main (L-IVF 12, six baselines 72, LIRA 10, Neural LSH 2) + 444 decomposition + 36 variants = 576
    "final": {"main": 96, "decomposition": 444, "variants": 36},
    "final-smoke": {"main": 18, "decomposition": 76, "variants": 8},
    "final-qps": {"main": 54},
}
fails = 0


def check(ok: bool, msg: str) -> None:
    global fails
    print(f"[dry-run] {'OK' if ok else 'FAIL'}: {msg}")
    if not ok:
        fails += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root", required=True)
    a = ap.parse_args()
    root, data = Path(a.campaign_root), Path(a.data_root)
    campaign = root.name
    tsv = root / "plan" / "cells.tsv"
    # 1
    rows = []
    if tsv.exists():
        rows = [l.split("\t") for l in tsv.read_text().splitlines()[1:]]
    got = dict(Counter(r[0] for r in rows))
    check(tsv.exists() and got == EXPECTED[campaign], f"plan counts {got} (expected {EXPECTED[campaign]})")
    datasets = sorted({r[1] for r in rows})
    # 2
    sums = {}
    for line in (REPO / "scripts" / "data.sha256").read_text().splitlines():
        h, f = line.split()
        sums[f] = line
    files = {"glove": "glove-100-angular.hdf5", "sift": "sift-128-euclidean.hdf5",
             "gist": "gist-960-euclidean.hdf5", "deep1m": "deep-image-96-angular.hdf5"}
    for ds in datasets:
        d = data / ds
        if ds in ("glove10k", "sift10k"):
            ok = (d / "train.npy").exists()
        else:
            src = d / "SOURCE.sha256"
            ok = src.exists() and src.read_text().strip() == sums[files[ds]]
        ok = ok and (d / "queries.npy").exists() and (d / "neighbors100.npy").exists()
        check(ok, f"data for {ds} under {d}")
    # 3
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "build" / "pydeps"))
    sys.path.insert(0, str(REPO / "build" / "pydeps-scann"))
    try:
        import livfpq_native  # noqa: F401
        check(bool(glob.glob(str(REPO / "src" / "livfpq_native*.so"))), "native module imports")
    except Exception as exc:  # noqa: BLE001
        check(False, f"native module: {exc}")
    for mod in ("mrpt", "faiss", "tensorflow", "kahip"):
        try:
            __import__(mod)
            check(True, f"import {mod}")
        except Exception as exc:  # noqa: BLE001
            check(False, f"import {mod}: {exc}")
    # 4
    try:
        import cli_run_competitiveness as r
        first = datasets[0] if datasets else "glove10k"
        for m in sorted({x[2] for x in rows}):
            try:
                r._make_method(m, first, seed=0)
                sweep = r._CLASSICAL_SWEEPS.get(m) or r._query_operating_points(m)
                check(bool(sweep), f"method {m} builds and has a sweep")
            except Exception as exc:  # noqa: BLE001
                check(False, f"method {m}: {exc}")
    except Exception as exc:  # noqa: BLE001
        check(False, f"cli_run_competitiveness import: {exc}")
    # 5
    stamps = {r[5] for r in rows}
    missing = [r[5] for r in rows
               for dep in r[6].split(",") if dep.endswith(".done") and "/prepare/" not in dep and dep not in stamps]
    check(not missing, "every cell's checkpoint cell is in the plan")
    # 6
    jobs = int(os.environ.get("JOBS", "8"))
    th = {k: int(os.environ.get(k, "0")) for k in
          ("THREADS_LIVF", "THREADS_LEARNED", "THREADS_CLASSICAL", "THREADS_PREPARE", "THREADS_QPS")}
    prof_threads = {"livf": "THREADS_LIVF", "learned": "THREADS_LEARNED", "classical": "THREADS_CLASSICAL",
                    "qps": "THREADS_QPS"}
    used = [th[prof_threads[p]] for p in {r[4] for r in rows} if p in prof_threads] or list(th.values())
    peak = jobs * max(used + [0])  # the thread budget of the profiles this campaign actually uses
    print(f"[dry-run] INFO: {th} JOBS={jobs} peak threads={peak} nproc={os.cpu_count()}")
    if peak > (os.cpu_count() or 0):
        print("[dry-run] WARN: peak threads exceed nproc")
    # 7
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    need = {"paper": 500, "smoke": 20, "qps": 20, "addon": 300, "addon-smoke": 20, "addon2": 400, "addon2-smoke": 20,
            "final": 600, "final-smoke": 20, "final-qps": 100}[campaign]
    print(f"[dry-run] {'OK' if free_gb >= need else 'WARN'}: free disk {free_gb:.0f} GB (want {need})")
    # 8
    done = sum(Path(r[5]).exists() for r in rows)
    failed = sum((not Path(r[5]).exists()) and Path(r[5] + ".failed").exists() for r in rows)
    print(f"[dry-run] INFO: {done} done, {failed} failed, {len(rows) - done - failed} pending")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
