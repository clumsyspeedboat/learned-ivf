"""Collect the finished cells of `final` (and the exploratory Neural LSH cells) into <results>/data/.

Read-only on the campaign: only cells with a `.done` stamp are read, nothing is written under runs/. The row logic
is the repository's own (`report/collect.py`), so every number equals what `make final-report` computes from the
same cells. Output: data/final/exports/rows.csv (a campaign root that `final_report.Campaign` can open),
data/train_traces.json, data/replication.csv, data/snapshot.json (cell counts, time, campaign commit).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from paths import BASE, CODE, DATA, RES, RUNS  # noqa: E402,F401

import collect  # noqa: E402  (repository code, imported read-only)
from method_registry import METHODS  # noqa: E402

ROOTS = {"final": RUNS / "final", "neurallsh-extra": RUNS / "neurallsh-extra"}


def rows_of(root: Path, tag: str):
    rows, traces, reps = [], {}, []
    for _, st in collect.stamps(root):
        exp = Path(st["experiment_dir"])
        exp = exp if exp.is_absolute() else BASE / exp
        summary = exp / "competitiveness_summary.json"
        if not summary.exists():
            continue
        data = collect.read_result_json(summary)
        mid = st["method_id"]
        for r in data if isinstance(data, list) else [data]:
            row = {c: r.get(c, "") for c in collect.ROW_COLS}
            row.update(collect.work_columns(mid, r))
            row.update(study=st["study"], dataset=st["dataset"], method_id=mid,
                       display_name=METHODS[mid].display_name, seed=st["seed"], experiment_dir=str(exp), source=tag)
            if row["operating_point_id"] == "":
                row["operating_point_id"] = "default"
            rows.append(row)
        tr = exp / "train_trace.json"
        if tr.exists():
            traces[f"{st['dataset']}|{mid}|{st['seed']}"] = json.loads(tr.read_text(encoding="utf-8"))
        rs = exp / "staging" / "replication_stats.json"
        if rs.exists():
            s = json.loads(rs.read_text(encoding="utf-8"))
            s = s if isinstance(s, list) else [s]
            reps.append({"dataset": st["dataset"], "method_id": mid, "seed": st["seed"],
                         "extra_copies": sum(x.get("extra_copies", 0) or 0 for x in s),
                         "budget_points": sum(x.get("budget_points", 0) or 0 for x in s)})
    return rows, traces, reps


def main():
    all_rows, all_traces, all_reps = [], {}, []
    for tag, root in ROOTS.items():
        r, t, p = rows_of(root, tag)
        all_rows += r
        all_traces.update(t)
        all_reps += p
    out = RES / "data" / "final" / "exports"
    out.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    (RES / "data" / "train_traces.json").write_text(json.dumps(all_traces), encoding="utf-8")
    with open(RES / "data" / "replication.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "method_id", "seed", "extra_copies", "budget_points"])
        w.writeheader()
        w.writerows(all_reps)
    cells = {(r["dataset"], r["method_id"], r["seed"]) for r in all_rows}
    head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"time_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "cells": len(cells), "rows": len(all_rows),
            "campaign_commit": head, "planned_cells_final": 576}
    (RES / "data" / "snapshot.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
