"""Measured throughput from the `final-qps` campaign (seed 0, one cell at a time, machine to itself).

Writes <results>/data/qps.json: {corpus: {method_id: [[recall@10, queries per second at batch 256], ...]}}.
Finished cells only; read-only on the campaign. Nothing is written when no cell has finished.
"""
from __future__ import annotations

import json

from paths import RES, RUNS  # noqa: F401
import snapshot  # noqa: E402

rows, _, _ = snapshot.rows_of(RUNS / "final-qps", "final-qps")
out: dict = {}
for r in rows:
    try:
        rec, q = float(r["recall_at_10"]), float(r["qps_batch_256"])
    except (KeyError, TypeError, ValueError):
        continue
    out.setdefault(r["dataset"], {}).setdefault(r["method_id"], []).append([rec, q])
for ds in out.values():
    for mid in ds:
        ds[mid].sort()
if out:
    (RES / "data").mkdir(parents=True, exist_ok=True)
    (RES / "data" / "qps.json").write_text(json.dumps(out), encoding="utf-8")
print({ds: sorted(m) for ds, m in out.items()})
