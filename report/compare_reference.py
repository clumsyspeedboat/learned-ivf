"""Compare this campaign with an earlier one (docs/EXPERIMENTS.md section 8)."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import load_rows, num  # noqa: E402

TOL = {"IVF": (0.002, 0.01), "IVFPQ": (0.002, 0.01), "IVFPQ+R": (0.002, 0.01), "HNSW": (0.01, 0.05),
       "MRPT": (0.02, 0.15)}
DEFAULT_TOL = (0.01, 0.10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--data-root")
    a = ap.parse_args()
    root = Path(a.campaign_root)
    ref = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    token = re.compile(re.escape(ref["old_token"]), re.IGNORECASE)
    refrows = {}
    for s in ref["summaries"]:
        p = Path(s["path"])
        if not p.exists():
            print(f"[compare] WARNING: missing {p}; skipped")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data if isinstance(data, list) else [data]:
            mid = token.sub("LRIVF", str(r.get("method_id") or r.get("method") or ""))
            key = (r.get("dataset"), mid, str(r.get("seed")), str(r.get("operating_point_id") or "default"))
            refrows.setdefault(key, r)
    out_rows, stats = [], defaultdict(lambda: [0, 0])
    for r in load_rows(root / "exports" / "rows.csv"):
        key = (r["dataset"], r["method_id"], r["seed"], r["operating_point_id"])
        ro = refrows.get(key)
        if ro is None:
            continue
        rt, wt = TOL.get(r["method_id"], DEFAULT_TOL)
        dr = (num(r["recall_at_10"]) or 0) - (num(ro.get("recall_at_10")) or 0)
        wn, wo = num(r["avg_computations"]), num(ro.get("avg_computations"))
        wr = (wn / wo) if wn and wo else None
        qn, qo = num(r["qps_batch_256"]), num(ro.get("qps_batch_256"))
        ok = abs(dr) <= rt and wr is not None and abs(wr - 1) <= wt
        stats[r["method_id"]][0 if ok else 1] += 1
        out_rows.append({"dataset": key[0], "method_id": key[1], "seed": key[2], "operating_point_id": key[3],
                         "recall10_new": r["recall_at_10"], "recall10_ref": ro.get("recall_at_10"),
                         "dR": f"{dr:+.4f}", "work_ratio": "" if wr is None else f"{wr:.3f}",
                         "qps_ratio": "" if not (qn and qo) else f"{qn / qo:.2f}", "result": "PASS" if ok else "FAIL"})
    exp = root / "exports"
    cols = ["dataset", "method_id", "seed", "operating_point_id", "recall10_new", "recall10_ref", "dR",
            "work_ratio", "qps_ratio", "result"]
    with open(exp / "compare_reference.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    md = ["# Reference comparison\n", "| method | PASS | FAIL |", "|---|---|---|"]
    md += [f"| {m} | {p} | {f} |" for m, (p, f) in sorted(stats.items())]
    md.append(f"\n{len(out_rows)} matched rows. QPS is reported as a ratio only.")
    (exp / "compare_reference.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[compare] wrote {exp / 'compare_reference.md'} and .csv ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
