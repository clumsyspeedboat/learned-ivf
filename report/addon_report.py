"""Add-on campaign report: hypotheses X1-X7, list statistics and checks A1-A9."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curves as cv  # noqa: E402
from collect import load_rows, num  # noqa: E402
from hypotheses import (DATASETS, LABEL, METRIC_COL, METRIC_LABEL, METRIC_SUFFIX, MISSING,  # noqa: E402
                        build_curves, fmt, fmtw, pairs)

PQ = "LRIVF+PQ"
FIXED, RANK, RANK1 = "LRIVF+PQ-FixedProbe", "LRIVF+PQ-RankProbe", "LRIVF+PQ-RankProbeA1"
CAPPED, NOCOPY, REPAIRED = "LRIVF+PQ-CappedLists", "LRIVF+PQ-NoCopiesSameLists", "LRIVF+PQ-Repaired"
HYBRID, RECIPE, IVFPQR = "LRIVF+PQ-GeoSpillReplicate", "GeoRecipe+PQ", "IVFPQ+R"
# (id, A, B, question)
HYPS = [
    ("X1", CAPPED, PQ, "Does capping the served lists help?"),
    ("X2", RANK, FIXED, "Does rank allocation beat a fixed count?"),
    ("X2b", RANK1, FIXED, "Same, alpha 1"),
    ("X3", PQ, NOCOPY, "Do copies help, with identical primaries?"),
    ("X4", REPAIRED, HYBRID, "Does repairing beat the hybrid?"),
    ("X5", REPAIRED, RECIPE, "Learned (repaired) vs fully geometric"),
    ("X6", RECIPE, IVFPQR, "Geometric recipe vs IVF-PQ+R"),
    ("X7", REPAIRED, IVFPQR, "Repaired vs IVF-PQ+R"),
]
LIST_COLS = ["dataset", "seed", "n", "nlists", "kmeans_sum_n2_over_n", "lrivf_sum_n2_over_n",
             "capped_sum_n2_over_n", "lrivf_over_kmeans", "capped_over_kmeans", "cap", "max_list",
             "overflow_points", "fallback_points", "top1_kept_fraction", "empty_lists"]


def _sum_n2_over_n(ids: np.ndarray, nlists: int) -> float:
    s = np.bincount(ids.astype(np.int64).ravel(), minlength=nlists).astype(np.float64)
    return float((s * s).sum() / s.sum()) if s.sum() else float("nan")


def _cell_dirs(rows):
    """(dataset, method, seed) -> experiment directory."""
    out = {}
    for r in rows:
        out[(r["dataset"], r["method_id"], int(r["seed"]))] = Path(r["experiment_dir"])
    return out


def list_rows(rows):
    dirs = _cell_dirs(rows)
    out = []
    for (ds, m, s), d in sorted(dirs.items()):
        if m != CAPPED:
            continue
        main = dirs.get((ds, PQ, s))
        try:
            capped = np.load(d / "staging" / "point_to_buckets.npy")[:, 0]
            lr = np.load(main / "staging" / "point_to_buckets.npy")[:, 0]
            km = np.load(main / "staging" / "ivf_list_ids_index.npy")
            cs = json.loads((d / "staging" / "capacity_stats.json").read_text())
            nlists = int(max(capped.max(), lr.max(), km.max())) + 1
        except Exception as exc:  # noqa: BLE001
            print(f"[addon_report] list statistics skipped for {ds}/seed{s}: {exc}")
            continue
        ek, el, ec = (_sum_n2_over_n(a, nlists) for a in (km, lr, capped))
        out.append({
            "dataset": ds, "seed": s, "n": int(capped.shape[0]), "nlists": nlists,
            "kmeans_sum_n2_over_n": ek, "lrivf_sum_n2_over_n": el, "capped_sum_n2_over_n": ec,
            "lrivf_over_kmeans": el / ek, "capped_over_kmeans": ec / ek, "cap": cs["cap"],
            "max_list": cs["max_list"], "overflow_points": cs["overflow_points"],
            "fallback_points": cs["fallback_points"], "top1_kept_fraction": cs["top1_kept_fraction"],
            "empty_lists": cs["empty_lists"],
        })
    return out


def _by_point(rows, col):
    out = {}
    for r in rows:
        out[(r["dataset"], r["method_id"], int(r["seed"]), r["operating_point_id"])] = num(r[col])
    return out


def checks(root: Path, rows, paper_root: Path):
    res = []
    plan = [l.split("\t") for l in (root / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    bad = [f"{st}/{ds}/{m}/seed{s}" for st, ds, m, s, _p, stamp, _d in plan if not Path(stamp).exists()]
    res.append(("A1 every planned cell has a .done stamp", not bad, ", ".join(bad[:10])))

    # A2 reproduction of the paper campaign's LR-IVF numbers
    bad, seen = [], 0
    paper_rows_path = paper_root / "exports" / "rows.csv"
    if not paper_rows_path.exists():
        res.append(("A2 LRIVF+PQ reproduces the paper campaign", False, f"missing {paper_rows_path}"))
    else:
        paper = {}
        for r in load_rows(paper_rows_path):
            if r["method_id"] == PQ and r["study"] == "main":
                paper[(r["dataset"], int(r["seed"]), r["operating_point_id"])] = r
        for r in rows:
            if r["method_id"] != PQ or r["study"] != "main":
                continue
            key = (r["dataset"], int(r["seed"]), r["operating_point_id"])
            ref = paper.get(key)
            seen += 1
            if ref is None:
                bad.append(f"{key}: no paper row")
                continue
            dr = abs(num(r["recall_at_10"]) - num(ref["recall_at_10"]))
            wa, wb = num(r["avg_computations"]), num(ref["avg_computations"])
            if dr > 0.01 or abs(wa - wb) > 0.10 * wb:
                bad.append(f"{key}: recall {num(r['recall_at_10']):.4f} vs {num(ref['recall_at_10']):.4f}, "
                           f"work {wa:.1f} vs {wb:.1f}")
        res.append(("A2 LRIVF+PQ reproduces the paper campaign (|dRecall@10| <= 0.01, work within 10%)",
                    not bad and seen > 0, "; ".join(bad[:5])))

    # A3 copy budget
    rep = {}
    p = root / "exports" / "replication.csv"
    if p.exists():
        for r in load_rows(p):
            rep[(r["dataset"], r["method_id"], int(r["seed"]))] = num(r["extra_copies"])
    bad, seen = [], 0
    for (ds, m, s), v in rep.items():
        if m in (REPAIRED, RECIPE):
            ref = rep.get((ds, PQ, s))
            seen += 1
            if ref is None or v is None or v != ref:
                bad.append(f"{ds}/{m}/seed{s}: {v} vs {ref}")
    res.append(("A3 copy budget of Repaired and GeoRecipe+PQ equals LRIVF+PQ's", not bad and seen > 0,
                "; ".join(bad[:5])))

    # A4 probe budget
    pr = _by_point(rows, "avg_probe_count")
    bad, seen = [], 0
    for (ds, m, s, op), v in pr.items():
        if m not in (RANK, RANK1) or not op.startswith("rank-"):
            continue
        ref = pr.get((ds, FIXED, s, "probe-" + op[len("rank-"):]))
        seen += 1
        if v is None or ref is None or abs(v - ref) > 0.10 * ref:
            bad.append(f"{ds}/{m}/seed{s}/{op}: {v} vs {ref}")
    res.append(("A4 mean probes of RankProbe and RankProbeA1 within 10% of FixedProbe", not bad and seen > 0,
                "; ".join(bad[:5])))

    # A5 same primary lists
    dirs = _cell_dirs(rows)
    bad, seen = [], 0
    for (ds, m, s), d in dirs.items():
        if m != NOCOPY:
            continue
        seen += 1
        try:
            a = np.load(d / "staging" / "point_to_buckets.npy")[:, 0]
            b = np.load(dirs[(ds, PQ, s)] / "staging" / "point_to_buckets.npy")[:, 0]
            if not np.array_equal(a, b):
                bad.append(f"{ds}/seed{s}: {int(np.count_nonzero(a != b))} primaries differ")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{ds}/seed{s}: {exc}")
    res.append(("A5 NoCopiesSameLists primaries equal LRIVF+PQ's exactly", not bad and seen > 0, "; ".join(bad[:5])))

    # A6 capping
    bad, seen = [], 0
    for (ds, m, s), d in dirs.items():
        if m != CAPPED:
            continue
        seen += 1
        try:
            cs = json.loads((d / "staging" / "capacity_stats.json").read_text())
            if cs["max_list"] > cs["cap"] or cs["overflow_points"] != 0:
                bad.append(f"{ds}/seed{s}: max_list {cs['max_list']} cap {cs['cap']} overflow "
                           f"{cs['overflow_points']} of {cs['points']}")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{ds}/seed{s}: {exc}")
    res.append(("A6 CappedLists max_list <= cap and overflow_points == 0", not bad and seen > 0, "; ".join(bad[:5])))

    # A7 work overlap
    work = defaultdict(list)
    for r in rows:
        w = num(r["avg_computations"])
        if w is not None:
            work[(r["dataset"], r["method_id"], int(r["seed"]))].append(w)
    bad, seen = [], 0
    for (ds, m, s), ws in work.items():
        if m != NOCOPY:
            continue
        ref = work.get((ds, PQ, s))
        seen += 1
        if not ref or max(ws) < 1.10 * min(ref):
            bad.append(f"{ds}/seed{s}: max NoCopiesSameLists work {max(ws):.1f} vs 1.10 x min LRIVF+PQ work "
                       f"{1.10 * min(ref) if ref else float('nan'):.1f}")
    res.append(("A7 NoCopiesSameLists max work >= 1.10 x LRIVF+PQ min work", not bad and seen > 0,
                "; ".join(bad[:5])))

    # A8 lineage
    bad, seen = [], 0
    done = set()
    for r in rows:
        if r["study"] != "decomposition" or r["experiment_dir"] in done:
            continue
        done.add(r["experiment_dir"])
        seen += 1
        main = dirs.get((r["dataset"], PQ, int(r["seed"])))
        try:
            src = Path(json.loads((Path(r["experiment_dir"]) / "router_checkpoint_lineage.json").read_text())["source"])
            if main is None or src.resolve() != main.resolve():
                bad.append(f"{r['dataset']}/{r['method_id']}/seed{r['seed']}: {src}")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{r['dataset']}/{r['method_id']}: {exc}")
    res.append(("A8 lineage names the main LRIVF+PQ cell of this campaign, dataset and seed", not bad and seen > 0,
                "; ".join(bad[:5])))

    # A9 sanity
    bad = []
    for r in rows:
        for c in ("recall_at_1", "recall_at_10", "recall_at_100", "avg_computations", "qps_batch_1", "qps_batch_256"):
            if r[c] == "":
                continue
            v = num(r[c])
            if v is None or math.isnan(v) or v < 0:
                bad.append(f"{r['dataset']}/{r['method_id']}/{r['operating_point_id']}/{c}={r[c]}")
    res.append(("A9 no NaN or negative recall, work or QPS", not bad and bool(rows), "; ".join(bad[:5])))
    return res


def hypothesis_pass(out: Path, rows, metric: str, hyps=None, prefix: str = "addon_hypotheses") -> None:
    hyps = HYPS if hyps is None else hyps
    sfx = METRIC_SUFFIX[metric]
    curves = build_curves(rows, METRIC_COL[metric])
    present = {(r["dataset"], r["method_id"]) for r in rows}
    md, csv_rows = [f"# Add-on hypotheses (work = {METRIC_LABEL[metric]})\n"], []
    for hid, A, B, question in hyps:
        md.append(f"\n## {hid}: {question}\n\nA = {A}, B = {B}\n")
        md.append("| dataset | seeds | dR mean [min, max] | WR@0.90 | WR@0.95 | verdict |\n|---|---|---|---|---|---|")
        for ds in DATASETS:
            pr = pairs(curves, ds, A, B)
            if not pr:
                if (ds, A) in present and (ds, B) in present:
                    md.append(f"| {LABEL[ds]} | - | {MISSING} | {MISSING} | {MISSING} | {MISSING} |")
                    csv_rows.append({"hypothesis": hid, "A": A, "B": B, "dataset": ds, "seeds": "", "dR": MISSING,
                                     "WR_0.90": MISSING, "WR_0.95": MISSING, "verdict": MISSING})
                continue
            d = [cv.matched_work_delta(ca, cb) for _, ca, cb in pr]
            w90 = [cv.work_ratio_at_recall(ca, cb, 0.90) for _, ca, cb in pr]
            w95 = [cv.work_ratio_at_recall(ca, cb, 0.95) for _, ca, cb in pr]
            v = cv.verdict(d)
            seeds = ",".join(str(s) for s, _, _ in pr)
            md.append(f"| {LABEL[ds]} | {seeds} | {fmt(d)} | {fmtw(w90)} | {fmtw(w95)} | {v} |")
            csv_rows.append({"hypothesis": hid, "A": A, "B": B, "dataset": ds, "seeds": seeds, "dR": fmt(d),
                             "WR_0.90": fmtw(w90), "WR_0.95": fmtw(w95), "verdict": v})
    (out / f"{prefix}{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cols = ["hypothesis", "A", "B", "dataset", "seeds", "dR", "WR_0.90", "WR_0.95", "verdict"]
    with open(out / f"{prefix}{sfx}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[addon_report] wrote {out / f'{prefix}{sfx}.md'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--paper-root", required=True)
    ap.add_argument("--work-metric", choices=sorted(METRIC_COL), default=None,
                    help="write only this metric's hypotheses (default: all three, scoring_equivalent is primary)")
    a = ap.parse_args()
    root, paper_root = Path(a.campaign_root), Path(a.paper_root)
    out = root / "exports"
    rows = load_rows(out / "rows.csv")
    for metric in ([a.work_metric] if a.work_metric else ["scoring_equivalent", "postings", "reported"]):
        hypothesis_pass(out, rows, metric)
    with open(out / "addon_lists.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LIST_COLS)
        w.writeheader()
        w.writerows(list_rows(rows))
    res = checks(root, rows, paper_root)
    lines = ["# Add-on checks\n"]
    for name, ok, detail in res:
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    (out / "addon_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for n in ("addon_checks.md", "addon_lists.csv"):
        print(f"[addon_report] wrote {out / n}")
    failed = [n for n, ok, _ in res if not ok]
    if failed:
        print(f"[addon_report] {len(failed)} check(s) FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
