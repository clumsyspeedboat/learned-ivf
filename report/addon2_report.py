"""Add-on 2 report: partition x routing factorial (Z1-Z4), recipe decomposition (Y1-Y6), budgets, sensitivity, checks."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curves as cv  # noqa: E402
from addon_report import hypothesis_pass  # noqa: E402
from collect import load_rows, num  # noqa: E402
from hypotheses import DATASETS, LABEL, METRIC_COL, build_curves, fmt, fmtw, pairs  # noqa: E402

PQ = "LRIVF+PQ"
RECIPE, C0, C10, C25, C50 = "GeoRecipe+PQ", "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50"
RECIPE_NC = "GeoRecipe+PQ-NoCascade"
KM_MLP, LL_CENT, LL_MLP = "Factorial-KMeansLists-MLP", "Factorial-LearnedLists-Centroid", "Factorial-LearnedLists-MLP"
IVFPQR, FASTSCAN, HNSW = "IVFPQ+R", "IVFPQFS+R", "HNSW"
SENS = ["LRIVF+PQ-Tau050", "LRIVF+PQ-Tau090", "LRIVF+PQ-R2", "LRIVF+PQ-R4"]
RERANK_METHODS = {IVFPQR, FASTSCAN}
EXEMPT_B5 = {"ScaNN"}

HYPS = [
    ("Z1", RECIPE, LL_CENT, "partition, under centroid routing"),
    ("Z2", KM_MLP, LL_MLP, "partition, under MLP routing"),
    ("Z3", KM_MLP, RECIPE, "routing, on k-means lists"),
    ("Z4", LL_MLP, LL_CENT, "routing, on learned lists"),
    ("Y1", C0, IVFPQR, "cascade alone on k-means lists (IVF-PQ+R at its best re-rank depth)"),
    ("Y2", RECIPE_NC, IVFPQR, "spill alone (IVF-PQ+R at its best re-rank depth)"),
    ("Y3", RECIPE, C0, "copies, given the cascade"),
    ("Y4", RECIPE, FASTSCAN, "recipe vs FastScan (best re-rank depth)"),
    ("Y5", RECIPE, HNSW, "descriptive"),
    ("Y6", RECIPE, IVFPQR, "headline vs tuned re-rank depth"),
]
SENS_HYPS = [(f"S{i + 1}", m, PQ, f"{m} vs LRIVF+PQ") for i, m in enumerate(SENS)]
# Step 2 predictions (fixed in advance): id -> (direction text, needs SUPPORTED on >= 3 of 4 corpora or None)
PREDICTIONS = {
    "Z1": "k-means lists beat learned lists under centroid routing: SUPPORTED on >= 3 of 4",
    "Z2": "k-means lists beat learned lists under MLP routing: SUPPORTED on >= 3 of 4",
    "Z3": "no directional prediction (two-sided)",
    "Z4": "MLP routing beats centroid routing on learned lists: SUPPORTED on >= 3 of 4",
}


def drop_non_default_depths(rows):
    """Keep only depth-256 points of the re-ranking baselines (op ids without an -rr suffix)."""
    return [r for r in rows if not (r["method_id"] in RERANK_METHODS and "-rr" in r["operating_point_id"])]


def pair_stats(curves, ds, a, b):
    pr = pairs(curves, ds, a, b)
    if not pr:
        return None
    d = [cv.matched_work_delta(ca, cb) for _, ca, cb in pr]
    w90 = [cv.work_ratio_at_recall(ca, cb, 0.90) for _, ca, cb in pr]
    w95 = [cv.work_ratio_at_recall(ca, cb, 0.95) for _, ca, cb in pr]
    return {"seeds": [s for s, _, _ in pr], "d": d, "w90": w90, "w95": w95, "verdict": cv.verdict(d)}


def _mean_d(st):
    vals = [x for x in st["d"] if not isinstance(x, str)]
    return sum(vals) / len(vals) if vals else None


def cell_dirs(rows):
    return {(r["dataset"], r["method_id"], int(r["seed"])): Path(r["experiment_dir"]) for r in rows}


def router_cost(d: Path):
    """(mean routing seconds per query, parameter count or centroid count) of one cell."""
    out = {"probe_us_per_query": None, "router_params": None}
    try:
        tb = json.loads((d / "timing_breakdown.json").read_text())
        probe_s = float(tb["stage_breakdown"]["probe_s"])
        nq = sum(1 for _ in open(d / "per_query_debug.csv")) - 1
        out["probe_us_per_query"] = 1e6 * probe_s / max(nq, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        w = np.load(d / "models" / "router_weights.npz")
        out["router_params"] = int(sum(int(np.prod(w[k].shape[1:])) for k in ("W1", "b1", "W2", "b2")))
    except Exception:  # noqa: BLE001
        pass
    return out


def factorial_md(root: Path, rows, curves) -> str:
    dirs = cell_dirs(rows)
    md = ["# Partition x routing factorial\n",
          "Cells: KM x Cent = `GeoRecipe+PQ`, KM x MLP = `Factorial-KMeansLists-MLP`, LL x Cent = "
          "`Factorial-LearnedLists-Centroid`, LL x MLP = `Factorial-LearnedLists-MLP`. Primary metric: "
          "scoring-equivalent work. Entries are the work ratio WR relative to KM x Cent (below 1 = less work), "
          "seed mean [min, max].\n"]
    z_verdicts: dict[str, dict[str, str]] = defaultdict(dict)
    cells = {"KM x Cent": RECIPE, "KM x MLP": KM_MLP, "LL x Cent": LL_CENT, "LL x MLP": LL_MLP}
    for ds in DATASETS:
        if not all(pairs(curves, ds, m, RECIPE) for m in cells.values()):
            continue
        md.append(f"\n## {LABEL[ds]}\n")
        md.append("| | centroid routing | MLP routing |\n|---|---|---|")
        for part, (c_id, m_id) in (("k-means lists", (RECIPE, KM_MLP)), ("learned lists", (LL_CENT, LL_MLP))):
            cols = []
            for m in (c_id, m_id):
                st = pair_stats(curves, ds, m, RECIPE)
                cols.append(f"WR@0.90 {fmtw(st['w90'])}; WR@0.95 {fmtw(st['w95'])}")
            md.append(f"| {part} | {cols[0]} | {cols[1]} |")
        stz = {hid: pair_stats(curves, ds, a, b) for hid, a, b, _ in HYPS if hid.startswith("Z")}
        md.append("")
        for hid, label in (("Z1", "row effect, centroid routing (k-means vs learned lists)"),
                           ("Z2", "row effect, MLP routing (k-means vs learned lists)"),
                           ("Z3", "column effect, k-means lists (MLP vs centroid routing)"),
                           ("Z4", "column effect, learned lists (MLP vs centroid routing)")):
            st = stz[hid]
            if st is None:
                continue
            z_verdicts[hid][ds] = st["verdict"]
            md.append(f"- {hid} {label}: dR {fmt(st['d'])}, verdict {st['verdict']}")
        d3, d4 = _mean_d(stz["Z3"]), _mean_d(stz["Z4"])
        if d3 is not None and d4 is not None:
            md.append(f"- interaction (Z3 dR minus Z4 dR): {d3 - d4:+.3f}")
        # router cost
        md.append("\n| cell | routing | mean routing time per query (us) | router parameters / centroids |\n|---|---|---|---|")
        for name, m in cells.items():
            d = dirs.get((ds, m, 0))
            if d is None:
                continue
            if "MLP" in name:
                rc = router_cost(d)
                us = "n/a" if rc["probe_us_per_query"] is None else f"{rc['probe_us_per_query']:.1f}"
                md.append(f"| {name} | MLP | {us} | {rc['router_params']} parameters |")
            else:
                rc = router_cost(d)
                us = "n/a" if rc["probe_us_per_query"] is None else f"{rc['probe_us_per_query']:.1f}"
                try:
                    nl = int(np.load(d / "staging" / ("ivf_centroids.npy" if m == RECIPE else "list_centroids.npy")).shape[0])
                except Exception:  # noqa: BLE001
                    nl = "n/a"
                md.append(f"| {name} | centroid distance | {us} | {nl} centroids |")
    md.append("\n## Predictions fixed in advance (docs/EXPERIMENTS.md, Add-on 2)\n")
    md.append("| id | prediction | corpora SUPPORTED | CONTRADICTED | other | outcome |\n|---|---|---|---|---|---|")
    for hid, text in PREDICTIONS.items():
        v = z_verdicts.get(hid, {})
        sup = sum(x == cv.SUPPORTED for x in v.values())
        con = sum(x == cv.CONTRADICTED for x in v.values())
        other = len(v) - sup - con
        if hid == "Z3":
            outcome = "no prediction"
        elif len(v) < 4:
            outcome = f"n/a ({len(v)} of 4 corpora present)"
        else:
            outcome = "MATCHED" if sup >= 3 else "NOT MATCHED"
        md.append(f"| {hid} | {text} | {sup} | {con} | {other} | {outcome} |")
    return "\n".join(md) + "\n"


def figure_factorial(out: Path, rows, work_col: str, written: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figures import series  # noqa: E402

    style = {RECIPE: ("#1b7837", "--", "k-means lists, centroid routing"),
             KM_MLP: ("#1b7837", "-", "k-means lists, MLP routing"),
             LL_CENT: ("#762a83", "--", "learned lists, centroid routing"),
             LL_MLP: ("#762a83", "-", "learned lists, MLP routing")}
    dss = [d for d in DATASETS if any(r["dataset"] == d and r["method_id"] == KM_MLP for r in rows)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(7, 4.5), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        for m, (colour, ls, label) in style.items():
            ser = series(rows, ds, m, work_col)
            if not ser:
                continue
            lens = {len(v) for v in ser.values()}
            n = min(lens)
            xs = np.mean([[p[0] for p in v[:n]] for v in ser.values()], axis=0)
            ys = np.mean([[p[1] for p in v[:n]] for v in ser.values()], axis=0)
            ax.plot(xs, ys, color=colour, ls=ls, marker="o", ms=3, label=label)
        ax.set_xscale("log")
        ax.set_title(LABEL[ds], fontsize=8)
        ax.set_xlabel("scoring-equivalent work per query", fontsize=7)
        ax.set_ylabel("recall@10")
    axes[0][-1].legend(fontsize=5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = out / f"F9_factorial.{ext}"
        fig.savefig(p, dpi=150)
        written.append(p)
    plt.close(fig)


def budget_rows(rows, rep, curves):
    out = []
    size = {}
    for r in rows:
        size[(r["dataset"], r["method_id"], int(r["seed"]))] = r.get("index_size_without_vectors_mb", "")
    for ds in DATASETS:
        for (d2, m, s), v in sorted(rep.items()):
            if d2 != ds or m not in (C0, C10, C25, C50, RECIPE):
                continue
            curve = curves.get((ds, m, s))
            out.append({
                "dataset": ds, "seed": s, "setting": {C0: "C0", C10: "C10", C25: "C25", C50: "C50",
                                                       RECIPE: "inherited"}[m],
                "total_postings": v["total_postings"], "extra_copies": v["extra_copies"],
                "index_size_without_vectors_mb": size.get((ds, m, s), ""),
                "work_at_recall_0.90": "" if curve is None else cv.work_at_recall(curve, 0.90),
                "work_at_recall_0.95": "" if curve is None else cv.work_at_recall(curve, 0.95),
            })
    return out


def load_rep(root: Path):
    rep = {}
    p = root / "exports" / "replication.csv"
    if p.exists():
        for r in load_rows(p):
            rep[(r["dataset"], r["method_id"], int(r["seed"]))] = {
                k: num(r.get(k)) for k in ("extra_copies", "budget_points", "total_postings", "copy_fraction")}
    return rep


def checks(root: Path, rows, rep, addon_root: Path, paper_root: Path):
    res = []
    dirs = cell_dirs(rows)
    plan = [l.split("\t") for l in (root / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    bad = [f"{st}/{ds}/{m}/seed{s}" for st, ds, m, s, _p, stamp, _d in plan if not Path(stamp).exists()]
    res.append(("B1 all cells done", not bad, ", ".join(bad[:10])))

    # B2 reproduction of runs/addon
    bad, seen = [], 0
    ref_path = addon_root / "exports" / "rows.csv"
    if not ref_path.exists():
        res.append(("B2 LRIVF+PQ and GeoRecipe+PQ reproduce the add-on campaign", False, f"missing {ref_path}"))
    else:
        ref = {}
        for r in load_rows(ref_path):
            if r["method_id"] in (PQ, RECIPE):
                ref[(r["dataset"], r["method_id"], int(r["seed"]), r["operating_point_id"])] = r
        for r in rows:
            if r["method_id"] not in (PQ, RECIPE) or r["study"] not in ("main", "decomposition"):
                continue
            key = (r["dataset"], r["method_id"], int(r["seed"]), r["operating_point_id"])
            if key not in ref:
                continue
            seen += 1
            a, b = num(r["work_scoring_equivalent"]), num(ref[key].get("work_scoring_equivalent"))
            dr = abs(num(r["recall_at_10"]) - num(ref[key]["recall_at_10"]))
            if a is None or b is None or dr > 0.01 or abs(a - b) > 0.10 * b:
                bad.append(f"{key}: recall {r['recall_at_10']} vs {ref[key]['recall_at_10']}, work {a} vs {b}")
        res.append(("B2 LRIVF+PQ and GeoRecipe+PQ reproduce the add-on campaign (|dR| <= 0.01, work within 10%)",
                    not bad and seen > 0, "; ".join(bad[:5])))

    # B3 copy budgets
    bad, seen = [], 0
    for (ds, m, s), v in rep.items():
        d = dirs.get((ds, m, s))
        if m in (C0, C10, C25, C50):
            frac = {C0: 0.0, C10: 0.10, C25: 0.25, C50: 0.50}[m]
            n = int(v["total_postings"] - v["extra_copies"])
            try:
                a = int(json.loads((d / "config.json").read_text())["max_assignments"])
            except Exception:  # noqa: BLE001
                a = 3
            want = round(frac * n) * (a - 1)
            seen += 1
            if int(v["extra_copies"]) != want:
                bad.append(f"{ds}/{m}/seed{s}: {v['extra_copies']} vs {want}")
        elif m in (RECIPE, RECIPE_NC, KM_MLP, LL_CENT, LL_MLP):
            ref = rep.get((ds, PQ, s))
            seen += 1
            if ref is None or int(v["extra_copies"]) != int(ref["extra_copies"]):
                bad.append(f"{ds}/{m}/seed{s}: {v['extra_copies']} vs LRIVF+PQ {None if ref is None else ref['extra_copies']}")
    res.append(("B3 copy budgets (C0 none, Cx round(x*N)*(A-1), inherited equals LRIVF+PQ's)", not bad and seen > 0,
                "; ".join(bad[:5])))

    # B4 dense classical rows vs paper at default operating points
    bad, seen = [], 0
    pp = paper_root / "exports" / "rows.csv"
    if not pp.exists():
        res.append(("B4 dense classical rows match the reference at default operating points", False, f"missing {pp}"))
    else:
        ref = {}
        for r in load_rows(pp):
            if r["method_id"] in ("IVF", "IVFPQ+R", "HNSW"):
                ref[(r["dataset"], r["method_id"], int(r["seed"]), r["operating_point_id"])] = r
        tol = {"IVF": (0.002, 0.01), "IVFPQ+R": (0.002, 0.01), "HNSW": (0.01, 0.05)}
        for r in rows:
            key = (r["dataset"], r["method_id"], int(r["seed"]), r["operating_point_id"])
            if r["method_id"] not in tol or key not in ref:
                continue
            seen += 1
            rt, wt = tol[r["method_id"]]
            a = num(r["work_scoring_equivalent"])
            b = num(ref[key].get("work_scoring_equivalent")) if ref[key].get("work_scoring_equivalent") not in (None, "") \
                else num(ref[key].get("avg_computations"))
            if a is None or b is None or abs(num(r["recall_at_10"]) - num(ref[key]["recall_at_10"])) > rt \
                    or abs(a - b) > wt * b:
                bad.append(f"{key}: recall {r['recall_at_10']} vs {ref[key]['recall_at_10']}, work {a} vs {b}")
        res.append(("B4 dense classical rows match the reference at default operating points (section 8 tolerances)",
                    not bad and seen > 0, "; ".join(bad[:5])))

    # B5 work column present
    bad = sorted({f"{r['dataset']}/{r['method_id']}" for r in rows
                  if r["work_scoring_equivalent"] == "" and r["method_id"] not in EXEMPT_B5})
    res.append(("B5 every row has work_scoring_equivalent (ScaNN exempt)", not bad and bool(rows), ", ".join(bad[:8])))

    # B6 lineage
    bad, seen, done = [], 0, set()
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
    res.append(("B6 lineage names the main LRIVF+PQ cell of this campaign, dataset and seed", not bad and seen > 0,
                "; ".join(bad[:5])))

    # B7 sanity
    bad = []
    for r in rows:
        for c in ("recall_at_1", "recall_at_10", "recall_at_100", "avg_computations", "work_scoring_equivalent",
                  "work_postings", "work_reported", "qps_batch_1", "qps_batch_256"):
            if r.get(c, "") == "":
                continue
            v = num(r[c])
            if v is None or math.isnan(v) or v < 0:
                bad.append(f"{r['dataset']}/{r['method_id']}/{r['operating_point_id']}/{c}={r[c]}")
    res.append(("B7 no NaN or negative values", not bad and bool(rows), "; ".join(bad[:5])))

    # B8 monotone copies
    bad, seen = [], 0
    for ds in DATASETS:
        e = {m: rep.get((ds, m, 0), {}).get("extra_copies") for m in [PQ, *SENS]}
        if any(e[m] is None for m in SENS):
            continue
        seen += 1
        if not (e["LRIVF+PQ-Tau050"] < e[PQ] < e["LRIVF+PQ-Tau090"] and e["LRIVF+PQ-R2"] < e[PQ] < e["LRIVF+PQ-R4"]):
            bad.append(f"{ds}: {e}")
    res.append(("B8 extra copies monotone: Tau050 < LRIVF+PQ < Tau090 and R2 < LRIVF+PQ < R4", not bad and seen > 0,
                "; ".join(bad[:5])))

    # B9 re-rank depth
    bad, seen = [], 0
    by = defaultdict(dict)
    for r in rows:
        if r["method_id"] in RERANK_METHODS and r["rerank_depth"] != "":
            m = re.match(r"nprobe-(\d+)", r["operating_point_id"])
            by[(r["dataset"], r["method_id"], int(r["seed"]), int(m.group(1)))][int(float(r["rerank_depth"]))] = r
    for key, d in by.items():
        seen += 1
        if sorted(d) != [64, 128, 256, 512]:
            bad.append(f"{key}: depths {sorted(d)}")
            continue
        w = [num(d[k]["work_scoring_equivalent"]) for k in (64, 128, 256, 512)]
        if not all(b > a for a, b in zip(w, w[1:])):
            bad.append(f"{key}: work {w}")
        if d[256]["operating_point_id"] != f"nprobe-{key[3]}":
            bad.append(f"{key}: depth-256 row is named {d[256]['operating_point_id']}")
    res.append(("B9 scoring-equivalent work strictly increases with re-rank depth; depth 256 is the default name",
                not bad and seen > 0, "; ".join(bad[:5])))

    # F1-F3, F5
    def arr(ds, m, s, rel):
        d = dirs.get((ds, m, s))
        return None if d is None else np.load(d / "staging" / rel, mmap_mode="r")

    def identical(ds, a, b, s):
        issues = []
        for rel in ("point_to_buckets.npy", "pq_codes.npy", "lookups/rep0_offsets.npy", "lookups/rep0_ids.npy"):
            x, y = arr(ds, a, s, rel), arr(ds, b, s, rel)
            if x is None or y is None or not np.array_equal(x, y):
                issues.append(rel)
        return issues

    for fid, a, b, text in (("F1", RECIPE, KM_MLP, "KM x Cent and KM x MLP: identical primaries, copies and codes"),
                            ("F2", LL_CENT, LL_MLP, "LL x Cent and LL x MLP: identical primaries, copies and codes")):
        bad, seen = [], 0
        for (ds, m, s) in dirs:
            if m == a and (ds, b, s) in dirs:
                seen += 1
                try:
                    issues = identical(ds, a, b, s)
                except Exception as exc:  # noqa: BLE001
                    issues = [str(exc)]
                if issues:
                    bad.append(f"{ds}/seed{s}: {issues}")
        res.append((f"{fid} {text}", not bad and seen > 0, "; ".join(bad[:5])))

    bad, seen = [], 0
    for (ds, m, s) in dirs:
        if m == PQ and all((ds, x, s) in rep for x in (RECIPE, KM_MLP, LL_CENT, LL_MLP)):
            seen += 1
            budgets = {x: rep[(ds, x, s)]["budget_points"] for x in (RECIPE, KM_MLP, LL_CENT, LL_MLP)}
            if len(set(budgets.values())) != 1:
                bad.append(f"{ds}/seed{s}: {budgets}")
    res.append(("F3 all four factorial cells of a (dataset, seed) share budget_points", not bad and seen > 0,
                "; ".join(bad[:5])))

    bad, seen = [], 0
    for (ds, m, s), d in dirs.items():
        if m != KM_MLP:
            continue
        seen += 1
        log = root / "logs" / "cells" / "decomposition" / ds / f"factorial-kmeanslists-mlp-seed{s}.log"
        try:
            moved = re.findall(r"moved=([0-9.]+)", log.read_text())
            if not moved or any(float(x) != 0.0 for x in moved):
                bad.append(f"{ds}/seed{s}: moved values {sorted(set(moved))[:4]}")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{ds}/seed{s}: {exc}")
    res.append(("F4 Factorial-KMeansLists-MLP logs moved=0.000 at every epoch", not bad and seen > 0, "; ".join(bad[:5])))

    bad, seen = [], 0
    for (ds, m, s) in dirs:
        if m == LL_MLP and (ds, PQ, s) in dirs:
            seen += 1
            if not np.array_equal(arr(ds, m, s, "point_to_buckets.npy")[:, 0], arr(ds, PQ, s, "point_to_buckets.npy")[:, 0]):
                bad.append(f"{ds}/seed{s}")
    res.append(("F5 Factorial-LearnedLists-MLP primaries equal the main LRIVF+PQ cell's", not bad and seen > 0,
                ", ".join(bad[:5])))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--addon-root", required=True)
    ap.add_argument("--paper-root", required=True)
    a = ap.parse_args()
    root = Path(a.campaign_root)
    out = root / "exports"
    rows = load_rows(out / "rows.csv")
    rep = load_rep(root)
    # envelope: all depths; rr256: depth-256 points only
    for metric in ("scoring_equivalent", "postings", "reported"):
        hypothesis_pass(out, rows, metric, hyps=HYPS, prefix="addon2_hypotheses")
    hypothesis_pass(out, drop_non_default_depths(rows), "scoring_equivalent", hyps=HYPS,
                    prefix="addon2_hypotheses_rr256")
    hypothesis_pass(out, rows, "scoring_equivalent", hyps=SENS_HYPS, prefix="addon2_sensitivity")
    curves = build_curves(rows, METRIC_COL["scoring_equivalent"])
    (out / "addon2_factorial.md").write_text(factorial_md(root, rows, curves), encoding="utf-8")
    written: list[Path] = []
    figure_factorial(out, rows, METRIC_COL["scoring_equivalent"], written)
    bud = budget_rows(rows, rep, curves)
    cols = ["dataset", "seed", "setting", "total_postings", "extra_copies", "index_size_without_vectors_mb",
            "work_at_recall_0.90", "work_at_recall_0.95"]
    with open(out / "addon2_budget.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(bud)
    res = checks(root, rows, rep, Path(a.addon_root), Path(a.paper_root))
    lines = ["# Add-on 2 checks\n"]
    for name, ok, detail in res:
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    (out / "addon2_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[addon2_report] wrote {out / 'addon2_checks.md'} and the hypothesis, factorial, budget, sensitivity files")
    failed = [n for n, ok, _ in res if not ok]
    if failed:
        print(f"[addon2_report] {len(failed)} check(s) FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
