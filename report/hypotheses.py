"""H1-H10 (docs/EXPERIMENTS.md section 6) and the section 7 sanity checks."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curves as cv  # noqa: E402
from collect import load_rows, num  # noqa: E402

DATASETS = ["glove", "sift", "gist", "deep1m", "glove10k"]
LABEL = {"glove": "GloVe-1.2M", "sift": "SIFT-1M", "gist": "GIST-1M", "deep1m": "Deep-10M", "glove10k": "GloVe-10K"}
PQ = "LRIVF+PQ"
# (id, claim, A, B)
HYPS = [
    ("H1", "Learned routing does not reduce work over k-means routing", "LRIVF", "IVF"),
    ("H3", "The cascade cuts work at equal recall", PQ, "LRIVF+PQ-NoCascade"),
    ("H4", "Copies raise recall at equal work", PQ, "LRIVF+PQ-NoMultiAssign"),
    ("H5a", "Router confidence picks better points than chance", PQ, "LRIVF+PQ-RandomReplicate"),
    ("H5b", "Geometric spilling beats router-confidence copying", "LRIVF+PQ-GeoSpillReplicate", PQ),
    ("H5c", "Balance alone (load-aware) competes with router confidence (no direction)",
     "LRIVF+PQ-LoadAwareReplicate", PQ),
    ("H6", "Router entropy is a better probe signal than geometric entropy", PQ, "LRIVF+PQ-GeoEntropyProbe"),
    ("H7", "Entropy-adaptive probing beats fixed probing", PQ, "LRIVF+PQ-FixedProbe"),
    ("H8", "BCE training beats softmax cross-entropy", PQ, "LRIVF+PQ-SoftmaxCE"),
    ("H9a", "Router is not under-trained (60 epochs vs 20)", "LRIVF+PQ-Epochs60", PQ),
    ("H9b", "Router is not under-sized (1024 vs 512 hidden)", "LRIVF+PQ-Hidden1024", PQ),
    ("H10a", "Hybrid vs IVF-PQ+R (descriptive)", "LRIVF+PQ-GeoSpillReplicate", "IVFPQ+R"),
    ("H10b", "Hybrid vs HNSW (descriptive)", "LRIVF+PQ-GeoSpillReplicate", "HNSW"),
    ("H10c", "Hybrid vs IVF (descriptive)", "LRIVF+PQ-GeoSpillReplicate", "IVF"),
]


METRIC_COL = {"scoring_equivalent": "work_scoring_equivalent", "postings": "work_postings",
              "reported": "work_reported"}
METRIC_SUFFIX = {"scoring_equivalent": "", "postings": "_postings", "reported": "_reported"}
METRIC_LABEL = {"scoring_equivalent": "scoring-equivalent work per query",
                "postings": "candidates in the probed postings per query",
                "reported": "reported work (avg_computations) per query"}
MISSING = "n/a (metric missing)"


def build_curves(rows, work_col="work_scoring_equivalent"):
    pts = defaultdict(list)
    for r in rows:
        w, rec = num(r.get(work_col)), num(r["recall_at_10"])
        if w is not None and rec is not None:
            pts[(r["dataset"], r["method_id"], int(r["seed"]))].append((w, rec))
    return {k: cv.make_curve(v) for k, v in pts.items()}


def seeds_of(curves, ds, m):
    return sorted(s for (d, mm, s) in curves if d == ds and mm == m)


def pairs(curves, ds, a, b):
    sa, sb = seeds_of(curves, ds, a), seeds_of(curves, ds, b)
    if not sa or not sb:
        return []
    use = sorted(set(sa) | set(sb)) if (len(sa) > 1 or len(sb) > 1) else sa
    out = []
    for s in use:
        ca = curves.get((ds, a, s)) or (curves[(ds, a, sa[0])] if len(sa) == 1 else None)
        cb = curves.get((ds, b, s)) or (curves[(ds, b, sb[0])] if len(sb) == 1 else None)
        if ca is not None and cb is not None:
            out.append((s, ca, cb))
    return out


def fmt(vals):
    nums = [v for v in vals if not isinstance(v, str)]
    miss = len(vals) - len(nums)
    if not nums:
        return vals[0] if vals else "-"
    s = f"{sum(nums) / len(nums):+.3f} [{min(nums):+.3f}, {max(nums):+.3f}]"
    return s + (f" ({miss} unreached)" if miss else "")


def fmtw(vals):
    nums = [v for v in vals if not isinstance(v, str)]
    miss = len(vals) - len(nums)
    if not nums:
        return vals[0] if vals else "-"
    s = f"{sum(nums) / len(nums):.2f} [{min(nums):.2f}, {max(nums):.2f}]"
    return s + (f" ({miss} unreached)" if miss else "")


def h2_rows(root):
    p = root / "exports" / "list_balance.csv"
    out = []
    if not p.exists():
        return out
    by = defaultdict(list)
    for r in load_rows(p):
        if r["method_id"] == PQ and r["study"] == "main" and num(r["E_primary_over_kmeans"]) is not None:
            by[r["dataset"]].append((int(r["seed"]), num(r["E_primary_over_kmeans"])))
    for ds in DATASETS:
        if ds in by:
            v = [x for _, x in sorted(by[ds])]
            out.append((ds, [s for s, _ in sorted(by[ds])], v, "SUPPORTED" if all(x > 1 for x in v) else "CONTRADICTED"))
    return out


def checks(root, rows):
    res = []
    plan = [l.split("\t") for l in (root / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    # 1
    bad = []
    for study, ds, m, s, _p, stamp, _d in plan:
        if Path(stamp).exists():
            continue
        f = Path(stamp + ".failed")
        if m == "NeuralLSH" and f.exists() and "TIMEOUT" in f.read_text():
            continue
        bad.append(f"{study}/{ds}/{m}/seed{s}")
    res.append(("1 every planned cell has a .done stamp (NeuralLSH timeouts allowed)", not bad, ", ".join(bad[:10])))
    # 2
    rep = {}
    p = root / "exports" / "replication.csv"
    if p.exists():
        for r in load_rows(p):
            rep[(r["dataset"], r["method_id"], r["seed"])] = num(r["extra_copies"])
    bad = []
    seen = 0
    for (ds, m, s), v in rep.items():
        if m in ("LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate", "LRIVF+PQ-GeoSpillReplicate"):
            ref = rep.get((ds, PQ, s))
            seen += 1
            if ref is None or v is None or v != ref:
                bad.append(f"{ds}/{m}/seed{s}: {v} vs {ref}")
    res.append(("2 copy budget matched to LRIVF+PQ", not bad and seen > 0, "; ".join(bad[:5])))
    # 3
    pr = {}
    for r in rows:
        pr[(r["dataset"], r["method_id"], r["seed"], r["operating_point_id"])] = num(r["avg_probe_count"])
    bad, seen = [], 0
    for (ds, m, s, op), v in pr.items():
        if m != "LRIVF+PQ-GeoEntropyProbe":
            continue
        ref = pr.get((ds, PQ, s, op))
        seen += 1
        if v is None or ref is None or abs(v - ref) > 0.10 * ref:
            bad.append(f"{ds}/seed{s}/{op}: {v} vs {ref}")
    res.append(("3 probe budget matched (within 10%)", not bad and seen > 0, "; ".join(bad[:5])))
    # 4
    bad = []
    for r in rows:
        for c in ("recall_at_1", "recall_at_10", "recall_at_100", "avg_computations", "qps_batch_1", "qps_batch_256"):
            if r[c] == "":
                continue
            v = num(r[c])
            if v is None or math.isnan(v) or v < 0:
                bad.append(f"{r['dataset']}/{r['method_id']}/{r['operating_point_id']}/{c}={r[c]}")
    res.append(("4 no NaN or negative values", not bad, "; ".join(bad[:5])))
    # 5
    bad, seen = [], 0
    main_dirs = {}
    for r in rows:
        if r["study"] == "main" and r["method_id"] == PQ:
            main_dirs[(r["dataset"], r["seed"])] = Path(r["experiment_dir"]).resolve()
    done = set()
    for r in rows:
        if r["study"] != "decomposition" or r["experiment_dir"] in done:
            continue
        done.add(r["experiment_dir"])
        seen += 1
        lin = Path(r["experiment_dir"]) / "router_checkpoint_lineage.json"
        try:
            src = Path(json.loads(lin.read_text())["source"]).resolve()
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{r['dataset']}/{r['method_id']}: {exc}")
            continue
        if src != main_dirs.get((r["dataset"], r["seed"])):
            bad.append(f"{r['dataset']}/{r['method_id']}/seed{r['seed']}: {src}")
    res.append(("5 decomposition lineage names the main LRIVF+PQ cell", not bad and seen > 0, "; ".join(bad[:5])))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--work-metric", choices=sorted(METRIC_COL), default="scoring_equivalent")
    a = ap.parse_args()
    root = Path(a.campaign_root)
    out = root / "exports"
    rows = load_rows(out / "rows.csv")
    sfx = METRIC_SUFFIX[a.work_metric]
    curves = build_curves(rows, METRIC_COL[a.work_metric])
    present = {(r["dataset"], r["method_id"]) for r in rows}
    md, csv_rows = [f"# Hypotheses (work = {METRIC_LABEL[a.work_metric]})\n"], []
    for hid, claim, A, B in HYPS:
        md.append(f"\n## {hid}: {claim}\n\nA = {A}, B = {B}\n")
        md.append("| dataset | seeds | dR mean [min, max] | WR@0.90 | WR@0.95 | verdict |\n|---|---|---|---|---|---|")
        for ds in DATASETS:
            pr = pairs(curves, ds, A, B)
            if not pr:
                if (ds, A) in present and (ds, B) in present:
                    md.append(f"| {LABEL[ds]} | - | {MISSING} | {MISSING} | {MISSING} | {MISSING} |")
                    csv_rows.append({"hypothesis": hid, "A": A, "B": B, "dataset": ds, "seeds": "",
                                     "dR": MISSING, "WR_0.90": MISSING, "WR_0.95": MISSING, "verdict": MISSING})
                continue
            d = [cv.matched_work_delta(ca, cb) for _, ca, cb in pr]
            w90 = [cv.work_ratio_at_recall(ca, cb, 0.90) for _, ca, cb in pr]
            w95 = [cv.work_ratio_at_recall(ca, cb, 0.95) for _, ca, cb in pr]
            v = cv.verdict(d)
            seeds = ",".join(str(s) for s, _, _ in pr)
            md.append(f"| {LABEL[ds]} | {seeds} | {fmt(d)} | {fmtw(w90)} | {fmtw(w95)} | {v} |")
            csv_rows.append({"hypothesis": hid, "A": A, "B": B, "dataset": ds, "seeds": seeds,
                             "dR": fmt(d), "WR_0.90": fmtw(w90), "WR_0.95": fmtw(w95), "verdict": v})
    md.append("\n## H2: router lists are larger per probe than k-means lists\n")
    md.append("| dataset | seeds | E_primary / E_kmeans | verdict |\n|---|---|---|---|")
    for ds, seeds, vals, v in h2_rows(root):
        md.append(f"| {LABEL[ds]} | {','.join(map(str, seeds))} | {', '.join(f'{x:.2f}' for x in vals)} | {v} |")
        csv_rows.append({"hypothesis": "H2", "A": "E_primary", "B": "E_kmeans", "dataset": ds,
                         "seeds": ",".join(map(str, seeds)), "dR": "", "WR_0.90": "", "WR_0.95": "", "verdict": v})
    (out / f"hypotheses{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cols = ["hypothesis", "A", "B", "dataset", "seeds", "dR", "WR_0.90", "WR_0.95", "verdict"]
    with open(out / f"hypotheses{sfx}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)
    if a.work_metric != "scoring_equivalent":
        print(f"[hypotheses] wrote {out / f'hypotheses{sfx}.md'}")
        return
    res = checks(root, rows)
    lines = ["# Checks\n"]
    for name, ok, detail in res:
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    (out / "checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for n in ("hypotheses.md", "hypotheses.csv", "checks.md"):
        print(f"[hypotheses] wrote {out / n}")


if __name__ == "__main__":
    main()
