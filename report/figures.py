"""Figures F1-F8 (PDF and PNG, 7 x 4.5 in, one facet per dataset)."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import curves as cv  # noqa: E402
from collect import load_rows, num  # noqa: E402
from hypotheses import LABEL, METRIC_COL, METRIC_LABEL, PQ, build_curves, pairs  # noqa: E402
from method_registry import METHODS  # noqa: E402

ORDER = ["glove", "sift", "gist", "deep1m", "glove10k"]
MAIN = ["HNSW", "IVF", "IVFPQ", "IVFPQ+R", "MRPT", "BLISS", "NeuralLSH", "LIRA", "LRIVF", PQ]
COPY = [PQ, "LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate", "LRIVF+PQ-GeoSpillReplicate",
        "LRIVF+PQ-NoMultiAssign"]
PROBE = [PQ, "LRIVF+PQ-GeoEntropyProbe", "LRIVF+PQ-FixedProbe"]
LOSS = [PQ, "LRIVF+PQ-SoftmaxCE", "LRIVF+PQ-Epochs60", "LRIVF+PQ-Hidden1024"]
W, H = 7, 4.5


def name(m):
    return METHODS[m].display_name


def datasets_in(rows):
    have = {r["dataset"] for r in rows}
    return [d for d in ORDER if d in have]


def facets(dss):
    fig, axes = plt.subplots(1, len(dss), figsize=(W, H), squeeze=False)
    return fig, axes[0]


def save(fig, out, stem, written, note=None):
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, dpi=150)
        written.append(p)
    plt.close(fig)


def series(rows, ds, m, xcol, ycol="recall_at_10"):
    """Per seed -> sorted (x, y) points, aggregated by operating point."""
    by = defaultdict(dict)
    for r in rows:
        if r["dataset"] == ds and r["method_id"] == m:
            x, y = num(r[xcol]), num(r[ycol])
            if x is not None and y is not None:
                by[int(r["seed"])][r["operating_point_id"]] = (x, y)
    return {s: sorted(v.values()) for s, v in by.items()}


def plot_methods(ax, rows, ds, methods, xcol, logx=True):
    for m in methods:
        ser = series(rows, ds, m, xcol)
        if not ser:
            continue
        if len(ser) > 1:
            ops = np.array([[p[0] for p in v] for v in ser.values() if len(v) == len(next(iter(ser.values())))])
            ys = np.array([[p[1] for p in v] for v in ser.values() if len(v) == len(next(iter(ser.values())))])
            ax.plot(ops.mean(0), ys.mean(0), marker=METHODS[m].marker, color=METHODS[m].color, label=name(m), ms=4)
            ax.fill_between(ops.mean(0), ys.min(0), ys.max(0), color=METHODS[m].color, alpha=0.2)
        else:
            v = next(iter(ser.values()))
            ax.plot([p[0] for p in v], [p[1] for p in v], marker=METHODS[m].marker, color=METHODS[m].color,
                    label=name(m), ms=4)
    if logx:
        ax.set_xscale("log")
    ax.set_title(LABEL[ds], fontsize=8)
    ax.set_ylabel("recall@10")


def fig_methods(rows, out, stem, methods, xcol, xlabel, written, note=None):
    dss = datasets_in(rows)
    fig, axes = facets(dss)
    for ax, ds in zip(axes, dss):
        plot_methods(ax, rows, ds, methods, xcol)
        ax.set_xlabel(xlabel, fontsize=7)
    axes[-1].legend(fontsize=5)
    save(fig, out, stem, written, note)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--work-metric", choices=sorted(METRIC_COL), default="scoring_equivalent")
    a = ap.parse_args()
    wcol, wlabel = METRIC_COL[a.work_metric], METRIC_LABEL[a.work_metric]
    root = Path(a.campaign_root)
    out = root / "exports"
    rows = load_rows(out / "rows.csv")
    written: list[Path] = []
    fig_methods(rows, out, "F1_recall_vs_work", MAIN, wcol, wlabel, written)
    qps_rows_path = root.parent / "qps" / "exports" / "rows.csv"
    if qps_rows_path.exists():
        qrows, note = load_rows(qps_rows_path), None
    else:
        qrows, note = rows, "measured with concurrent cells"
    fig_methods(qrows, out, "F2_recall_vs_qps256", MAIN, "qps_batch_256", "QPS (batch 256)", written, note)
    fig_methods(qrows, out, "F3_recall_vs_qps1", MAIN, "qps_batch_1", "QPS (batch 1)", written, note)
    fig_methods(rows, out, "F4_copy_rules", COPY, wcol, wlabel, written)
    fig_methods(rows, out, "F5_probe_signal", PROBE, wcol, wlabel, written)
    fig_methods(rows, out, "F6_loss_and_sensitivity", LOSS, wcol, wlabel, written)
    # F7: WR@0.90 of each w/o variant vs LRIVF+PQ
    curves = build_curves(rows, wcol)
    dss = datasets_in(rows)
    wo = ["LRIVF+PQ-NoMultiAssign", "LRIVF+PQ-NoCascade", "LRIVF+PQ-FixedProbe", "LRIVF+PQ-StandardCodes"]
    fig, axes = facets(dss)
    for ax, ds in zip(axes, dss):
        vals = []
        for m in wo:
            pr = pairs(curves, ds, m, PQ)
            w = [cv.work_ratio_at_recall(ca, cb, 0.90) for _, ca, cb in pr]
            w = [x for x in w if not isinstance(x, str)]
            vals.append(sum(w) / len(w) if w else 0.0)
        ax.bar(range(len(wo)), vals, color=[METHODS[m].color for m in wo])
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xticks(range(len(wo)))
        ax.set_xticklabels([name(m) for m in wo], rotation=60, ha="right", fontsize=5)
        ax.set_title(LABEL[ds], fontsize=8)
        ax.set_ylabel("work at 0.90 recall vs LR-IVF", fontsize=6)
    save(fig, out, "F7_ablation_bars", written)
    # F8: list balance
    lb = out / "list_balance.csv"
    fig, axes = facets(dss)
    brows = load_rows(lb) if lb.exists() else []
    for ax, ds in zip(axes, dss):
        sel = [r for r in brows if r["dataset"] == ds and r["method_id"] == PQ and r["study"] == "main"]
        p = [num(r["E_primary_over_kmeans"]) for r in sel if num(r["E_primary_over_kmeans"]) is not None]
        s = [num(r["E_served_over_kmeans"]) for r in sel if num(r["E_served_over_kmeans"]) is not None]
        ax.bar([0, 1], [np.mean(p) if p else 0, np.mean(s) if s else 0], color=["#1f78b4", "#e6550d"])
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["E_primary/E_kmeans", "E_served/E_kmeans"], fontsize=6)
        ax.set_title(LABEL[ds], fontsize=8)
    save(fig, out, "F8_list_balance", written)
    for p in written:
        print(f"[figures] wrote {p}")


if __name__ == "__main__":
    main()
