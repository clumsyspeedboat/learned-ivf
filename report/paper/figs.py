"""Paper figures from data/analysis.json (and data/train_traces.json, data/oracle_bound.csv).

Print figures for LNCS (text width 12.2 cm). One palette (validated: 7 categorical slots, light surface), a marker
and line style per series as secondary encoding, one-line legends, no figure titles (captions carry them). Panels
whose cells are not finished are drawn empty with a short note, never dropped, so the layout is final.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from paths import BASE, CODE, DATA, RES, RUNS  # noqa: E402,F401
OUT = RES / "fig"
A = json.loads((RES / "data" / "analysis.json").read_text())
CORPORA = ["glove", "sift", "gist", "deep1m"]
CNAME = {"glove": "GloVe-1.2M", "sift": "SIFT-1M", "gist": "GIST-1M", "deep1m": "Deep-10M"}
CMARK = {"glove": "o", "sift": "s", "gist": "^", "deep1m": "D"}
INK, MUTED, FAINT, GRID = "#1f2328", "#5c6470", "#c9ced6", "#e6e8eb"
# validated categorical order (blue, orange, aqua, yellow, magenta, green, violet)
P = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
GEO, LEARN, COMP, NONE = P[0], P[1], P[6], "#8a919c"
TW = 4.8  # LNCS text width in inches (12.2 cm)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    (RES / "png").mkdir(parents=True, exist_ok=True)
    fig.savefig(RES / "png" / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)
    print("wrote", name)


def empty(ax, note="pending"):
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=6.3,
            style="italic")


def corpus_legend(fig, y=1.0, extra=()):
    hs = [Line2D([], [], ls="none", marker=CMARK[c], ms=4, mfc="white", mec=INK, mew=0.8, label=CNAME[c])
          for c in CORPORA] + list(extra)
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, y), handletextpad=0.3,
               columnspacing=1.2)


# ---------------------------------------------------------------------------------------------------------------
# Fig. 1: methods and controls on the six decisions of an IVF index (successor of draft G)
# ---------------------------------------------------------------------------------------------------------------
COLS = ["Training", "Partition", "Copies", "Routing", "Probe count", "Scoring"]
g, l, c, n = "geo", "learn", "comp", "none"
KIND = {g: GEO, l: LEARN, c: COMP, n: NONE}


def fig_methods():
    S = lambda k, t, sub=None: (k, t, sub)  # noqa: E731
    rows = [
        ("hdr", "Baselines"),
        ("IVF-PQ+R", [S(n, "none"), S(g, "k-means"), S(n, "none"), S(g, "centroid"), S(g, "fixed"), S(c, "PQ + re-rank")]),
        ("ScaNN", [S(n, "none"), S(g, "k-means"), S(g, "SOAR spill"), S(g, "centroid"), S(g, "fixed"), S(c, "aniso. PQ")]),
        ("Neural LSH", [S(l, "softmax CE"), S(l, "graph cut"), S(n, "none"), S(l, "MLP"), S(g, "fixed"), S(n, "exact")]),
        ("BLISS", [S(l, "BCE"), S(l, "MLP lists"), S(l, "repetitions"), S(l, "MLP"), S(g, "fixed"), S(n, "vote, exact")]),
        ("LIRA", [S(l, "probe net"), S(g, "k-means"), S(l, "model"), S(l, "probe net"), S(l, "threshold"), S(n, "local index")]),
        ("sep", ""),
        ("L-IVF", [S(l, "BCE"), S(l, "learned"), S(l, "low-confid."), S(l, "MLP"), S(l, "entropy"),
                   S(c, "PQ cascade")]),
        ("Geometric recipe", [S(n, "none"), S(g, "k-means"), S(g, "nearest list"),
                              S(g, "centroid"), S(g, "fixed"), S(c, "PQ cascade")]),
    ]
    x_name, x0 = 0.0, 0.98
    cws = [0.68, 0.6, 0.68, 0.6, 0.72, 0.72]  # per-column widths: room for the longest label in each
    xs = [x0 + sum(cws[:j]) for j in range(6)]
    h = 0.255
    nrow = sum(1 for r in rows)
    fig = plt.figure(figsize=(TW, 0.35 + nrow * h * 0.48))
    ax = fig.add_axes([0, 0, 1, 1])
    W = x0 + sum(cws)
    ax.set_xlim(0, W)
    ax.set_ylim(-nrow * h - 0.05, 0.42)
    ax.axis("off")
    for j, col in enumerate(COLS):
        ax.text(xs[j] + 0.03, 0.2, col, fontsize=7.4, weight="bold", va="center")
    ax.plot([0, W], [0.06, 0.06], color=MUTED, lw=0.6)
    y = 0.06
    for r in rows:
        if r[0] == "sep":
            y -= h * 0.35
            ax.plot([0, W], [y + 0.02, y + 0.02], color=MUTED, lw=0.5)
            continue
        if r[0] == "hdr":
            y -= h * 0.9
            ax.text(x_name, y + 0.02, r[1], fontsize=7.0, color=MUTED, style="italic", va="center")
            continue
        name, cells = r
        two = any(cl and cl[2] for cl in cells)
        step = h * (1.45 if two else 1.0)
        y -= step
        yc = y + step / 2 - 0.05
        ax.text(x_name, yc, name, fontsize=7.4, weight="bold" if name in ("L-IVF", "Geometric recipe") else "normal",
                va="center")
        for j, cl in enumerate(cells):
            xx = xs[j] + 0.03
            if cl is None:
                ax.plot([xx + 0.02, xx + 0.1], [yc, yc], color=FAINT, lw=0.8)
                continue
            k, t, sub = cl
            ax.plot([xx + 0.03], [yc + (0.045 if sub else 0)], "o", ms=4.0, color=KIND[k], mec="white", mew=0.4)
            ax.text(xx + 0.085, yc + (0.045 if sub else 0), t, fontsize=7.2, va="center")
            if sub:
                ax.text(xx + 0.09, yc - 0.085, sub, fontsize=5.4, va="center", color=MUTED)
        ax.plot([0, W], [y, y], color=GRID, lw=0.4)
    ax.set_ylim(y - 0.05, 0.42)
    hs = [Line2D([], [], ls="none", marker="o", ms=4, color=KIND[k], label=t)
          for k, t in ((g, "geometric"), (l, "learned"), (c, "compressed scoring"), (n, "none"))]
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.62, 0.985), handletextpad=0.2,
               columnspacing=1.0, fontsize=7.0)
    save(fig, "fig_methods")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 2: the four factors -- grid main effects (dR) per corpus, with the pooled effect
# ---------------------------------------------------------------------------------------------------------------
EFFECTS = [  # (effect key in final_report.grid_effects, label, sign so that + = the first option better)
    ("partition K vs L", "k-means lists  over  learned lists", 1),
    ("copies none vs near", "nearest-list copies  over  none", -1),
    ("copies none vs conf", "low-confidence copies  over  none", -1),
    ("copies near vs conf", "nearest-list  over  low-confidence copies", 1),
    ("routing cent vs mlp", "centroid routing  over  learned routing", 1),
    ("probe fix vs adapt", "fixed count  over  entropy-adaptive count", 1),
]


def fig_effects():
    eff = {(r["corpus"], r["effect"]): r for r in A["effects"]}
    fig, ax = plt.subplots(figsize=(TW, 1.75))
    nE = len(EFFECTS)
    for i, (key, lab, sgn) in enumerate(EFFECTS):
        y = nE - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f4f5f7", lw=0, zorder=0)
        for k, ds in enumerate(CORPORA):
            r = eff.get((ds, key))
            if not r or r["dR"] is None:
                continue
            d, lo, hi = sgn * r["dR"], sgn * r["lo"], sgn * r["hi"]
            lo, hi = min(lo, hi), max(lo, hi)
            yy = y + 0.27 - k * 0.18
            ax.plot([lo, hi], [yy, yy], color=INK, lw=0.8, zorder=2)
            ax.plot([d], [yy], ls="none", marker=CMARK[ds], ms=3.6, mfc="white", mec=INK, mew=0.8, zorder=3)
        pr = eff.get(("pooled", key))
        if pr and pr["dR"] is not None:
            ax.plot([sgn * pr["dR"]], [y], marker="|", ms=11, mew=1.6, color=GEO if sgn * pr["dR"] > 0 else LEARN,
                    zorder=4)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_yticks(range(nE))
    ax.set_yticklabels([e[1] for e in EFFECTS][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, nE - 0.4)
    ax.set_xlabel(r"$\Delta R$: recall@10 gained at matched work (first option minus second)")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.spines["left"].set_visible(False)
    corpus_legend(fig, y=0.97, extra=[Line2D([], [], ls="none", marker="|", ms=8, mew=1.6, color=GEO,
                                             label="mean over corpora")])
    save(fig, "fig_effects")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 3: single changes at the two corners -- work ratio at recall 0.90 (change over corner), log scale
# ---------------------------------------------------------------------------------------------------------------
SINGLE_ROWS = [
    ("LIVF+PQ", "Training", "LIVF+PQ-SoftmaxCE", "softmax cross-entropy"),
    ("LIVF+PQ", "Training", "LIVF+PQ-Epochs60", "60 epochs (20)"),
    ("LIVF+PQ", "Partition", "LIVF+PQ-Capped", "capped list sizes"),
    ("LIVF+PQ", "Partition", "LIVF+PQ-AsTrained", "lists as trained"),
    ("LIVF+PQ", "Copies", "LIVF+PQ-Tau050", "τ = 0.5 (0.75)"),
    ("LIVF+PQ", "Copies", "LIVF+PQ-Tau090", "τ = 0.9 (0.75)"),
    ("LIVF+PQ", "Copies", "LIVF+PQ-RandomCopies", "random points, same budget"),
    ("LIVF+PQ", "Probe count", "LIVF+PQ-DistEntropy", "distance entropy"),
    ("LIVF+PQ", "Probe count", "LIVF+PQ-RankAlloc050", "rank-allocated probes"),
    ("LIVF+PQ", "Scoring", "LIVF+PQ-NoCascade", "full PQ scan"),
    ("Grid-K-near-cent-fix", "Copies", "Recipe-RandomCopies", "random points, same budget"),
    ("Grid-K-near-cent-fix", "Copies", "Recipe-C10", "10 % copied"),
    ("Grid-K-near-cent-fix", "Copies", "Recipe-C25", "25 % copied"),
    ("Grid-K-near-cent-fix", "Copies", "Recipe-C50", "50 % copied"),
    ("Grid-K-near-cent-fix", "Scoring", "Recipe-NoCascade", "full PQ scan"),
]


def fig_single():
    blocks = [("LIVF+PQ", "single changes at L-IVF"), ("Grid-K-near-cent-fix", "single changes at the geometric recipe")]
    lines = []  # (kind, text, corner, mid)
    for corner, title in blocks:
        lines.append(("hdr", title, corner, None))
        for c0, grp, mid, lab in SINGLE_ROWS:
            if c0 == corner:
                lines.append(("row", f"{grp.lower()}: {lab}", corner, mid))
    fig, ax = plt.subplots(figsize=(TW, 2.1))
    n = len(lines)
    for i, (kind, text, corner, mid) in enumerate(lines):
        y = n - 1 - i
        if kind == "hdr":
            ax.text(-0.01, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.2,
                    weight="bold", color=INK)
            ax.axhline(y - 0.5, color=GRID, lw=0.5)
            continue
        drew = False
        for ds in CORPORA:
            cc = A["single"].get(corner, {}).get(ds, {}).get(mid)
            if not cc or cc.get("WR90") is None:
                continue
            drew = True
            ws = [w for w in cc.get("WR90_seeds", []) if w]
            if len(ws) > 1:
                ax.plot([min(ws), max(ws)], [y, y], color=FAINT, lw=2.4, solid_capstyle="round", zorder=1)
            ax.plot([cc["WR90"]], [y], ls="none", marker=CMARK[ds], ms=3.6, mfc="white", mec=INK, mew=0.8, zorder=3)
        if not drew:
            ax.text(1.0, y, "  pending", ha="left", va="center", fontsize=5.6, color=MUTED, style="italic")
    rows_y = [n - 1 - i for i, l in enumerate(lines) if l[0] == "row"]
    ax.set_yticks(rows_y)
    ax.set_yticklabels([l[1] for l in lines if l[0] == "row"], fontsize=5.7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 3.2)
    ax.set_xticks([0.8, 0.9, 1, 1.25, 1.6, 2, 2.5, 3])
    ax.set_xticklabels(["0.8", "0.9", "1", "1.25", "1.6", "2", "2.5", "3"])
    ax.minorticks_off()
    ax.axvline(1, color=MUTED, lw=0.6)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("work at recall@10 = 0.90: changed index / corner (log; > 1 = the change costs work)")
    fig.subplots_adjust(top=0.95)
    corpus_legend(fig, y=0.955, extra=[Line2D([], [], color=FAINT, lw=2.4, label="range over seeds")])
    save(fig, "fig_single")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 4: recall vs total work per corpus (seed 0), recipe, L-IVF and the baselines
# ---------------------------------------------------------------------------------------------------------------
SERIES = [("Grid-K-near-cent-fix", "geometric recipe", P[0], "-", "o"), ("LIVF+PQ", "L-IVF", P[1], "-", "s"),
          ("IVFPQ+R", "IVF-PQ+R", P[2], "--", "^"), ("HNSW", "HNSW", P[3], "-.", "v"),
          ("LIRA", "LIRA", P[4], ":", "D"), ("BLISS", "BLISS", P[5], "--", "P"),
          ("NeuralLSH", "Neural LSH", P[6], ":", "X")]


def qps_envelope(pts):
    """Throughput envelope: keep a (recall, qps) point only if no point with higher recall is faster."""
    env, best = [], -1.0
    for r, t in sorted(pts, key=lambda p: (-p[0], -p[1])):
        if t > best:
            env.append((r, t))
            best = t
    return sorted(env)


def frontier(pts):
    """Lower-right envelope (best recall at each work) for display, like the analysis curves."""
    pts = sorted((w, r) for w, r, *_ in pts if w is not None)
    out, best = [], -1
    for w, r in pts:
        if r > best:
            out.append((w, r))
            best = r
    return out


def fig_curves():
    qps_path = RES / "data" / "qps.json"
    qps = json.loads(qps_path.read_text()) if qps_path.exists() else {}
    rows = 2 if qps else 1
    H = 2.4 if qps else 1.35
    fig, axes = plt.subplots(rows, 4, figsize=(TW * 1.1, H), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.24, "hspace": 0.78})
    fig.subplots_adjust(top=0.84 if qps else 0.80)
    allser = SERIES + [("IVFPQFS+R", "FastScan+R", "#8a919c", "--", "<"), ("ScaNN", "ScaNN", "#52514e", "-", ">")]
    # one mark style for both panels, so (a) and (b) read alike
    style = dict(lw=1.0, ms=2.8, mec="white", mew=0.3)
    front = ("Grid-K-near-cent-fix", "LIVF+PQ")
    for ax, ds in zip(axes[0], CORPORA):
        drew = False
        for mid, lab, col, ls, mk in SERIES:
            cur = A["curves"].get(ds, {}).get(mid, {})
            seed = "0" if "0" in cur else (sorted(cur)[0] if cur else None)
            if seed is None:
                continue
            f = frontier(cur[seed])
            if not f:
                continue
            drew = True
            ax.plot([p[0] for p in f], [p[1] for p in f], color=col, ls=ls, marker=mk,
                    zorder=3 if mid in front else 2, **style)
        if not drew:
            empty(ax)
    for ax, ds in zip(axes[1] if qps else [], CORPORA):
        drew = False
        for mid, lab, col, ls, mk in allser:
            pts = qps.get(ds, {}).get(mid)
            if not pts:
                continue
            drew = True
            pts = qps_envelope(pts)
            ax.plot([p[1] for p in pts], [p[0] for p in pts], color=col, ls=ls, marker=mk,
                    zorder=3 if mid in front else 2, **style)
        if not drew:
            empty(ax, "throughput run pending")
    for r in range(rows):
        for ax, ds in zip(axes[r], CORPORA):
            ax.set_xscale("log")
            ax.set_ylim(0.70, 1.0)
            ax.set_yticks([0.7, 0.8, 0.9, 1.0])
            ax.axhline(0.90, color=FAINT, lw=0.6, zorder=0)
            ax.grid(axis="both", color=GRID, lw=0.35)
            ax.set_title(CNAME[ds], fontsize=6.8, pad=2)
    labs = [(0, "total work per query: scan + routing + tables, full-distance equivalents (log)"),
            (1, "queries per second, batch 256, one process, idle machine (log)")][:rows]
    for r, lab in labs:
        y0 = axes[r][0].get_position().y0
        fig.text(0.5, y0 - 0.17 / H, lab, ha="center", va="top", fontsize=6.6)
    for r in range(rows):
        axes[r][0].set_ylabel("recall@10")
        if qps:
            axes[r][0].text(-0.42, 1.04, "ab"[r], transform=axes[r][0].transAxes, weight="bold", fontsize=7.5)
    ser = allser if qps else SERIES
    hs = [Line2D([], [], color=col, ls=ls, lw=1.0, marker=mk, ms=3.2, mec="white", mew=0.3, label=lab)
          for _, lab, col, ls, mk in ser]
    fig.legend(handles=hs, loc="lower center", ncol=(len(hs) + 1) // 2 if qps else len(hs), bbox_to_anchor=(0.5, 0.875),
               handlelength=2.0, handletextpad=0.35, columnspacing=1.1, fontsize=6.2)
    save(fig, "fig_curves")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 5: why -- (a) one decision at a time from L-IVF to the recipe; (b) lists never settle; (c) perfect router
# ---------------------------------------------------------------------------------------------------------------
STEPS = ["L-IVF", "k-means\nlists", "nearest\ncopies", "centroid\nrouting", "fixed count\n(recipe)"]


def fig_why():
    fig, axes = plt.subplots(1, 2, figsize=(TW, 1.3), gridspec_kw={"wspace": 0.42})
    # (a) reassignment trace
    ax = axes[0]
    tr = json.loads((RES / "data" / "train_traces.json").read_text())
    any_pt = False
    for key, t in tr.items():
        ds, mid, seed = key.split("|")
        if mid != "LIVF+PQ" or ds not in CORPORA:
            continue
        rr = t.get("reassign_rounds") or []
        if not rr:
            continue
        any_pt = True
        xs = [r["epoch"] for r in rr]
        ys = [100 * r["share_moved"] for r in rr]
        ax.plot(xs, ys, color=MUTED, lw=0.6, alpha=0.8, zorder=1)
        ax.plot(xs, ys, ls="none", marker=CMARK[ds], ms=3.0, mfc="white", mec=INK, mew=0.7, zorder=2)
    ax.set_xlabel("epoch of reassignment", fontsize=6.3)
    ax.set_ylabel("points moved (%)")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.35)
    ax.text(0.0, 1.03, "a", transform=ax.transAxes, weight="bold", fontsize=7)
    if not any_pt:
        empty(ax)
    # (b) perfect-router bound per partition, relative to the k-means bound
    ax = axes[1]
    path = RES / "data" / "oracle_bound.csv"
    if path.exists():
        rows = list(csv.DictReader(open(path)))
        labs = [("L-IVF lists (router, with copies)", "learned lists\n+ copies", LEARN),
                ("geometric recipe lists (k-means + spill)", "k-means lists\n+ copies", GEO)]
        for ds_i, ds in enumerate(CORPORA):
            base = [r for r in rows if r["dataset"] == ds and r["partition"] == "k-means lists (no copies)"]
            for j, (pl, short, col) in enumerate(labs):
                rr = [r for r in rows if r["dataset"] == ds and r["partition"] == pl]
                if rr and base:
                    v = float(rr[0]["oracle9_mean"]) / float(base[0]["oracle9_mean"])
                    ax.bar(ds_i + (j - 0.5) * 0.36, v, width=0.34, color=col, lw=0)
        ax.set_xticks(range(4))
        ax.set_xticklabels([CNAME[c].split("-")[0] for c in CORPORA], fontsize=5.6)
        ax.axhline(1, color=MUTED, lw=0.6)
        ax.set_ylabel("perfect-router postings / k-means'")
        ax.set_ylim(0, 8.6)
        hs = [Line2D([], [], ls="none", marker="s", ms=4, color=col, label=short.replace("\n", " "))
              for _, short, col in labs]
        ax.legend(handles=hs, loc="upper left", fontsize=5.2, handletextpad=0.2, borderaxespad=0.0, ncol=1, bbox_to_anchor=(0.0, 1.0))
        ax.grid(axis="y", color=GRID, lw=0.35)
    else:
        empty(ax, "bound pending")
    ax.text(0.0, 1.03, "b", transform=ax.transAxes, weight="bold", fontsize=7)
    corpus_legend(fig, y=1.0)
    save(fig, "fig_why")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 6: measured throughput (final-qps: one process, the machine to itself); empty until that campaign runs
# ---------------------------------------------------------------------------------------------------------------
QPS_SERIES = SERIES[:5] + [("IVFPQFS+R", "IVF-PQ FastScan+R", "#8a919c", "--", "<"), ("ScaNN", "ScaNN", P[5], "-", ">")]


def fig_qps():
    qps_path = RES / "data" / "qps.json"
    data = json.loads(qps_path.read_text()) if qps_path.exists() else {}
    fig, axes = plt.subplots(1, 4, figsize=(TW, 1.45), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, ds in zip(axes, CORPORA):
        drew = False
        for mid, lab, col, ls, mk in QPS_SERIES:
            pts = data.get(ds, {}).get(mid)
            if not pts:
                continue
            drew = True
            pts = qps_envelope(pts)
            ax.plot([p[1] for p in pts], [p[0] for p in pts], color=col, ls=ls, lw=1.0, marker=mk, ms=2.2)
        ax.set_xscale("log")
        ax.set_ylim(0.70, 1.0)
        ax.set_title(CNAME[ds], fontsize=6.8, pad=2)
        ax.grid(color=GRID, lw=0.35)
        if not drew:
            empty(ax, "final-qps pending")
    axes[0].set_ylabel("recall@10")
    fig.supxlabel("queries per second, batch 256, one process (log)", fontsize=6.8, y=-0.08)
    hs = [Line2D([], [], color=col, ls=ls, lw=1.0, marker=mk, ms=3, label=lab) for _, lab, col, ls, mk in QPS_SERIES]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, 0.99), handlelength=1.8,
               handletextpad=0.3, columnspacing=0.7, fontsize=5.8)
    save(fig, "fig_qps")


# ---------------------------------------------------------------------------------------------------------------
# Fig. 2b: the factorial itself -- work at recall 0.90 of all 24 cells, relative to the recipe, per corpus
# ---------------------------------------------------------------------------------------------------------------
def fig_grid():
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    rows = [("K", "cent"), ("K", "mlp"), ("L", "cent"), ("L", "mlp")]
    rlab = ["k-means\ncentroid", "k-means\nrouter", "learned\ncentroid", "learned\nrouter"]
    cols = [(c, n) for c in ("none", "near", "conf") for n in ("fix", "adapt")]
    cmap = LinearSegmentedColormap.from_list("div", [P[0], "#f2f2f0", P[1]])
    norm = LogNorm(vmin=0.5, vmax=2.0)
    fig, axes = plt.subplots(1, 4, figsize=(TW * 1.1, 1.55), gridspec_kw={"wspace": 0.03})
    for k, (ax, ds) in enumerate(zip(axes, CORPORA)):
        g = A["grid_work90"]
        ref = g.get(f"{ds}|K|near|cent|fix")
        for i, (pp, rr) in enumerate(rows):
            for j, (cc, nn) in enumerate(cols):
                v = g.get(f"{ds}|{pp}|{cc}|{rr}|{nn}")
                if v is None or ref is None:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor=GRID, lw=0.4, hatch="//////"))
                    continue
                rel = v / ref
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(norm(min(max(rel, 0.5), 2.0))), edgecolor="none", lw=0))
                txt = f"{rel:.2f}" if rel < 0.995 or rel > 1.005 else "1"
                ax.text(j + 0.5, i + 0.52, txt, ha="center", va="center", fontsize=4.7, color=INK)
        # outline the two corners
        for (i, j, col) in ((0, 2, INK), (3, 5, INK)):
            ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor=col, lw=1.3, zorder=5))
        ax.set_xlim(0, 6)
        ax.set_ylim(4, 0)
        ax.set_xticks([0.5 + j for j in range(6)])
        ax.set_xticklabels(["fix", "adapt"] * 3, fontsize=4.8, rotation=0)
        for j, lab in enumerate(["none", "nearest", "low-conf."]):
            ax.text(1 + 2 * j, -0.15, lab, ha="center", va="bottom", fontsize=4.6, color=MUTED)
        # no gaps between cells: hairlines inside a copy group, black dividers between groups and row halves
        for x in range(1, 6):
            ax.axvline(x, color=INK if x % 2 == 0 else "#00000040", lw=0.7 if x % 2 == 0 else 0.25, zorder=4)
        for y in range(1, 4):
            ax.axhline(y, color=INK if y == 2 else "#00000040", lw=0.7 if y == 2 else 0.25, zorder=4)
        ax.add_patch(Rectangle((0, 0), 6, 4, fill=False, edgecolor=INK, lw=0.7, zorder=4))
        ax.set_yticks([0.5 + i for i in range(4)])
        ax.set_yticklabels(rlab if k == 0 else [], fontsize=5.4, linespacing=0.95)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(CNAME[ds], fontsize=6.6, pad=11)
    missing = any(v is None for k, v in A["grid_work90"].items())
    note = "columns: copy policy and probe count; outlined: the geometric recipe and L-IVF" + ("; hatched: missing" if missing else "")
    fig.text(0.5, -0.04, note, ha="center", fontsize=5.5, color=MUTED)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.014, pad=0.008, ticks=[0.5, 0.7, 1, 1.4, 2])
    cb.ax.minorticks_off()
    cb.ax.set_yticks([0.5, 0.7, 1, 1.4, 2])
    cb.ax.set_yticklabels(["0.5", "0.7", "1", "1.4", "2"], fontsize=5)
    cb.outline.set_visible(False)
    cb.set_label("work at recall 0.90 / recipe's", fontsize=5.4)
    save(fig, "fig_grid")


# ---------------------------------------------------------------------------------------------------------------
# Fig. cost: where the time goes -- partition setup, router training, index build, 10^4 queries at recall 0.90
# ---------------------------------------------------------------------------------------------------------------
COST_ROWS = [("Grid-K-near-cent-fix", "recipe"), ("LIVF+PQ", "L-IVF"), ("IVFPQ+R", "IVF-PQ+R"), ("ScaNN", "ScaNN"),
             ("HNSW", "HNSW"), ("BLISS", "BLISS"), ("LIRA", "LIRA"), ("NeuralLSH", "Neural LSH")]
SEG = [("setup", "partition setup", "#9aa3ad"), ("train", "router training", P[1]), ("build", "index build", P[0]),
       ("query", "10$^4$ queries at recall 0.90", P[2])]


def cost_of(rows, ds, mid):
    import statistics as st
    rs = [r for r in rows if r["dataset"] == ds and r["method_id"] == mid]
    if not rs:
        return None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "None") else 0.0  # noqa: E731
    seeds = sorted({r["seed"] for r in rs})
    out = []
    for sd in seeds:
        rr = [r for r in rs if r["seed"] == sd]
        r0 = rr[0]
        setup = f(r0, "initialization_s") + f(r0, "build_train_s")
        train = 0.0 if mid == "Grid-K-near-cent-fix" else f(r0, "router_train_s")
        build = f(r0, "index_build_compute_s") + f(r0, "build_add_s")
        if mid == "LIRA":
            setup, train, build = 0.0, 0.0, f(r0, "build_total_s")
        ok = [r for r in rr if r.get("recall_at_10") and float(r["recall_at_10"]) >= 0.90 and r.get("qps_batch_256") not in (None, "", "None")]
        q = min((1e4 / float(r["qps_batch_256"]) for r in ok), default=None)
        out.append((setup, train, build, q))
    mean = lambda i: st.mean([o[i] for o in out if o[i] is not None]) if any(o[i] is not None for o in out) else None  # noqa: E731
    return {"setup": mean(0), "train": mean(1), "build": mean(2), "query": mean(3)}


def fig_cost():
    rows = list(csv.DictReader(open(RES / "data" / "final" / "exports" / "rows.csv")))
    fig, axes = plt.subplots(1, 4, figsize=(TW, 1.26), sharey=True, gridspec_kw={"wspace": 0.2})
    XMAX = 2400
    for ax, ds in zip(axes, CORPORA):
        for i, (mid, lab) in enumerate(COST_ROWS):
            y = len(COST_ROWS) - 1 - i
            c = cost_of(rows, ds, mid)
            if not c:
                ax.text(10, y, "pending", va="center", fontsize=5, color=MUTED, style="italic")
                continue
            x0 = 0.0
            for key, _, col in SEG:
                v = c.get(key)
                if v is None:
                    continue
                ax.barh(y, min(v, max(XMAX - x0, 0)), left=x0, height=0.62, color=col, lw=0)
                x0 += v
            if x0 > XMAX:
                ax.text(XMAX * 0.98, y, f"{x0 / 3600:.1f} h →", ha="right", va="center", fontsize=5, color="white",
                        weight="bold")
        ax.set_xlim(0, XMAX)
        ax.set_xticks([0, 1000, 2000])
        ax.set_xticklabels(["0", "1k", "2k"])
        ax.set_title(CNAME[ds], fontsize=6.6, pad=2)
        ax.grid(axis="x", color=GRID, lw=0.35)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(COST_ROWS)))
    axes[0].set_yticklabels([l for _, l in COST_ROWS][::-1], fontsize=5.8)
    fig.text(0.5, -0.11, "seconds (wall clock, seed mean; bars beyond 2400 s are cut and labelled with their total)",
             ha="center", fontsize=6.0)
    hs = [plt.Rectangle((0, 0), 1, 1, color=col, label=lab) for _, lab, col in SEG]
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.98), handlelength=1.1,
               handletextpad=0.35, columnspacing=1.0, fontsize=6.0)
    save(fig, "fig_cost")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_methods()
    fig_effects()
    fig_grid()
    fig_single()
    fig_curves()
    fig_why()
    fig_cost()
