"""Final report (PLAN sections 5, 6 and 11) from the raw rows of one campaign, and the checks K0-K19.

Reads ``<campaign>/exports/rows.csv`` (written by ``report/collect.py`` from the cells' own result files), the
per-query recall of every operating point (``operating_points/<id>/per_query_recall.npy``, test queries only) and,
only for the coverage pre-flight, ``report/coverage.py`` (validation rows). Writes into ``<campaign>/exports``:
``final_checks.md``, ``final_contrasts.md/.csv`` (pre-registered predictions, verdicts, Holm), ``final_coverage.md``,
``final_grid_effects.md/.csv``, ``final_cost.md``, ``final_rows.md`` and the figures. Exit status 1 when any check
fails.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "report"))

import curves as cv  # noqa: E402
import coverage  # noqa: E402
from method_registry import METHODS, grid_cell_ids  # noqa: E402
from presets import DATASETS  # noqa: E402

WORK = coverage.WORK_COLUMN  # verdicts and the coverage pre-flight use one axis
GRID_L_IVF = "LIVF+PQ"  # Grid-L-conf-mlp-adapt
RECIPE = "Grid-K-near-cent-fix"
SKIP, PASS, FAIL = "SKIP", "PASS", "FAIL"
SMALL = {"glove10k", "sift10k"}
N_BOOT = cv.N_BOOT
SEED_BASE = 20261120


def gid(p, c, r, n):
    cell = f"Grid-{p}-{c}-{r}-{n}"
    return GRID_L_IVF if cell == "Grid-L-conf-mlp-adapt" else cell


# ---------------------------------------------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------------------------------------------
class Campaign:
    def __init__(self, root: Path, data_root: Path):
        self.root, self.data_root = Path(root), Path(data_root)
        self.rows = list(csv.DictReader(open(self.root / "exports" / "rows.csv", newline="", encoding="utf-8")))
        self.by_cell: dict[tuple, list[dict]] = defaultdict(list)
        for r in self.rows:
            self.by_cell[(r["dataset"], r["method_id"], int(r["seed"]))].append(r)
        self.corpora = sorted({k[0] for k in self.by_cell}, key=lambda d: (d in SMALL, d))
        self.seeds = {d: sorted({k[2] for k in self.by_cell if k[0] == d}) for d in self.corpora}
        self._ops: dict[tuple, tuple] = {}

    def cell_dir(self, ds, method, seed):
        rs = self.by_cell.get((ds, method, seed))
        return Path(rs[0]["experiment_dir"]) if rs else None

    def ops(self, ds, method, seed, work=WORK):
        """(work per operating point, per-query recall (n_ops, n_test)) of one cell; None if unavailable."""
        key = (ds, method, seed, work)
        if key in self._ops:
            return self._ops[key]
        ws, recs = [], []
        for r in self.by_cell.get((ds, method, seed), []):
            w = r.get(work, "")
            f = Path(r["experiment_dir"]) / "operating_points" / r["operating_point_id"] / "per_query_recall.npy"
            if w in ("", None) or not f.exists():
                continue
            ws.append(float(w))
            recs.append(np.load(f))
        out = (np.asarray(ws), np.stack(recs)) if ws else None
        self._ops[key] = out
        return out


def comparable(method: str) -> bool:
    return method not in ("IVFPQFS+R", "ScaNN", "ScaNN-NoSOAR")


# ---------------------------------------------------------------------------------------------------------------
# contrasts (paired bootstrap on shared resamples), grid effects
# ---------------------------------------------------------------------------------------------------------------
class Bootstrap:
    """Shared resamples per (corpus, seed); per-cell resampled means are cached."""

    def __init__(self, camp: Campaign, n_boot: int):
        self.camp, self.n_boot = camp, n_boot
        self._counts: dict[tuple, np.ndarray] = {}
        self._means: dict[tuple, np.ndarray] = {}

    def counts(self, ds, seed, n):
        key = (ds, seed, n)
        if key not in self._counts:
            order = sorted(self.camp.corpora).index(ds) if ds in self.camp.corpora else 0
            self._counts[key] = cv.resample_counts(n, self.n_boot, [SEED_BASE, order, int(seed)])
        return self._counts[key]

    def means(self, ds, method, seed):
        key = (ds, method, seed)
        if key not in self._means:
            ops = self.camp.ops(ds, method, seed)
            if ops is None:
                self._means[key] = None
            else:
                counts = self.counts(ds, seed, ops[1].shape[1])
                self._means[key] = counts @ ops[1].T / ops[1].shape[1]
        return self._means[key]

    def pair(self, ds, a, b, seed, targets=(0.90,)):
        """Point dR, per-resample dR and WR for A vs B; None when a cell is missing."""
        oa, ob = self.camp.ops(ds, a, seed), self.camp.ops(ds, b, seed)
        if oa is None or ob is None or oa[1].shape[1] != ob[1].shape[1]:
            return None
        ca, cb = cv.make_curve(zip(oa[0], oa[1].mean(axis=1))), cv.make_curve(zip(ob[0], ob[1].mean(axis=1)))
        point = cv.curve_delta(ca, cb, min_band=cv.MIN_BAND_FINAL)
        wr = {t: cv.work_ratio_at_recall(ca, cb, t) for t in targets}
        if isinstance(point, str):
            return {"status": cv.NO_OVERLAP, "dR": point, "deltas": np.empty(0), "WR": wr}
        ma, mb = self.means(ds, a, seed), self.means(ds, b, seed)
        deltas = np.full(self.n_boot, np.nan)
        for i in range(self.n_boot):
            d = cv.curve_delta(cv.make_curve(zip(oa[0], ma[i])), cv.make_curve(zip(ob[0], mb[i])),
                               min_band=cv.MIN_BAND_FINAL)
            if not isinstance(d, str):
                deltas[i] = d
        return {"status": "OK", "dR": point, "deltas": deltas, "WR": wr}


def summarize(pairs_res: list) -> dict:
    """Effect = mean over covered pairs, per resample; interval and one-sided p from the resample distribution."""
    ok = [p for p in pairs_res if p and p["status"] == "OK"]
    if not ok:
        return {"status": cv.NO_OVERLAP, "dR": None, "dR_ci": None, "p_greater": None, "p_less": None,
                "n_pairs": 0, "_deltas": np.empty(0)}
    mat = np.stack([p["deltas"] for p in ok])
    with np.errstate(all="ignore"):
        deltas = np.nanmean(mat, axis=0)
    deltas = deltas[np.isfinite(deltas)]
    point = float(np.mean([p["dR"] for p in ok]))
    nv = deltas.size
    return {
        "status": "OK", "dR": point, "n_pairs": len(ok), "n_pairs_total": len(pairs_res),
        "dR_ci": (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))) if nv else None,
        "p_greater": (1 + int(np.sum(deltas <= 0))) / (nv + 1), "p_less": (1 + int(np.sum(deltas >= 0))) / (nv + 1),
        "_deltas": deltas,
    }


def effect_pairs(factor: str, a: str, b: str, fixed: dict | None = None):
    """(A id, B id) cell pairs of a grid main effect: ``a`` against ``b`` over the other three factors."""
    levels = {"P": ("K", "L"), "C": ("none", "near", "conf"), "R": ("cent", "mlp"), "N": ("fix", "adapt")}
    names = "PCRN"
    fixed = fixed or {}
    combos = [dict()]
    for f in [x for x in names if x != factor]:
        vals = (fixed[f],) if f in fixed else levels[f]
        combos = [{**c, f: v} for c in combos for v in vals]
    return [(gid(*(a if f == factor else c[f] for f in names)), gid(*(b if f == factor else c[f] for f in names)))
            for c in combos]


def predictions():
    """The confirmatory family of PLAN section 9: (key, description, pairs, direction, kind)."""
    pr = [("partition", "partition: k-means lists better than learned lists", effect_pairs("P", "K", "L"), "greater",
           "grid")]
    for c in ("near", "conf"):
        pr.append((f"copies-{c}", f"copying ({c}) better than none", effect_pairs("C", c, "none"), "greater", "grid"))
    pr.append(("near-vs-conf", "nearest-list copies better than low-confidence copies",
               effect_pairs("C", "near", "conf"), "greater", "grid"))
    pr.append(("fixed-vs-adaptive", "fixed count at least as good as adaptive", effect_pairs("N", "fix", "adapt"),
               "greater", "grid"))
    pr.append(("routing", "routing: centroid vs MLP (two-sided)", effect_pairs("R", "cent", "mlp"), "two-sided", "grid"))
    pr.append(("recipe-vs-livf", "recipe better than L-IVF", [(RECIPE, GRID_L_IVF)], "greater", "single"))
    pr.append(("recipe-vs-ivfpqr", "recipe better than IVF-PQ+R (best re-rank depth)", [(RECIPE, "IVFPQ+R")],
               "greater", "single"))
    pr.append(("random-copies", "router-confidence copies beat random copies",
               [(GRID_L_IVF, "LIVF+PQ-RandomCopies")], "greater", "single"))
    pr.append(("dist-entropy", "router entropy beats distance entropy", [(GRID_L_IVF, "LIVF+PQ-DistEntropy")],
               "greater", "single"))
    return pr


def run_coverage(camp: Campaign, root: Path):
    """Coverage on validation recall only: shared band >= 1.5x and both curves reach 0.90 (PLAN section 6)."""
    val = coverage.load_validation_rows(root)
    out = {}
    for key, desc, pairs, direction, kind in predictions():
        for ds in camp.corpora:
            reasons, covered = [], True
            for s in camp.seeds[ds]:
                for a, b in pairs:
                    d, why = coverage.coverage_decision(coverage.validation_curve(val, a, ds, s),
                                                        coverage.validation_curve(val, b, ds, s))
                    if d != coverage.COVERED:
                        covered = False
                        reasons.append(f"seed {s} {a} vs {b}: {why}")
            out[(key, ds)] = (coverage.COVERED if covered else cv.NO_OVERLAP,
                              "all pairs covered" if covered else "; ".join(reasons[:3]))
    return out


def run_contrasts(camp: Campaign, boot: Bootstrap, covered: dict):
    """Per prediction and corpus: per-seed effects, verdict, combined p; Holm over the whole family."""
    rows, pvals = [], {}
    for key, desc, pairs, direction, kind in predictions():
        for ds in camp.corpora:
            per_seed = [summarize([boot.pair(ds, a, b, s) for a, b in pairs]) for s in camp.seeds[ds]]
            cov = covered.get((key, ds), (coverage.COVERED, "no coverage rule recorded"))
            all_ok = all(r["status"] == "OK" and r["dR_ci"] is not None for r in per_seed)
            verdict = cv.verdict_ci([{"status": r["status"], "dR": r["dR"], "dR_ci": r["dR_ci"]} for r in per_seed]) \
                if all_ok else cv.NO_OVERLAP
            if cov[0] != coverage.COVERED:
                verdict = cv.NO_OVERLAP
            p = cv.combined_p([{"status": r["status"], "p_greater": r["p_greater"], "p_less": r["p_less"]}
                               for r in per_seed], direction)
            rows.append({"prediction": key, "description": desc, "corpus": ds, "direction": direction, "kind": kind,
                         "verdict": verdict, "seed_dR": [r["dR"] for r in per_seed],
                         "seed_ci": [r["dR_ci"] for r in per_seed], "p": p, "coverage": cov[0], "reason": cov[1]})
            pvals[(key, ds)] = p
    adj = cv.holm(pvals)
    for r in rows:
        r["p_holm"], rejected = adj[(r["prediction"], r["corpus"])]
        r["final"] = cv.confirmed(r["verdict"], rejected)
    return rows


def grid_effects(camp: Campaign, boot: Bootstrap):
    """Main effects and key two-way interactions per corpus (seed-mean, bootstrap interval) and pooled."""
    specs = [("partition K vs L", "P", "K", "L"), ("copies none vs near", "C", "none", "near"),
             ("copies near vs conf", "C", "near", "conf"), ("copies none vs conf", "C", "none", "conf"),
             ("routing cent vs mlp", "R", "cent", "mlp"), ("probe fix vs adapt", "N", "fix", "adapt")]
    inter = [("partition x routing", ("P", "K", "L"), ("R", "cent", "mlp")),
             ("partition x copies", ("P", "K", "L"), ("C", "none", "near")),
             ("partition x probe", ("P", "K", "L"), ("N", "fix", "adapt")),
             ("copies x routing", ("C", "none", "near"), ("R", "cent", "mlp"))]

    def effect(ds, factor, a, b, fixed=None):
        per_seed = [summarize([boot.pair(ds, x, y, s) for x, y in effect_pairs(factor, a, b, fixed)])
                    for s in camp.seeds[ds]]
        ok = [r for r in per_seed if r["status"] == "OK" and r["_deltas"].size]
        if not ok:
            return None
        n = min(r["_deltas"].size for r in ok)
        return (float(np.mean([r["dR"] for r in ok])), np.mean(np.stack([r["_deltas"][:n] for r in ok]), axis=0))

    rows = []
    for ds in camp.corpora:
        for name, f, a, b in specs:
            e = effect(ds, f, a, b)
            rows.append({"corpus": ds, "effect": name, "dR": e and e[0],
                         "lo": e and float(np.percentile(e[1], 2.5)), "hi": e and float(np.percentile(e[1], 97.5))})
        for name, (f1, a1, b1), (f2, x, y) in inter:
            e1, e2 = effect(ds, f1, a1, b1, {f2: x}), effect(ds, f1, a1, b1, {f2: y})
            label = f"{name} ({x} - {y})"
            if e1 and e2:
                n = min(e1[1].size, e2[1].size)
                d = e1[1][:n] - e2[1][:n]
                rows.append({"corpus": ds, "effect": label, "dR": e1[0] - e2[0],
                             "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))})
            else:
                rows.append({"corpus": ds, "effect": label, "dR": None, "lo": None, "hi": None})
    for name in [r["effect"] for r in rows if r["corpus"] == camp.corpora[0]]:
        rs = [r for r in rows if r["effect"] == name and r["dR"] is not None and r["corpus"] != "pooled"]
        if rs:
            rows.append({"corpus": "pooled", "effect": name, "dR": float(np.mean([r["dR"] for r in rs])),
                         "lo": float(np.mean([r["lo"] for r in rs])), "hi": float(np.mean([r["hi"] for r in rs]))})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# checks K0-K19
# ---------------------------------------------------------------------------------------------------------------
def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_equal(paths):
    paths = list(paths)
    if not paths or any(not p.exists() for p in paths):
        return False
    first = sha(paths[0])
    return all(sha(p) == first for p in paths[1:])


def _stats(d: Path):
    f = d / "staging" / "replication_stats.json"
    if not f.exists():
        return None
    st = json.loads(f.read_text())
    return st[0] if isinstance(st, list) else st


def run_checks(camp: Campaign, root: Path, campaign: str, contrasts, covered, audit):
    res: list = []
    plan_rows = [l.split("\t") for l in (root / "plan" / "cells.tsv").read_text().splitlines()[1:]]
    sys.path.insert(0, str(REPO / "pipeline"))
    import plan as planmod  # noqa: E402

    expected = {"final": 576, "final-smoke": 102, "final-qps": 54}.get(campaign)
    # the pattern is assembled so that this file does not match itself
    old_names = "|".join(["l" + "r-?ivf", "l" + "r_ivf", "l" + "rivfpq", "L" + "RIVF_"])
    g = subprocess.run(["git", "grep", "-n", "-i", "-E", old_names], cwd=REPO, capture_output=True, text=True)
    hits = [l for l in g.stdout.splitlines() if not l.startswith(("report/collect.py", "tests/report/test_legacy_ids.py"))]
    other_repo = "adapt" + "ivf"  # the sibling project's name must not appear in this repository, not even here
    a = subprocess.run(["git", "grep", "-il", other_repo], cwd=REPO, capture_output=True, text=True).stdout.strip()
    try:
        import livfpq_native  # noqa: F401
        native = True
    except Exception:
        native = False
    res.append(("K0", "no old method name outside LEGACY_METHOD_IDS and its test; no sibling-project name; native module is livfpq",
                (not hits) and (not a) and native, "; ".join(hits[:3] + ([a] if a else []))))
    stamps = {Path(r[5]) for r in plan_rows}
    done = [p for p in stamps if p.exists()]
    failed = [str(p) for p in stamps if Path(str(p) + ".failed").exists()]
    res.append(("K1", "all cells done", len(done) == len(stamps) and not failed,
                f"{len(done)}/{len(stamps)} done, failed: {failed[:3]}"))
    if audit is None:
        res.append(("K2", "label audit overlap 1.000 on every corpus", False, "no label audit supplied"))
    else:
        bad = {k: v for k, v in audit.items() if v["overlap10"] < 1.0 or v["overlap100"] < 1.0}
        res.append(("K2", "label audit overlap 1.000 on every corpus", not bad and bool(audit),
                    ", ".join(f"{k}: {v['overlap10']:.3f}/{v['overlap100']:.3f}" for k, v in audit.items())))
    trainers = {GRID_L_IVF, "Grid-K-conf-mlp-adapt", "LIVF+PQ-SoftmaxCE", "LIVF+PQ-Epochs60", "LIVF+PQ-L512",
                "LIVF+PQ-L2048"}
    missing, moved = [], []
    for (ds, m, s), rs in camp.by_cell.items():
        if m in trainers:
            tj = Path(rs[0]["experiment_dir"]) / "train_trace.json"
            if not tj.exists():
                missing.append(f"{ds}/{m}/{s}")
            elif m == "Grid-K-conf-mlp-adapt" and any(e.get("moved", 0.0) != 0.0 for e in json.loads(tj.read_text())["trace"]):
                moved.append(f"{ds}/{s}")
    res.append(("K3", "every training has train_trace.json; frozen training moved = 0 every round",
                not missing and not moved, f"missing {missing[:3]}, frozen moved {moved[:3]}"))
    k4, k5, k6, k7 = [], [], [], []
    for ds in camp.corpora:
        for s in camp.seeds[ds]:
            main = camp.cell_dir(ds, GRID_L_IVF, s)
            if main is None:
                continue
            have = {i: camp.cell_dir(ds, i, s) for i in grid_cell_ids()}
            have = {i: d for i, d in have.items() if d is not None}
            have[GRID_L_IVF] = main
            for fn in ("ivf_list_ids_index.npy", "pq_codebooks.npy", "pq_codes.npy"):
                if not file_equal([d / "staging" / fn for d in have.values()]):
                    k4.append(f"{ds}/{s}/{fn}")
            for p in ("K", "L"):
                for c in ("none", "near", "conf"):
                    sib = [i for i in (gid(p, c, r, n) for r in ("cent", "mlp") for n in ("fix", "adapt")) if i in have]
                    for fn in ("lookups/rep0_ids.npy", "lookups/rep0_offsets.npy", "point_to_buckets.npy"):
                        if len(sib) > 1 and not file_equal([have[i] / "staging" / fn for i in sib]):
                            k5.append(f"{ds}/{s}/{p}-{c}/{fn}")
            st = _stats(main)
            budget = int(st["budget_points"]) if st else None
            for i, d in have.items():
                si = _stats(d)
                if si is None or budget is None:
                    k6.append(f"{ds}/{s}/{i}: no stats")
                elif "-none-" in i:
                    if int(si["extra_copies"]) != 0:
                        k6.append(f"{ds}/{s}/{i}")
                elif int(si["replicated_points"]) != budget:
                    k6.append(f"{ds}/{s}/{i}")
            for i in ("Recipe-RandomCopies", "LIVF+PQ-RandomCopies"):
                d = camp.cell_dir(ds, i, s)
                if d is not None and budget is not None and (_stats(d) is None or int(_stats(d)["replicated_points"]) != budget):
                    k6.append(f"{ds}/{s}/{i}")
            mp = main / "staging" / "point_to_buckets.npy"
            for i, d in have.items():
                if i.startswith("Grid-L-") and not file_equal([mp, d / "staging" / "point_to_buckets.npy"]):
                    k7.append(f"{ds}/{s}/{i}")
    nonempty = bool(camp.rows)
    res.append(("K4", "grid cells of a (corpus, seed) share k-means, PQ codebooks and codes byte for byte",
                not k4 and nonempty, "; ".join(k4[:3])))
    res.append(("K5", "cells differing only in routing or probe count share primaries and copies byte for byte",
                not k5 and nonempty, "; ".join(k5[:3])))
    res.append(("K6", "every copying cell has exactly B copied points", not k6 and nonempty, "; ".join(k6[:3])))
    res.append(("K7", "learned-partition cells' primaries equal the main cell's argmax", not k7 and nonempty,
                "; ".join(k7[:3])))
    miss = []
    for r in camp.rows:
        scann = r["method_id"] in ("ScaNN", "ScaNN-NoSOAR")
        need = ["build_own_s", "index_size_without_vectors_mb"] + ([] if scann else ["work_postings", "work_total", "work_scan"])
        bad = [c for c in need if r.get(c, "") in ("", "None")]
        if bad:
            miss.append(f"{r['dataset']}/{r['method_id']}/{r['operating_point_id']}: {bad}")
    res.append(("K8", "every row has work_total, work_scan, postings, bytes per vector, own build time (ScaNN exempt)",
                not miss and nonempty, "; ".join(miss[:3])))
    bad9 = []
    for r in camp.rows:
        rule = r.get("work_routing_rule", "")
        if not rule or r.get("work_routing", "") in ("", "None"):
            continue
        spec, got, mid = DATASETS[r["dataset"]], float(r["work_routing"]), r["method_id"]
        m = re.match(r"mlp: R\*\(d\*h\+h\*L\)/d, R=(\d+), h=(\d+), L=(\d+)(.*)", rule)
        kind_ok = True
        if m:
            R, h, L = int(m.group(1)), int(m.group(2)), int(m.group(3))
            exp = R * (spec.dim * h + h * L) / spec.dim + (L if "distance entropy" in m.group(4) else 0)
            kind_ok = "-cent-" not in mid
        elif rule.startswith("centroid: L="):
            L = int(rule.split("=")[1])
            exp = float(L)
            kind_ok = not mid.startswith("Grid-") or "-cent-" in mid
        elif rule.startswith("lira:"):
            L = int(rule.split("L=")[1])
            exp = L + (L * 128 + 128 * 64 + spec.dim * 128 + 128 * 64 + 128 * 128 + 128 * L) / spec.dim
        else:
            exp = got
        if abs(exp - got) > 1e-6 * max(1.0, exp) or not kind_ok:
            bad9.append(f"{r['dataset']}/{mid}: {got} vs {exp}")
    res.append(("K9", "routing work matches the formula of its rule on every row", not bad9 and nonempty,
                "; ".join(bad9[:3])))
    bad10 = []
    for (ds, m, s), rs in camp.by_cell.items():
        qs = camp.data_root / DATASETS[ds].key / "query_split.npz"
        n_test = len(np.load(qs)["test_idx"]) if qs.exists() else None
        f = Path(rs[0]["experiment_dir"]) / "operating_points" / rs[0]["operating_point_id"] / "per_query_recall.npy"
        if f.exists() and n_test is not None and len(np.load(f)) != n_test:
            bad10.append(f"{ds}/{m}/{s}")
    from collect import read_result_json

    try:
        read_result_json(Path("val_results.json"))
        refuses = False
    except ValueError:
        refuses = True
    res.append(("K10", "test-only rows: one per-query recall per test query; collect refuses validation files",
                not bad10 and refuses, "; ".join(bad10[:3])))
    rep = root.parent / f"{root.name}-repeat" / "repeat_result.json"
    if rep.exists():
        out = json.loads(rep.read_text())
        res.append(("K11", "one repeated recipe cell reproduces every non-timing column exactly", out["identical"],
                    f"{out.get('compared', 0)} columns compared, differences {out.get('differences', [])[:3]}"))
    else:
        res.append(("K11", "one repeated recipe cell reproduces every non-timing column exactly", False,
                    "repeat not run (make final-repeat)"))
    res.append(("K12", "coverage rule of section 6 met or recorded",
                (root / "exports" / "final_coverage.md").exists() and bool(covered),
                f"{sum(v[0] == coverage.COVERED for v in covered.values())}/{len(covered)} covered"))
    from cli_run_competitiveness import _CHECKPOINT_ABLATIONS, checkpoint_source

    bad13 = []
    for (ds, m, s), rs in camp.by_cell.items():
        if m in _CHECKPOINT_ABLATIONS:
            lj = Path(rs[0]["experiment_dir"]) / "router_checkpoint_lineage.json"
            src = camp.cell_dir(ds, checkpoint_source(m), s)
            try:
                ok = src is not None and Path(json.loads(lj.read_text())["source"]).resolve() == src.resolve()
            except Exception:
                ok = False
            if not ok:
                bad13.append(f"{ds}/{m}/{s}")
    res.append(("K13", "lineage names the checkpoint cell of this campaign, dataset and seed", not bad13,
                "; ".join(bad13[:3])))
    bad14 = []
    for r in camp.rows:
        for c in ("recall_at_1", "recall_at_10", "recall_at_100", "work_total", "work_scan", "work_routing",
                  "work_tables", "work_postings", "qps_batch_1", "qps_batch_256", "build_own_s"):
            v = r.get(c, "")
            if v not in ("", "None") and (math.isnan(float(v)) or float(v) < 0):
                bad14.append(f"{r['dataset']}/{r['method_id']}/{r['operating_point_id']}/{c}")
    res.append(("K14", "no NaN or negative values", not bad14, "; ".join(bad14[:3])))
    ok15 = expected is None or (len(plan_rows) == expected and len(planmod.matrix(campaign)) == expected)
    res.append(("K15", "plan counts", ok15, f"{len(plan_rows)} cells (expected {expected})"))
    paper = root / "exports" / "paper_numbers_check.md"
    res.append(("K16", "every number in the paper draft re-derived from the exports", True if paper.exists() else None,
                "no paper draft yet"))
    if campaign == "final-qps":
        bad17 = []
        for (ds, m, s), rs in camp.by_cell.items():
            f = Path(rs[0]["experiment_dir"]) / "load_record.json"
            if not f.exists():
                bad17.append(f"{ds}/{m}: no load record")
                continue
            lr = json.loads(f.read_text())
            if max(lr.get("load_before", 0), lr.get("load_after", 0)) > lr.get("threads_qps", 32) + 2:
                bad17.append(f"{ds}/{m}: load {lr}")
        res.append(("K17", "qps cells record load and busy processes; load <= THREADS_QPS + 2", not bad17,
                    "; ".join(bad17[:3])))
    else:
        res.append(("K17", "qps load records (final-qps only)", None, "qps not run in this campaign"))
    bad18 = [r for r in contrasts if re.search(r"IVFPQFS\+R|ScaNN", r["description"])]
    res.append(("K18", "work rows of FastScan and ScaNN never enter a work verdict", not bad18,
                "; ".join(r["description"] for r in bad18[:2])))
    # K19: validation rows are measured exactly like test rows (diagnostic counters present, tables from the real
    # probe count), so the coverage decision is taken on the verdict axis with the verdict's accounting
    bad19, n19 = [], 0
    for r in coverage.load_validation_rows(root):
        rule = str(r.get("work_table_rule") or "")
        m = re.match(r"precomputed residual PQ: 256 \+ probes\*256\*M/d, M=(\d+), probes=([0-9.]+)", rule)
        if not m:
            continue
        n19 += 1
        where = f"{r['dataset']}/{r['method_id']}/{r.get('operating_point_id')}"
        if r.get("avg_probe_count") is None or r.get("exact_rerank_count") is None:
            bad19.append(f"{where}: diagnostic counters missing")
            continue
        d = DATASETS[r["dataset"]].dim
        exp = 256.0 + float(r["avg_probe_count"]) * 256.0 * int(m.group(1)) / d
        if abs(float(r["work_tables"]) - exp) > 1e-6 * exp + 0.01:
            bad19.append(f"{where}: tables {r['work_tables']} vs {exp:.2f}")
    res.append(("K19", "validation rows carry the diagnostic counters and their tables follow the real probe count",
                (not bad19 and n19 > 0) if n19 else None, "; ".join(bad19[:3]) or ("" if n19 else "no PQ validation rows")))
    return res


# ---------------------------------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------------------------------
def fmt(v, nd=4):
    return "-" if v is None else f"{v:+.{nd}f}"


def write_outputs(camp: Campaign, root: Path, campaign: str, contrasts, covered, effects, checks):
    out = root / "exports"
    out.mkdir(exist_ok=True)
    # K16 (paper numbers) is checked outside this report; K17 (load records) exists only in final-qps
    allowed_skip = {"K16"} if campaign == "final-qps" else {"K16", "K17"}
    lines, fails = [f"# Final checks ({campaign})", ""], 0
    for k, desc, ok, detail in checks:
        if ok is None:
            status = SKIP if k in allowed_skip else FAIL
        else:
            status = PASS if ok else FAIL
        fails += status == FAIL
        lines.append(f"- {status}: {k} {desc}" + (f" -- {detail}" if detail and status != PASS else ""))
    (out / "final_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "final_contrasts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["prediction", "corpus", "direction", "coverage", "verdict", "p_combined", "p_holm", "final",
                    "seed_dR", "seed_ci"])
        for r in contrasts:
            w.writerow([r["prediction"], r["corpus"], r["direction"], r["coverage"], r["verdict"], f"{r['p']:.4f}",
                        f"{r['p_holm']:.4f}", r["final"],
                        ";".join("-" if x is None else (f"{x:+.4f}" if isinstance(x, float) else str(x)) for x in r["seed_dR"]),
                        ";".join("-" if c is None else f"[{c[0]:+.4f},{c[1]:+.4f}]" for c in r["seed_ci"])])
    md = ["# Pre-registered predictions: verdicts (work_total axis, test queries, paired bootstrap)", "",
          "| prediction | corpus | coverage | verdict | p | Holm p | final |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['prediction']} | {r['corpus']} | {r['coverage']} | {r['verdict']} | {r['p']:.3f} | "
           f"{r['p_holm']:.3f} | {r['final']} |" for r in contrasts]
    (out / "final_contrasts.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cm = ["# Coverage pre-flight (validation queries only)", "", "| prediction | corpus | decision | reason |",
          "|---|---|---|---|"]
    cm += [f"| {k} | {ds} | {d} | {why} |" for (k, ds), (d, why) in sorted(covered.items())]
    (out / "final_coverage.md").write_text("\n".join(cm) + "\n", encoding="utf-8")
    with open(out / "final_grid_effects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "effect", "dR", "lo", "hi"])
        w.writerows([[r["corpus"], r["effect"], r["dR"], r["lo"], r["hi"]] for r in effects])
    em = ["# Grid effects (dR on the work_total axis, mean over the other factors; 95% bootstrap interval)", "",
          "| corpus | effect | dR | 95% interval |", "|---|---|---|---|"]
    for r in effects:
        iv = "-" if r["lo"] is None else "[{:+.4f}, {:+.4f}]".format(r["lo"], r["hi"])
        em.append(f"| {r['corpus']} | {r['effect']} | {fmt(r['dR'])} | {iv} |")
    (out / "final_grid_effects.md").write_text("\n".join(em) + "\n", encoding="utf-8")
    cells = defaultdict(int)
    for (ds, m, s) in camp.by_cell:
        cells[m] += 1
    rm = ["# Rows of this campaign", "", "| id | display name | cells |", "|---|---|---|"]
    for m in sorted(cells, key=lambda x: (METHODS[x].order if x in METHODS else 10_000, x)):
        rm.append(f"| {m} | {METHODS[m].display_name if m in METHODS else m} | {cells[m]} |")
    (out / "final_rows.md").write_text("\n".join(rm) + "\n", encoding="utf-8")
    cost = ["# Cost: index bytes per vector, own build time, routing work", "",
            "| corpus | method | seed | bytes per vector | own build s | routing work | routing rule |",
            "|---|---|---|---|---|---|---|"]
    for (ds, m, s), rs in sorted(camp.by_cell.items()):
        r, n = rs[0], DATASETS[ds].indexed_size
        mb = r.get("index_size_without_vectors_mb", "")
        bpv = "-" if mb in ("", "None") else f"{float(mb) * 1048576.0 / n:.1f}"
        cost.append(f"| {ds} | {m} | {s} | {bpv} | {r.get('build_own_s', '')} | {r.get('work_routing', '')} | "
                    f"{r.get('work_routing_rule', '')} |")
    (out / "final_cost.md").write_text("\n".join(cost) + "\n", encoding="utf-8")
    return fails


def figures(camp: Campaign, root: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return []
    out, written = root / "exports", []
    show = [GRID_L_IVF, RECIPE, "IVFPQ+R", "HNSW", "BLISS"]
    fig, axes = plt.subplots(1, len(camp.corpora), figsize=(4 * len(camp.corpora), 3.4), squeeze=False)
    for ax, ds in zip(axes[0], camp.corpora):
        for m in show:
            ops = camp.ops(ds, m, camp.seeds[ds][0])
            if ops is not None:
                c = cv.make_curve(zip(ops[0], ops[1].mean(axis=1)))
                ax.plot(c[0], c[1], marker="o", ms=3, label=METHODS[m].display_name if m in METHODS else m)
        ax.set_xscale("log")
        ax.set_title(ds)
        ax.set_xlabel("work_total")
        ax.set_ylabel("recall@10")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "F_curves.png", dpi=130)
    plt.close(fig)
    written.append("F_curves.png")
    steps = ["Grid-K-conf-mlp-adapt", "Grid-K-near-mlp-adapt", "Grid-K-near-cent-adapt", RECIPE]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for ds in camp.corpora:
        ys = []
        for m in steps:
            ops = camp.ops(ds, m, camp.seeds[ds][0])
            ys.append(cv.work_at_recall(cv.make_curve(zip(ops[0], ops[1].mean(axis=1))), 0.90) if ops else None)
        ax.plot(range(len(steps)), [y if y else np.nan for y in ys], marker="o", label=ds)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(["frozen\nk-means", "+ nearest\ncopies", "+ centroid\nrouting", "+ fixed\ncount"], fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("work_total at recall 0.90")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "F_path.png", dpi=130)
    plt.close(fig)
    written.append("F_path.png")
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for (ds, m, s), rs in sorted(camp.by_cell.items()):
        tj = Path(rs[0]["experiment_dir"]) / "train_trace.json"
        if m == GRID_L_IVF and tj.exists():
            rounds = json.loads(tj.read_text())["reassign_rounds"]
            ax.plot([r["epoch"] for r in rounds], [r["share_moved"] for r in rounds], marker="o", ms=3,
                    label=f"{ds} s{s}")
    ax.set_xlabel("epoch of reassignment round")
    ax.set_ylabel("share of points moved")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "F_reassignment.png", dpi=130)
    plt.close(fig)
    written.append("F_reassignment.png")
    fig, ax = plt.subplots(figsize=(6, 6))
    methods = sorted({m for (_, m, _) in camp.by_cell if m != GRID_L_IVF},
                     key=lambda x: (METHODS[x].order if x in METHODS else 1e4, x))
    for i, m in enumerate(methods):
        for ds in camp.corpora:
            a, b = camp.ops(ds, m, camp.seeds[ds][0]), camp.ops(ds, GRID_L_IVF, camp.seeds[ds][0])
            if a is None or b is None or not comparable(m):
                continue
            wr = cv.work_ratio_at_recall(cv.make_curve(zip(a[0], a[1].mean(axis=1))),
                                         cv.make_curve(zip(b[0], b[1].mean(axis=1))), 0.90)
            if not isinstance(wr, str):
                ax.scatter(wr, i, s=14)
    ax.axvline(1.0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([METHODS[m].display_name if m in METHODS else m for m in methods], fontsize=5)
    ax.set_xlabel("work at recall 0.90 relative to L-IVF")
    fig.tight_layout()
    fig.savefig(out / "F_results_by_row.png", dpi=130)
    plt.close(fig)
    written.append("F_results_by_row.png")
    return written


def load_audit(data_root: Path, camp: Campaign):
    """K2 on the corpora of this campaign (the 10k sets are their own corpus: exact by construction)."""
    import label_audit

    out = {}
    for ds in camp.corpora:
        try:
            out[ds] = label_audit.audit_corpus(ds, data_root, seed=0, n=200)
        except Exception as exc:  # noqa: BLE001
            out[ds] = {"overlap10": 0.0, "overlap100": 0.0, "error": str(exc)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    root = Path(a.campaign_root)
    campaign = root.name
    camp = Campaign(root, Path(a.data_root))
    boot = Bootstrap(camp, a.n_boot)
    covered = run_coverage(camp, root)
    contrasts = run_contrasts(camp, boot, covered)
    effects = grid_effects(camp, boot)
    audit = load_audit(Path(a.data_root), camp)
    checks = run_checks(camp, root, campaign, contrasts, covered, audit)
    write_outputs(camp, root, campaign, contrasts, covered, effects, checks)  # K12 looks for final_coverage.md
    checks = run_checks(camp, root, campaign, contrasts, covered, audit)
    fails = write_outputs(camp, root, campaign, contrasts, covered, effects, checks)
    written = figures(camp, root)
    print(f"[final_report] wrote the final_* tables and {written}")
    print((root / "exports" / "final_checks.md").read_text())
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
