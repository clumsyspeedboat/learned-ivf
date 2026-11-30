"""Everything the paper reports, from the snapshot, with the repository's pre-registered code.

Coverage, contrasts (paired bootstrap, Holm) and grid effects are `report/final_report.py`'s own functions; this
script adds the descriptive contrasts the figures need (single changes, the path from L-IVF to the recipe,
baselines) through the same `Bootstrap.pair`. Cells that are not finished yet come out as None. Read-only on the
campaign; writes data/analysis.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from paths import BASE, CODE, DATA, RES, RUNS  # noqa: E402,F401

import curves as cv  # noqa: E402
import final_report as fr  # noqa: E402

CORPORA = ["glove", "sift", "gist", "deep1m"]
LIVF, RECIPE = fr.GRID_L_IVF, fr.RECIPE
# corner -> single changes made at that corner (FINALRUN_PLAN 3.3)
SINGLE = {
    LIVF: ["LIVF+PQ-SoftmaxCE", "LIVF+PQ-Epochs60", "LIVF+PQ-Tau050", "LIVF+PQ-Tau090", "LIVF+PQ-Capped",
           "LIVF+PQ-AsTrained", "LIVF+PQ-RandomCopies", "LIVF+PQ-DistEntropy", "LIVF+PQ-RankAlloc050",
           "LIVF+PQ-NoCascade"],
    RECIPE: ["Recipe-RandomCopies", "Recipe-C10", "Recipe-C25", "Recipe-C50", "Recipe-NoCascade"],
}
# one factor at a time from L-IVF to the recipe
PATH = [LIVF, "Grid-K-conf-mlp-adapt", "Grid-K-near-mlp-adapt", "Grid-K-near-cent-adapt", RECIPE]
BASELINES = ["IVFPQ+R", "HNSW", "LIRA", "BLISS", "NeuralLSH"]
CURVE_METHODS = [RECIPE, LIVF, "IVFPQ+R", "HNSW", "LIRA", "BLISS", "NeuralLSH", "Grid-K-none-cent-fix"]
QPS_ONLY = ["IVFPQFS+R", "ScaNN", "ScaNN-NoSOAR"]


def clean(x):
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def contrast(boot, camp, ds, a, b):
    """Seed-wise point dR, bootstrap interval of the seed-mean dR, WR at 0.90 and 0.95 (A over B)."""
    if ds not in camp.seeds:
        return None
    per = [boot.pair(ds, a, b, s, targets=(0.90, 0.95)) for s in camp.seeds[ds]]
    per = [p for p in per if p is not None]
    if not per:
        return None
    ok = [p for p in per if p["status"] == "OK"]
    isnum = lambda v: isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))  # noqa: E731
    wr = {t: [float(p["WR"][t]) for p in per if isnum(p["WR"].get(t))] for t in (0.90, 0.95)}
    unreached = {t: sum(1 for p in per if not isnum(p["WR"].get(t))) for t in (0.90, 0.95)}
    out = {"n_seeds": len(per), "status": "OK" if ok else cv.NO_OVERLAP,
           "WR90": float(np.exp(np.mean(np.log(wr[0.90])))) if wr[0.90] else None,
           "WR95": float(np.exp(np.mean(np.log(wr[0.95])))) if wr[0.95] else None,
           "WR90_seeds": wr[0.90], "unreached90": unreached[0.90], "unreached95": unreached[0.95]}
    if ok:
        n = min(p["deltas"].size for p in ok)
        mat = np.stack([p["deltas"][:n] for p in ok])
        with np.errstate(all="ignore"):
            d = np.nanmean(mat, axis=0)
        d = d[np.isfinite(d)]
        out.update(dR=float(np.mean([p["dR"] for p in ok])), dR_seeds=[float(p["dR"]) for p in ok],
                   lo=float(np.percentile(d, 2.5)) if d.size else None,
                   hi=float(np.percentile(d, 97.5)) if d.size else None)
    return out


def curves(camp, ds, method):
    """Per seed: work_total and mean test recall of each operating point (sorted by work)."""
    res = {}
    for s in camp.seeds.get(ds, []):
        rs = [r for r in camp.by_cell.get((ds, method, s), [])]
        pts = []
        for r in rs:
            w = r.get("work_total") or ""
            try:
                pts.append((float(w) if w not in ("", "None") else None, float(r["recall_at_10"]),
                            float(r["qps_batch_256"]) if r.get("qps_batch_256") not in (None, "", "None") else None,
                            float(r["qps_batch_1"]) if r.get("qps_batch_1") not in (None, "", "None") else None,
                            r["operating_point_id"]))
            except (KeyError, ValueError):
                continue
        if pts:
            res[s] = sorted(pts, key=lambda p: (p[0] is None, p[0] or 0))
    return res


def main():
    import os
    os.chdir(BASE)  # stamps hold repository-relative experiment paths (read-only)
    camp = fr.Campaign(RES / "data" / "final", DATA)
    camp.corpora = [c for c in CORPORA if c in camp.corpora]
    boot = fr.Bootstrap(camp, cv.N_BOOT)
    covered = fr.run_coverage(camp, RUNS / "final")  # validation rows only, read-only
    contrasts = fr.run_contrasts(camp, boot, covered)
    effects = fr.grid_effects(camp, boot)
    single = {corner: {ds: {m: contrast(boot, camp, ds, m, corner) for m in ms} for ds in camp.corpora}
              for corner, ms in SINGLE.items()}
    path = {ds: [contrast(boot, camp, ds, PATH[i + 1], PATH[i]) for i in range(len(PATH) - 1)] for ds in camp.corpora}
    path_work = {}
    for ds in camp.corpora:
        path_work[ds] = []
        for m in PATH:
            ws = []
            for s in camp.seeds[ds]:
                ops = camp.ops(ds, m, s)
                if ops is not None:
                    w = cv.work_at_recall(cv.make_curve(zip(ops[0], ops[1].mean(axis=1))), 0.90)
                    if w is not None:
                        ws.append(float(w))
            path_work[ds].append(float(np.mean(ws)) if ws else None)
    base = {ds: {b: contrast(boot, camp, ds, RECIPE, b) for b in BASELINES} for ds in camp.corpora}
    base.update({f"{ds}|livf": {b: contrast(boot, camp, ds, LIVF, b) for b in BASELINES} for ds in camp.corpora})
    grid_cells = {}
    for ds in camp.corpora:
        for p in "KL":
            for c in ("none", "near", "conf"):
                for r in ("cent", "mlp"):
                    for n in ("fix", "adapt"):
                        cid = fr.gid(p, c, r, n)
                        ws = []
                        for s in camp.seeds[ds]:
                            ops = camp.ops(ds, cid, s)
                            if ops is not None:
                                w = cv.work_at_recall(cv.make_curve(zip(ops[0], ops[1].mean(axis=1))), 0.90)
                                if w is not None:
                                    ws.append(float(w))
                        grid_cells[f"{ds}|{p}|{c}|{r}|{n}"] = float(np.mean(ws)) if ws else None
    # provisional verdicts: the pre-registered rule on the pairs that exist now (the coverage gate is applied to
    # those pairs only; the final verdict waits for every pair)
    avail, prov = {}, {}
    for key, desc, pairs, direction, kind in fr.predictions():
        for ds in camp.corpora:
            n_ok = sum(1 for s in camp.seeds[ds] for a, b in pairs
                       if camp.ops(ds, a, s) is not None and camp.ops(ds, b, s) is not None)
            avail[f"{key}|{ds}"] = [n_ok, len(pairs) * 3]
    import coverage as covmod  # noqa: E402
    val = covmod.load_validation_rows(RUNS / "final")
    for key, desc, pairs, direction, kind in fr.predictions():
        for ds in camp.corpora:
            per_seed, gate = [], True
            for s in camp.seeds[ds]:
                ok_pairs = [(a, b) for a, b in pairs
                            if camp.ops(ds, a, s) is not None and camp.ops(ds, b, s) is not None]
                for a, b in ok_pairs:
                    d, _ = covmod.coverage_decision(covmod.validation_curve(val, a, ds, s),
                                                    covmod.validation_curve(val, b, ds, s))
                    gate &= d == covmod.COVERED
                if ok_pairs:
                    per_seed.append(fr.summarize([boot.pair(ds, a, b, s) for a, b in ok_pairs]))
            okk = [r for r in per_seed if r["status"] == "OK" and r["dR_ci"] is not None]
            v = cv.verdict_ci([{"status": r["status"], "dR": r["dR"], "dR_ci": r["dR_ci"]} for r in okk]) \
                if okk and gate else (cv.NO_OVERLAP if per_seed else None)
            p = cv.combined_p([{"status": r["status"], "p_greater": r["p_greater"], "p_less": r["p_less"]}
                               for r in okk], direction) if okk else None
            prov[f"{key}|{ds}"] = {"verdict": v, "p": p, "covered_available": gate,
                                   "dR": float(np.mean([r["dR"] for r in okk])) if okk else None,
                                   "n_seeds": len(okk)}
    ps = {tuple(k.split("|")): v["p"] for k, v in prov.items() if v["p"] is not None}
    adj = cv.holm(ps)
    for k, v in prov.items():
        t = tuple(k.split("|"))
        if t in adj:
            v["p_holm"], rej = adj[t]
            v["final"] = cv.confirmed(v["verdict"], rej) if v["verdict"] else None
    out = {
        "availability": avail, "provisional": prov,
        "predictions": [{"key": k, "desc": d, "direction": dr} for k, d, _, dr, _ in fr.predictions()],
        "snapshot": json.loads((RES / "data" / "snapshot.json").read_text()),
        "corpora": camp.corpora, "seeds": camp.seeds,
        "coverage": {f"{k[0]}|{k[1]}": v for k, v in covered.items()},
        "contrasts": contrasts, "effects": effects, "single": single, "path": path, "path_work": path_work,
        "path_ids": PATH, "baselines": base, "grid_work90": grid_cells,
        "curves": {ds: {m: curves(camp, ds, m) for m in CURVE_METHODS + QPS_ONLY} for ds in camp.corpora},
    }
    (RES / "data" / "analysis.json").write_text(json.dumps(clean(out)), encoding="utf-8")
    print("contrasts", len(contrasts), "effects", len(effects))


if __name__ == "__main__":
    main()
