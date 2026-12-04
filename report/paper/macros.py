"""Every number quoted in the text, as LaTeX macros (<results>/numbers.tex), from data/analysis.json and
data/oracle_bound.csv. The text never types a result; a missing value prints as a visible '[pending]'."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from paths import BASE, CODE, DATA, RES, RUNS  # noqa: E402,F401
A = json.loads((RES / "data" / "analysis.json").read_text())
C = ["glove", "sift", "gist", "deep1m"]
SUF = {"glove": "Glove", "sift": "Sift", "gist": "Gist", "deep1m": "Deep"}
M = {}


def put(name, value):
    M[name] = "\\textbf{[pending]}" if value is None else value


def rng(vals, fmt, sep="--"):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    if not v:
        return None
    lo, hi = min(v), max(v)
    m = lambda x: fmt(x).replace("-", "$-$", 1) if fmt(x).startswith("-") else fmt(x)  # noqa: E731
    if fmt(lo) == fmt(hi):
        return m(lo)
    if lo < 0:
        return f"{m(lo)} to {m(hi)}"
    a, b = m(lo), m(hi)
    for unit in UNITS:  # a unit shared by both ends is written once, after the upper end: 1.4--2.2x, 29--55%
        if a.endswith(unit) and b.endswith(unit):
            a = a[: -len(unit)]
            break
    return f"\\mbox{{{a}{sep}{b}}}"  # never break a range at its dash


UNITS = ("$\\times$", "\\%", "\\,min", "\\,h")


pct = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
f3 = lambda x: f"{x:.3f}".replace("-", "$-$") if x <= -5e-4 else f"{abs(x):.3f}" if abs(x) < 5e-4 else f"{x:.3f}"  # noqa: E731
times = lambda x: f"{x:.1f}$\\times$"  # noqa: E731
times2 = lambda x: f"{x:.2f}$\\times$"  # noqa: E731

snap = A["snapshot"]
put("NCellsDone", f"{snap['cells'] - sum(1 for _ in [0, 0]):d}")  # minus the two exploratory Neural LSH cells
put("NCellsPlanned", "576")
put("SnapTime", snap["time_utc"] + " UTC")

# recipe over L-IVF and over IVF-PQ+R (work ratios at recall 0.90, seed geometric mean)
pw = A["path_work"]
put("RecipeOverLivfSaving", rng([1 - pw[d][-1] / pw[d][0] for d in C if pw[d][0] and pw[d][-1]], pct))
for b, name in (("IVFPQ+R", "Ivfpqr"), ("LIRA", "Lira"), ("BLISS", "Bliss"), ("NeuralLSH", "Nlsh"), ("HNSW", "Hnsw")):
    wrs = [A["baselines"][d][b]["WR90"] for d in C if A["baselines"][d].get(b)]
    put(f"RecipeOver{name}WR", rng(wrs, f2))
    if b != "HNSW":
        put(f"RecipeOver{name}Saving", rng([1 - w for w in wrs if w is not None], pct))
put("HnswOverRecipe", rng([w for d in C for w in [A["baselines"][d]["HNSW"]["WR90"]] if w], times))
put("LivfOverLiraWR", rng([A["baselines"][f"{d}|livf"]["LIRA"]["WR90"] for d in C], times2))
put("LivfOverIvfpqrWR", rng([A["baselines"][f"{d}|livf"]["IVFPQ+R"]["WR90"] for d in C], f2))

# grid effects (dR), per effect: range over corpora and pooled
eff = {(r["corpus"], r["effect"]): r for r in A["effects"]}
names = {"partition K vs L": ("Partition", 1), "copies none vs near": ("CopiesNear", -1),
         "copies none vs conf": ("CopiesConf", -1), "copies near vs conf": ("NearOverConf", 1),
         "routing cent vs mlp": ("Routing", 1), "probe fix vs adapt": ("Probe", 1)}
for key, (nm, sgn) in names.items():
    put(f"Eff{nm}Range", rng([sgn * eff[(d, key)]["dR"] for d in C if eff.get((d, key)) and eff[(d, key)]["dR"] is not None], f3))
    p = eff.get(("pooled", key))
    put(f"Eff{nm}Pooled", None if not p or p["dR"] is None else f3(sgn * p["dR"]))
for d in C:
    r = eff.get((d, "routing cent vs mlp"))
    put(f"EffRouting{SUF[d]}", None if not r or r["dR"] is None else f3(r["dR"]))
    put(f"EffRoutingAbs{SUF[d]}", None if not r or r["dR"] is None else f3(abs(r["dR"])))
    r = eff.get((d, "partition K vs L"))
    put(f"EffPartition{SUF[d]}", None if not r or r["dR"] is None else f3(r["dR"]))

# availability of grid pairs
av = A["availability"]
put("GridPairsDone", f"{sum(v[0] for k, v in av.items() if k.split('|')[0] in ('partition',))}")
put("GridPairsAll", f"{sum(v[1] for k, v in av.items() if k.split('|')[0] in ('partition',))}")

# single changes at L-IVF: WR90 range over corpora
for mid, nm in (("LIVF+PQ-SoftmaxCE", "Softmax"), ("LIVF+PQ-Epochs60", "Epochs"), ("LIVF+PQ-Tau050", "TauLow"),
                ("LIVF+PQ-Tau090", "TauHigh"), ("LIVF+PQ-Capped", "Capped"), ("LIVF+PQ-AsTrained", "AsTrained"),
                ("LIVF+PQ-RandomCopies", "Random"), ("LIVF+PQ-DistEntropy", "DistEnt"),
                ("LIVF+PQ-RankAlloc050", "Rank"), ("LIVF+PQ-NoCascade", "NoCascade")):
    put(f"S{nm}WR", rng([(A["single"]["LIVF+PQ"][d].get(mid) or {}).get("WR90") for d in C], times2))
    put(f"S{nm}dR", rng([(A["single"]["LIVF+PQ"][d].get(mid) or {}).get("dR") for d in C], f3))

# provisional verdicts
prov = A["provisional"]
sup = sum(1 for v in prov.values() if v.get("final") == "SUPPORTED")
put("NProvSupported", str(sup))
put("NProvTotal", str(len(prov)))

# perfect-router bound
ob = list(csv.DictReader(open(RES / "data" / "oracle_bound.csv"))) if (RES / "data" / "oracle_bound.csv").exists() else []


def bound(ds, part):
    r = [x for x in ob if x["dataset"] == ds and x["partition"] == part]
    return float(r[0]["oracle9_mean"]) if r and r[0].get("oracle9_mean") else None


L, K, R = "L-IVF lists (router, with copies)", "k-means lists (no copies)", "geometric recipe lists (k-means + spill)"
put("BoundLearnedOverRecipe", rng([bound(d, L) / bound(d, R) for d in C if bound(d, L) and bound(d, R)], times))
put("BoundLearnedOverKmeans", rng([bound(d, L) / bound(d, K) for d in C if bound(d, L) and bound(d, K)], times))
act = {d: [x for x in ob if x["dataset"] == d and x["partition"].startswith("ACTUAL")] for d in C}
put("BoundRecipeHeadroom", rng([float(act[d][0]["geometric recipe"]) / bound(d, R) for d in C
                                if act[d] and bound(d, R)], times))

# reassignment: share moved at the last round, L-IVF cells
tr = json.loads((RES / "data" / "train_traces.json").read_text())
last = [t["reassign_rounds"][-1]["share_moved"] for k, t in tr.items() if k.split("|")[1] == "LIVF+PQ" and t.get("reassign_rounds")]
first = [t["reassign_rounds"][0]["share_moved"] for k, t in tr.items() if k.split("|")[1] == "LIVF+PQ" and t.get("reassign_rounds")]
put("MovedLast", rng(last, pct))
put("MovedFirst", rng(first, pct))

# headline ratios (other / recipe at recall 0.90) and the spread of the grid relative to the recipe
for b, name in (("IVFPQ+R", "Ivfpqr"), ("LIRA", "Lira"), ("BLISS", "Bliss"), ("NeuralLSH", "Nlsh")):
    put(f"{name}OverRecipe", rng([1 / A["baselines"][d][b]["WR90"] for d in C if A["baselines"][d].get(b) and A["baselines"][d][b]["WR90"]], times))
put("LivfOverRecipe", rng([pw[d][0] / pw[d][-1] for d in C if pw[d][0] and pw[d][-1]], times))
g = A["grid_work90"]
rel = {k: v / g[f"{k.split('|')[0]}|K|near|cent|fix"] for k, v in g.items()
       if v and g.get(f"{k.split('|')[0]}|K|near|cent|fix")}
put("GridLearnedRows", rng([v for k, v in rel.items() if k.split("|")[1] == "L"], times2))
put("GridKmeansRows", rng([v for k, v in rel.items() if k.split("|")[1] == "K"], times2))
put("GridBelowOne", str(sum(1 for v in rel.values() if v < 0.995)))
put("GridBelowOneNear", str(sum(1 for k, v in rel.items() if v < 0.995 and k.split("|")[1] == "K" and k.split("|")[2] == "near")))
put("GridCellsDone", str(len(rel)))

# build cost (same definitions as Fig. cost): total build = setup + training + index build, seconds
import importlib.util as _iu, csv as _csv
_spec = _iu.spec_from_file_location("figs", str(Path(__file__).parent / "figs.py")); _figs = _iu.module_from_spec(_spec)
_spec.loader.exec_module(_figs)
_rows = list(_csv.DictReader(open(RES / "data" / "final" / "exports" / "rows.csv")))
def _tot(ds, mid):
    c = _figs.cost_of(_rows, ds, mid)
    return None if not c else sum(v for k, v in c.items() if k != "query" and v is not None)
mins = lambda x: "$<$1\\,min" if x < 60 else (f"{x / 60:.0f}\\,min" if x < 5400 else f"{x / 3600:.1f}\\,h")  # noqa: E731
for mid, nm in (("Grid-K-near-cent-fix", "Recipe"), ("LIVF+PQ", "Livf"), ("IVFPQ+R", "Ivfpqr"), ("HNSW", "Hnsw"),
                ("BLISS", "Bliss"), ("LIRA", "Lira"), ("NeuralLSH", "Nlsh")):
    vals = {d: _tot(d, mid) for d in C}
    for d in C:
        put(f"Build{nm}{SUF[d]}", None if vals[d] is None else mins(vals[d]))
    put(f"Build{nm}Range", rng([v for v in vals.values() if v], lambda x: mins(x)))

# pre-registered predictions that held (criteria as in scripts/tables.py)
_pv = A["provisional"]
def _fin(k, d):
    v = _pv.get(f"{k}|{d}", {})
    return v.get("final", v.get("verdict"))
_held = 0
_dir = [p["key"] for p in A["predictions"] if p["direction"] != "two-sided"]
for k in _dir:
    f = [_fin(k, d) for d in C]
    if k == "fixed-vs-adaptive":
        _held += all(x != "CONTRADICTED" for x in f)
    else:
        _held += sum(x == "SUPPORTED" for x in f) >= (4 if k.startswith("recipe") else 3)
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
put("NPredHeld", WORDS[_held])
put("NPredDirectional", WORDS[len(_dir)])

# throughput (final-qps): best queries/s among operating points reaching recall@10 >= 0.90, per method and corpus
_qp = RES / "data" / "qps.json"
_q = json.loads(_qp.read_text()) if _qp.exists() else {}
QNAME = {"Grid-K-near-cent-fix": "Recipe", "LIVF+PQ": "Livf", "IVFPQ+R": "Ivfpqr", "IVFPQFS+R": "Fastscan",
         "HNSW": "Hnsw", "ScaNN": "Scann", "BLISS": "Bliss", "LIRA": "Lira", "NeuralLSH": "Nlsh"}
for mid, nm in QNAME.items():
    for d in C:
        ok = [qq for r, qq in _q.get(d, {}).get(mid, []) if r >= 0.90]
        put(f"Qps{nm}{SUF[d]}", f"{max(ok):,.0f}".replace(",", "{,}") if ok else None)


def _qbest(mid, d):
    ok = [qq for r, qq in _q.get(d, {}).get(mid, []) if r >= 0.90]
    return max(ok) if ok else None


def _qratio(num, den):
    """Per-corpus throughput ratio num/den at recall@10 >= 0.90, as a range over corpora."""
    vals = [_qbest(num, d) / _qbest(den, d) for d in C if _qbest(num, d) and _qbest(den, d)]
    return rng(vals, times) if vals else None


put("QpsRecipeOverLivf", _qratio("Grid-K-near-cent-fix", "LIVF+PQ"))
put("QpsIvfpqrOverRecipe", _qratio("IVFPQ+R", "Grid-K-near-cent-fix"))
put("QpsHnswOverRecipe", _qratio("HNSW", "Grid-K-near-cent-fix"))
put("QpsRecipeOverLira", _qratio("Grid-K-near-cent-fix", "LIRA"))

# the frozen-lists router over k-means lists with nearest-list copies (Discussion: does its routing cost show in time?)
FROZEN = "Grid-K-near-mlp-adapt"
for d in C:
    a, b = _qbest(FROZEN, d), _qbest("Grid-K-near-cent-fix", d)
    put(f"QpsFrozen{SUF[d]}", f"{a:,.0f}".replace(",", "{,}") if a else None)
    put(f"QpsFrozenOverRecipe{SUF[d]}", times(a / b) if a and b else None)
put("QpsFrozenOverRecipe", _qratio(FROZEN, "Grid-K-near-cent-fix"))

lines = ["% generated by scripts/macros.py from data/analysis.json -- do not edit"]
for k, v in M.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}")
# throughput from final-qps (data/qps.json, written by scripts/qps.py); switches Fig. curves panel b and its text
lines.append("\\newif\\ifqps")
if (RES / "data" / "qps.json").exists():
    lines.append("\\qpstrue")
(RES / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
