"""Perfect-router bound: the fewest postings a router could scan on a given partition and still find the true
neighbours, versus what the methods actually scan at recall@10 = 0.90. One seed, all test queries.

Oracle = greedy weighted set cover over the lists holding each query's true top-10 (cheapest lists per newly covered
neighbour first), for every query covering at least 9 of 10 (and all 10). Greedy is near-optimal here, not exact;
per-query >= 9/10 is a slightly different target from mean recall 0.90.

Presets: ``legacy`` reads the development campaigns (paper + addon) exactly as ``PORT/analysis/oracle_bound.py`` did
and must reproduce ``oracle_bound.csv``; ``final`` reads the final campaign (main L-IVF cell and the geometric
recipe cell ``Grid-K-near-cent-fix``).
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "report"))
sys.path.insert(0, str(REPO / "src"))
from curves import make_curve, work_at_recall  # noqa: E402

CORPORA = ("glove", "sift", "gist", "deep1m")
PRESETS = {
    "legacy": {
        "main_root": "runs/paper", "main_slug": "legacy:LIVF+PQ", "recipe_root": "runs/addon",
        "recipe_slug": "georecipe-pq",
        "rows": {"paper": "runs/paper/exports/rows.csv", "addon": "runs/addon/exports/rows.csv"},
        "actual": [("L-IVF+PQ", "LIVF+PQ", "paper"), ("IVF (k-means)", "IVF", "paper"),
                   ("geometric recipe", "GeoRecipe+PQ", "addon"), ("HNSW", "HNSW", "paper"),
                   ("IVF-PQ+R", "IVFPQ+R", "paper")],
        "labels": ("L-IVF lists (router, with copies)", "k-means lists (no copies)",
                   "geometric recipe lists (k-means + spill)"),
    },
    "final": {
        "main_root": "runs/final", "main_slug": "livf-pq", "recipe_root": "runs/final",
        "recipe_slug": "grid-k-near-cent-fix",
        "rows": {"final": "runs/final/exports/rows.csv"},
        "actual": [("L-IVF+PQ", "LIVF+PQ", "final"), ("geometric recipe", "Grid-K-near-cent-fix", "final"),
                   ("HNSW", "HNSW", "final"), ("IVF-PQ+R", "IVFPQ+R", "final")],
        "labels": ("L-IVF lists (router, with copies)", "k-means lists (no copies)",
                   "geometric recipe lists (k-means + spill)"),
    },
}


def slug_of(method_id: str) -> str:
    """Directory slug of a cell; ``legacy:<id>`` names the slug the development campaigns used for a renamed id."""
    if method_id.startswith("legacy:"):
        from report.collect import LEGACY_METHOD_IDS

        new = method_id[len("legacy:"):]
        method_id = next(old for old, cur in LEGACY_METHOD_IDS.items() if cur == new and "+" in old and old.count("-") == 0)
    return method_id.lower().replace("+", "-")


def one(repo: Path, pattern: str) -> Path:
    m = sorted(glob.glob(str(repo / pattern)))
    assert len(m) == 1, (pattern, m)
    return Path(m[0])


def csr_from_lookups(d: Path):
    ids = np.load(d / "staging/lookups/rep0_ids.npy").astype(np.int64)
    off = np.load(d / "staging/lookups/rep0_offsets.npy").astype(np.int64)
    sizes = np.diff(off)
    lst = np.repeat(np.arange(len(sizes)), sizes)
    return ids, lst, sizes


def csr_from_labels(lab: np.ndarray):
    lab = lab.astype(np.int64)
    sizes = np.bincount(lab)
    return np.arange(len(lab)), lab, sizes


def oracle(ids, lst, sizes, gt10, need):
    """Per-query postings of the greedy cover that finds ``need`` of the true top-10 neighbours."""
    order = np.argsort(ids, kind="stable")
    pid, pl = ids[order], lst[order]
    n = int(pid.max()) + 1
    start = np.searchsorted(pid, np.arange(n + 1))
    tot = np.empty(len(gt10))
    for q, nb in enumerate(gt10):
        cover: dict[int, set] = {}
        for j, p in enumerate(nb):
            for lst_id in pl[start[p]:start[p + 1]]:
                cover.setdefault(int(lst_id), set()).add(j)
        got: set = set()
        cost = 0
        while len(got) < need:
            best, bs = None, -1.0
            for lst_id, members in cover.items():
                new = len(members - got)
                if new and new / sizes[lst_id] > bs:
                    best, bs = lst_id, new / sizes[lst_id]
            got |= cover.pop(best)
            cost += sizes[best]
        tot[q] = cost
    return tot


def _actual(rows, ds, method, src, col, seed):
    rs = [r for r in rows.get(src, []) if r["dataset"] == ds and r["method_id"] == method and r["seed"] == str(seed)]
    if not rs:
        return None
    curve = make_curve([(float(r[col]), float(r["recall_at_10"])) for r in rs if r[col] not in ("", "None")])
    return work_at_recall(curve, 0.90)


def run(preset: str, *, repo: Path = REPO, seed: int = 0, actual_col: str = "work_postings",
        corpora=CORPORA, out_dir: Path | None = None, verbose: bool = True) -> list[dict]:
    cfg = PRESETS[preset]
    rows: dict[str, list[dict]] = {}
    for key, rel in cfg["rows"].items():
        path = repo / rel
        if path.exists():
            rows[key] = [r for r in csv.DictReader(open(path)) if r["seed"] == str(seed)]
    out: list[dict] = []
    for ds in corpora:
        gt = np.load(repo / f"data/{ds}/neighbors100.npy", mmap_mode="r")[:, :10].astype(np.int64)
        main = one(repo, f"{cfg['main_root']}/experiments/{ds}/{slug_of(cfg['main_slug'])}__seed{seed}/frontier__*")
        rec = one(repo, f"{cfg['recipe_root']}/experiments/{ds}/{slug_of(cfg['recipe_slug'])}__seed{seed}/frontier__*")
        parts = dict(zip(cfg["labels"], (
            csr_from_lookups(main), csr_from_labels(np.load(main / "staging/ivf_list_ids_index.npy")),
            csr_from_lookups(rec))))
        for name, (ids, lst, sizes) in parts.items():
            o9, o10 = oracle(ids, lst, sizes, gt, 9), oracle(ids, lst, sizes, gt, 10)
            out.append(dict(dataset=ds, partition=name, lists=len(sizes), postings_total=int(sizes.sum()),
                            oracle9_mean=o9.mean(), oracle9_median=float(np.median(o9)), oracle10_mean=o10.mean()))
            if verbose:
                print(out[-1], flush=True)
        act = {label: _actual(rows, ds, method, src, actual_col, seed) for label, method, src in cfg["actual"]}
        out.append(dict(dataset=ds, partition="ACTUAL postings at recall@10=0.90", **act))
        if verbose:
            print(out[-1], flush=True)
    if out_dir is not None:
        write(out, Path(out_dir), cfg, corpora)
    return out


def write(out: list[dict], out_dir: Path, cfg: dict, corpora=CORPORA) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "oracle_bound.csv", "w", newline="") as fh:
        keys = sorted({k for r in out for k in r})
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(out)
    f = lambda v: "n/a" if v is None else f"{v:,.0f}"  # noqa: E731
    md = ["# Perfect-router bound", "", __doc__.strip(), ""]
    labels = [a[0] for a in cfg["actual"]]
    for ds in corpora:
        md += [f"## {ds}", "", "| partition | lists | postings stored | oracle, >=9/10 per query (mean / median) | "
               "oracle, 10/10 (mean) |", "|---|---|---|---|---|"]
        for r in out:
            if r["dataset"] == ds and "oracle9_mean" in r:
                md.append(f"| {r['partition']} | {r['lists']:,} | {r['postings_total']:,} | {f(r['oracle9_mean'])} / "
                          f"{f(r['oracle9_median'])} | {f(r['oracle10_mean'])} |")
        a = [r for r in out if r["dataset"] == ds and "oracle9_mean" not in r][0]
        md += ["", "Actual postings (vectors or codes scanned) at mean recall@10 = 0.90: "
               + ", ".join(f"{k} {f(a.get(k))}" for k in labels), ""]
    (out_dir / "oracle_bound.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--actual-col", default="work_postings")
    ap.add_argument("--corpora", default=",".join(CORPORA))
    a = ap.parse_args()
    run(a.preset, seed=a.seed, actual_col=a.actual_col, corpora=a.corpora.split(","), out_dir=Path(a.out))


if __name__ == "__main__":
    main()
