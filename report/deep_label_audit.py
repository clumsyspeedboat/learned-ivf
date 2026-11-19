"""Deep-10M label audit: how close are the router's sample-based neighbour labels to the full-corpus truth?

router_groundtruth.npy holds each sampled vector's 100 neighbours *within the 1M sample* (indices into
router_train, i.e. sample positions; see src/datasets.py: router_gt = _exact_self_knn(router_train, ...)).
router_pick.npy maps sample position -> corpus index. For 2,000 fixed-seed sample positions we compute the exact
100 nearest neighbours over the full corpus (self excluded) and report the overlap of the two sets.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets import _load_hdf5_train_queries, _normalize_if_cosine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(REPO / "data"))
    ap.add_argument("--out", default=str(REPO / "runs" / "analysis" / "deep_label_audit.md"))
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    import faiss

    faiss.omp_set_num_threads(16)
    root = Path(a.data_root)
    rdir = root / "deep1m" / "router" / "seed0"
    pick = np.load(rdir / "router_pick.npy").astype(np.int64)
    gt = np.load(rdir / "router_groundtruth.npy").astype(np.int64)
    corpus, _, _ = _load_hdf5_train_queries("deep1m", root)
    corpus = np.ascontiguousarray(_normalize_if_cosine(corpus, "cosine"))
    rng = np.random.default_rng(0)
    pos = np.sort(rng.choice(pick.shape[0], size=a.n, replace=False))
    index = faiss.IndexFlatIP(corpus.shape[1])
    index.add(corpus)
    _, true_ids = index.search(corpus[pick[pos]], 101)
    o10, o100 = [], []
    for row, p in zip(true_ids, pos):
        self_id = pick[p]
        t = row[row != self_id][:100]
        s = pick[gt[p]]  # sample-based labels mapped to corpus indices
        o10.append(len(set(t[:10]) & set(s[:10])) / 10.0)
        o100.append(len(set(t[:100]) & set(s[:100])) / 100.0)
    o10, o100 = np.array(o10), np.array(o100)

    def line(name, v):
        return f"| {name} | {v.mean():.4f} | {np.percentile(v, 5):.4f} | {np.percentile(v, 95):.4f} |"

    md = [
        "# Deep-10M label audit", "",
        f"Corpus {corpus.shape[0]:,} vectors, router sample {pick.shape[0]:,} (seed 0), {a.n} sampled positions (rng seed 0).",
        "Index space of `router_groundtruth.npy`: sample positions (neighbours within the sample), mapped to corpus indices "
        "with `router_pick.npy`. True neighbours: exact top-100 over the full corpus, cosine, self excluded.", "",
        "| overlap | mean | p5 | p95 |", "|---|---|---|---|", line("overlap@10", o10), line("overlap@100", o100), "",
    ]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
