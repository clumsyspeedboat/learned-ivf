"""K2: router labels against an independent exact search over the full corpus.

For a random subset of router-training vectors, search the whole corpus again with a fresh exact index and
compare with the stored labels (``router_groundtruth_full.npy``): overlap@10 and overlap@100. The labels are
exact, so the overlap must be 1.000 on every corpus (ties within fp32 rounding count as matches). Also prints each label file's sha256.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets import (  # noqa: E402
    FULL_LABEL_META, _load_hdf5_train_queries, _normalize_if_cosine, _sha256_file, full_label_paths,
    router_sample_key,
)
from presets import DATASETS, SMALL_CORPORA  # noqa: E402


def audit_corpus(dataset: str, data_root: Path, *, seed: int = 0, n: int = 500, max_samples: int = 1_000_000) -> dict:
    import faiss

    spec = DATASETS[dataset]
    if dataset in SMALL_CORPORA:
        # the 10k corpora: the router sample is the corpus and its groundTruth.npy is the full-corpus label file
        label_path = Path(data_root) / dataset / "groundTruth.npy"
        meta, pick = {"sha256": _sha256_file(label_path), "mode": "small corpus ground truth"}, None
        corpus = np.load(Path(data_root) / dataset / "train.npy")
        labels = np.load(label_path, mmap_mode="r")
    else:
        label_path, meta_path = full_label_paths(dataset, data_root, seed=seed, max_samples=max_samples)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = np.load(label_path, mmap_mode="r")
        pick_path = label_path.parent / "router_pick.npy"
        pick = np.load(pick_path).astype(np.int64) if pick_path.exists() else None
        corpus, _, _ = _load_hdf5_train_queries(dataset, data_root)
    data = np.ascontiguousarray(_normalize_if_cosine(corpus, spec.metric), dtype=np.float32)
    index = faiss.IndexFlatL2(data.shape[1]) if spec.metric == "l2" else faiss.IndexFlatIP(data.shape[1])
    index.add(data)
    sample_n = labels.shape[0]
    pos = np.sort(np.random.default_rng(0).choice(sample_n, size=min(n, sample_n), replace=False))
    cid = pos if pick is None else pick[pos]
    true_d, true_ids = index.search(data[cid], 101)
    o10, o100 = [], []
    for row, dist, c, p in zip(true_ids, true_d, cid, pos):
        keep = row != c
        scores = dist[keep][:100]  # best-first scores of the true neighbours (IP: larger is better; L2: smaller)
        lab = np.asarray(labels[p]).astype(np.int64)
        if spec.metric == "l2":
            lab_scores = ((data[lab] - data[c]) ** 2).sum(axis=1)
            ok = lambda k: lab_scores[:k] <= scores[k - 1] + 1e-5 * (abs(scores[k - 1]) + 1.0)  # noqa: E731
        else:
            lab_scores = data[lab] @ data[c]
            ok = lambda k: lab_scores[:k] >= scores[k - 1] - 1e-5 * (abs(scores[k - 1]) + 1.0)  # noqa: E731
        # a label counts if it is a true neighbour of that rank band up to fp32 ties (distinct, not the vector itself)
        valid = lambda k: float(np.mean(ok(k) & (lab[:k] != c)))  # noqa: E731
        o10.append(valid(10) if len(set(lab[:10].tolist())) == 10 else 0.0)
        o100.append(valid(100) if len(set(lab[:100].tolist())) == 100 else 0.0)
    return {
        "corpus": dataset, "seed": seed, "corpus_size": int(corpus.shape[0]), "router_sample": int(sample_n),
        "metric": spec.metric, "checked": int(len(pos)), "overlap10": float(np.mean(o10)),
        "overlap100": float(np.mean(o100)), "sha256": meta["sha256"], "mode": meta["mode"],
    }


def render(rows: list[dict]) -> str:
    out = ["# Router label audit (K2)", "",
           "| corpus | seed | corpus size | router sample | checked | overlap@10 | overlap@100 | label sha256 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['corpus']} | {r['seed']} | {r['corpus_size']:,} | {r['router_sample']:,} | {r['checked']} | "
                   f"{r['overlap10']:.3f} | {r['overlap100']:.3f} | `{r['sha256']}` |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--corpora", default="glove,sift,gist,deep1m")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("-n", type=int, default=500)
    ap.add_argument("--out", default=None, help="write the markdown table here")
    a = ap.parse_args()
    root = Path(a.data_root).expanduser().resolve()
    rows = []
    for ds in a.corpora.split(","):
        seen = set()
        for seed in [int(t) for t in a.seeds.split(",")]:
            key = router_sample_key(ds, max_samples=1_000_000, seed=seed)
            if key in seen:
                continue
            seen.add(key)
            rows.append(audit_corpus(ds, root, seed=seed, n=a.n))
            print(rows[-1], flush=True)
    text = render(rows)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0 if all(r["overlap10"] == 1.0 and r["overlap100"] == 1.0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
