from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from presets import DATASETS, PAPER_DATASETS, SMALL_CORPORA

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional dependency in dev envs
    faiss = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LearnedDataset:
    dataset: str
    router_train: np.ndarray
    router_neighbors: np.ndarray
    index_train: np.ndarray
    queries: np.ndarray
    eval_neighbors: np.ndarray
    sample_ids: np.ndarray | None
    # 'sample': labels are neighbours within the router sample (ids index router_train).
    # 'full': exact neighbours over the whole corpus (ids index the corpus = index_train).
    label_source: str = "sample"


def _normalize_if_cosine(arr: np.ndarray, metric: str) -> np.ndarray:
    if str(metric).lower() != "cosine":
        return arr.astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """np.save to a temporary file in the same directory, then os.replace."""
    tmp = path.with_name(path.stem + f".tmp-{os.getpid()}.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def router_sample_key(dataset: str, *, max_samples: int, seed: int) -> str:
    """'full' when every vector is used (the seed cannot matter), else 'seed<k>'."""
    return "full" if DATASETS[dataset].indexed_size <= int(max_samples) else f"seed{int(seed)}"


def _load_hdf5_train_queries(dataset: str, data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = DATASETS[dataset]
    h5_path = data_root / spec.key / spec.hdf5_filename
    if not h5_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {h5_path}")
    with h5py.File(h5_path, "r") as handle:
        train = np.array(handle["train"], dtype=np.float32)
        queries = np.array(handle["test"], dtype=np.float32)
        neighbors = np.array(handle["neighbors"], dtype=np.int32)
    return train, queries, neighbors


def _sorted_topk_ids(scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k column ids per row, sorted by descending score.

    ``np.argpartition`` alone returns the top-k set in arbitrary order, which is
    not a valid ground-truth ranking: recall@k' for k' < k compares against the
    leading k' entries, so they must be the true nearest neighbors in order.
    """
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1).astype(np.int32, copy=False)


def _filter_self_neighbors(row: np.ndarray, self_id: int, k: int) -> np.ndarray:
    filtered = row[row != self_id]
    if filtered.shape[0] >= k:
        return filtered[:k].astype(np.int32, copy=False)
    out = np.empty(k, dtype=np.int32)
    if filtered.shape[0] > 0:
        out[: filtered.shape[0]] = filtered
        out[filtered.shape[0] :] = filtered[-1]
        return out
    out.fill(self_id)
    return out


def _exact_self_knn(train: np.ndarray, *, k: int, metric: str, batch_size: int = 2048) -> np.ndarray:
    n, d = train.shape
    if n <= 1:
        return np.zeros((n, max(1, k)), dtype=np.int32)
    k = max(1, min(int(k), int(n - 1)))
    data = _normalize_if_cosine(train, metric)

    if faiss is None:
        if n > 50_000:
            raise RuntimeError("faiss is required to build exact train-train labels at this scale.")
        output = np.empty((n, k), dtype=np.int32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = data[start:end]
            if str(metric).lower() == "l2":
                x_norm = np.sum(batch * batch, axis=1, keepdims=True)
                y_norm = np.sum(data * data, axis=1, keepdims=True).T
                scores = -(x_norm + y_norm - 2.0 * (batch @ data.T))
            else:
                scores = batch @ data.T
            for i_local in range(end - start):
                scores[i_local, start + i_local] = -np.inf
            output[start:end] = _sorted_topk_ids(scores, k)
        return output

    if str(metric).lower() == "l2":
        index = faiss.IndexFlatL2(d)
    else:
        index = faiss.IndexFlatIP(d)
    index.add(data)
    search_k = min(k + 1, n)
    output = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        _, ids = index.search(data[start:end], search_k)
        for i_local, row in enumerate(ids):
            output[start + i_local] = _filter_self_neighbors(row, start + i_local, k)
    return output


def _exact_query_knn(
    train: np.ndarray,
    queries: np.ndarray,
    *,
    k: int,
    metric: str,
    batch_size: int = 2048,
) -> np.ndarray:
    n, d = train.shape
    if n <= 0:
        raise ValueError("train must be non-empty")
    k = max(1, min(int(k), int(n)))
    train_used = _normalize_if_cosine(train, metric)
    query_used = _normalize_if_cosine(queries, metric)

    if faiss is None:
        if n > 50_000:
            raise RuntimeError("faiss is required to build exact query-train labels at this scale.")
        output = np.empty((query_used.shape[0], k), dtype=np.int32)
        y_norm = np.sum(train_used * train_used, axis=1, keepdims=True).T
        for start in range(0, query_used.shape[0], batch_size):
            end = min(start + batch_size, query_used.shape[0])
            batch = query_used[start:end]
            if str(metric).lower() == "l2":
                x_norm = np.sum(batch * batch, axis=1, keepdims=True)
                scores = -(x_norm + y_norm - 2.0 * (batch @ train_used.T))
            else:
                scores = batch @ train_used.T
            output[start:end] = _sorted_topk_ids(scores, k)
        return output

    if str(metric).lower() == "l2":
        index = faiss.IndexFlatL2(d)
    else:
        index = faiss.IndexFlatIP(d)
    index.add(train_used)
    output = np.empty((query_used.shape[0], k), dtype=np.int32)
    for start in range(0, query_used.shape[0], batch_size):
        end = min(start + batch_size, query_used.shape[0])
        _, ids = index.search(query_used[start:end], k)
        output[start:end] = ids.astype(np.int32, copy=False)
    return output


def parse_datasets(values: list[str] | None) -> list[str]:
    if not values:
        return list(PAPER_DATASETS)
    out: list[str] = []
    for raw in values:
        for token in raw.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key not in DATASETS:
                raise SystemExit(f"Unknown dataset: {key}")
            out.append(key)
    return out


def download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return dst

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/121.0 Safari/537.36"
            )
        },
    )
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req) as src, open(tmp, "wb") as out:
        shutil.copyfileobj(src, out, length=1024 * 1024)
    tmp.replace(dst)
    return dst


def download_ann_dataset(dataset: str, data_root: Path) -> Path:
    spec = DATASETS[dataset]
    if dataset in SMALL_CORPORA:
        raise ValueError(f"{dataset} is generated from {SMALL_CORPORA[dataset]}")
    dst = data_root / spec.key / spec.hdf5_filename
    return download_file(spec.public_url, dst)


def prepare_small_corpus(dataset: str, data_root: Path, *, force: bool = False) -> Path:
    """glove10k / sift10k: the first 10,000 vectors of the parent corpus and 500 of its queries (seeded)."""
    parent = SMALL_CORPORA[dataset]
    metric = DATASETS[dataset].metric
    out_dir = data_root / dataset
    train_path = out_dir / "train.npy"
    query_path = out_dir / "queries.npy"
    gt_path = out_dir / "groundTruth.npy"
    neigh_path = out_dir / "neighbors100.npy"
    norms_path = out_dir / "norms.npy"
    memmap_path = out_dir / "fulldata.dat"

    if (
        not force
        and train_path.exists()
        and query_path.exists()
        and gt_path.exists()
        and neigh_path.exists()
        and norms_path.exists()
        and memmap_path.exists()
    ):
        return out_dir

    parent_h5 = data_root / parent / DATASETS[parent].hdf5_filename
    if not parent_h5.exists():
        raise FileNotFoundError(f"Missing {parent_h5}. Download {parent} first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(parent_h5, "r") as handle:
        full_train = np.array(handle["train"], dtype=np.float32)
        full_test = np.array(handle["test"], dtype=np.float32)

    n_train = DATASETS[dataset].indexed_size
    n_queries = DATASETS[dataset].query_count
    k = 100
    seed = 0

    train = full_train[:n_train]
    rng = np.random.default_rng(seed)
    q_idx = rng.choice(full_test.shape[0], size=n_queries, replace=False)
    q_idx.sort()
    queries = full_test[q_idx]

    norms = np.linalg.norm(train, axis=1)
    if metric == "cosine":
        train_normed = train / norms[:, None]
        gt = np.zeros((n_train, k), dtype=np.int32)
        batch_size = 1000
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            sims = train_normed[start:end] @ train_normed.T
            for row_idx in range(start, end):
                sims[row_idx - start, row_idx] = -1.0
            gt[start:end] = _sorted_topk_ids(sims, k)
        q_normed = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        neighbors100 = _sorted_topk_ids(q_normed @ train_normed.T, k)
    else:  # l2: the same procedure with negative squared distances as scores
        sq = np.sum(train * train, axis=1)
        gt = np.zeros((n_train, k), dtype=np.int32)
        batch_size = 1000
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            scores = -(sq[start:end, None] + sq[None, :] - 2.0 * (train[start:end] @ train.T))
            for row_idx in range(start, end):
                scores[row_idx - start, row_idx] = -np.inf
            gt[start:end] = _sorted_topk_ids(scores, k)
        q_sq = np.sum(queries * queries, axis=1)
        neighbors100 = _sorted_topk_ids(-(q_sq[:, None] + sq[None, :] - 2.0 * (queries @ train.T)), k)

    _atomic_save_npy(train_path, train)
    _atomic_save_npy(query_path, queries)
    _atomic_save_npy(gt_path, gt)
    _atomic_save_npy(neigh_path, neighbors100.astype(np.int32))
    _atomic_save_npy(norms_path, norms)

    memmap_tmp = memmap_path.with_name(memmap_path.name + f".tmp-{os.getpid()}")
    mm = np.memmap(memmap_tmp, dtype=np.float32, mode="w+", shape=train.shape)
    mm[:] = train
    mm.flush()
    del mm
    os.replace(memmap_tmp, memmap_path)
    return out_dir



def prepare_glove10k(data_root: Path, *, force: bool = False) -> Path:
    return prepare_small_corpus("glove10k", data_root, force=force)


def prepare_learned_dataset(
    dataset: str,
    data_root: Path,
    *,
    max_samples: int = 1_000_000,
    k: int = 100,
    seed: int = 0,
    force: bool = False,
) -> Path:
    spec = DATASETS[dataset]
    data_root = data_root.expanduser().resolve()
    base = data_root / spec.key

    if dataset in SMALL_CORPORA:
        return prepare_small_corpus(dataset, data_root, force=force)

    key = router_sample_key(dataset, max_samples=max_samples, seed=seed)
    target = base / "router" / key

    expected_meta = {
        "dataset": dataset,
        "metric": spec.metric,
        "max_samples": int(max_samples),
        "k": int(k),
        # The seed only matters when the router sample is a subsample; for 'full' it is unused.
        "seed": int(seed) if key != "full" else None,
        # Any dataset larger than the supervision cap is subsampled uniformly
        # at random (seeded). The former prefix mode silently assumed the
        # on-disk vector order is unbiased, which ann-benchmarks does not
        # guarantee; deep1m (9.99M -> 1M) was the affected case.
        "sampling_mode": "random_without_replacement",
    }

    def _target_ready() -> bool:
        if not (
            (target / "router_train.npy").exists()
            and (target / "router_groundtruth.npy").exists()
            and (target / "router_meta.json").exists()
        ):
            return False
        try:
            meta = json.loads((target / "router_meta.json").read_text(encoding="utf-8"))
        except Exception:
            return False
        return meta == expected_meta

    if os.environ.get("LIVF_NO_PREPARE") == "1" and not _target_ready():
        raise RuntimeError(f"router sample {dataset}/{key} missing: run `make prepare` first")
    if _target_ready() and not force:
        return target

    (base / "router").mkdir(parents=True, exist_ok=True)
    tmp_dir = base / "router" / f"{key}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    full_train, _, _ = _load_hdf5_train_queries(dataset, data_root)

    if full_train.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        pick = rng.choice(full_train.shape[0], size=max_samples, replace=False).astype(np.int32, copy=False)
        router_train = full_train[pick]
    else:
        pick = None
        router_train = full_train

    router_gt = _exact_self_knn(router_train, k=k, metric=spec.metric)

    np.save(tmp_dir / "router_train.npy", router_train.astype(np.float32, copy=False))
    np.save(tmp_dir / "router_groundtruth.npy", router_gt.astype(np.int32, copy=False))
    if pick is not None:
        np.save(tmp_dir / "router_pick.npy", pick.astype(np.int32, copy=False))
    _write_json(tmp_dir / "router_meta.json", expected_meta)

    if _target_ready() and not force:
        # Another process finished the same sample while this one was computing.
        shutil.rmtree(tmp_dir)
        return target
    if target.exists():
        shutil.rmtree(target)
    os.replace(tmp_dir, target)
    return target


QUERY_SPLIT_SEED = 20261120
QUERY_SPLIT_VALIDATION_FRACTION = 0.2


def query_split_path(dataset: str, data_root: Path) -> Path:
    spec = DATASETS[dataset]
    return Path(data_root).expanduser().resolve() / spec.key / "query_split.npz"


def make_query_split(n_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed random 20% validation / 80% test split of the evaluated queries (sorted index arrays)."""
    n = int(n_queries)
    order = np.random.default_rng(QUERY_SPLIT_SEED).permutation(n)
    n_val = max(1, int(round(QUERY_SPLIT_VALIDATION_FRACTION * n))) if n >= 2 else 0
    return np.sort(order[:n_val]).astype(np.int64), np.sort(order[n_val:]).astype(np.int64)


def ensure_query_split(dataset: str, data_root: Path, n_queries: int) -> Path:
    """Write data/<corpus>/query_split.npz once (deterministic); never rewrite an existing file."""
    path = query_split_path(dataset, data_root)
    if path.exists():
        with np.load(path) as z:
            if int(z["n_queries"]) != int(n_queries):
                raise RuntimeError(f"{path} was written for {int(z['n_queries'])} queries, not {n_queries}")
        return path
    val_idx, test_idx = make_query_split(n_queries)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, val_idx=val_idx, test_idx=test_idx, n_queries=np.int64(n_queries), seed=np.int64(QUERY_SPLIT_SEED))
    os.replace(tmp, path)
    return path


def load_query_split(dataset: str, data_root: Path, n_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """(val_idx, test_idx) for the first ``n_queries`` official queries."""
    with np.load(ensure_query_split(dataset, data_root, n_queries)) as z:
        return z["val_idx"].astype(np.int64), z["test_idx"].astype(np.int64)


def _split_indices(dataset: str, data_root: Path, n_queries: int, split: str) -> np.ndarray | None:
    if split == "all":
        return None
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test', 'val' or 'all', got {split!r}")
    val_idx, test_idx = load_query_split(dataset, data_root, n_queries)
    return test_idx if split == "test" else val_idx


def _take(arr: np.ndarray, idx: np.ndarray | None) -> np.ndarray:
    return arr if idx is None else arr[idx]


FULL_LABEL_FILE = "router_groundtruth_full.npy"
FULL_LABEL_META = "router_labels_full.json"


def full_label_paths(dataset: str, data_root: Path, *, seed: int, max_samples: int = 1_000_000) -> tuple[Path, Path]:
    key = router_sample_key(dataset, max_samples=max_samples, seed=seed)
    d = Path(data_root).expanduser().resolve() / DATASETS[dataset].key / "router" / key
    return d / FULL_LABEL_FILE, d / FULL_LABEL_META


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def compute_full_corpus_labels(
    dataset: str,
    data_root: Path,
    *,
    seed: int = 0,
    k: int = 100,
    max_samples: int = 1_000_000,
    batch_size: int = 8192,
    force: bool = False,
) -> Path:
    """Exact top-``k`` neighbours over the *whole corpus* (self excluded) of every router-training vector.

    Stored as corpus indices in ``router/<key>/router_groundtruth_full.npy`` with a sha256 in
    ``router_labels_full.json``. When the router sample is the whole corpus (SIFT, GIST, the 10k sets) the
    existing label file is already exact over the corpus and is linked, not recomputed.
    """
    import faiss  # exact search is the point of this file

    spec = DATASETS[dataset]
    data_root = Path(data_root).expanduser().resolve()
    if dataset in SMALL_CORPORA:  # the sample is the corpus; its groundTruth.npy is the full-corpus label file
        return data_root / dataset / "groundTruth.npy"
    sample_dir = prepare_learned_dataset(dataset, data_root, max_samples=max_samples, k=k, seed=seed)
    out, meta_path = sample_dir / FULL_LABEL_FILE, sample_dir / FULL_LABEL_META
    if out.exists() and meta_path.exists() and not force:
        return out
    pick_path = sample_dir / "router_pick.npy"
    base_meta = {"dataset": dataset, "seed": int(seed), "k": int(k), "metric": spec.metric}
    gt_name = "router_groundtruth.npy"
    if not pick_path.exists():
        # Sample == corpus: the self-excluded neighbours within the sample are the full-corpus neighbours.
        src = sample_dir / gt_name
        if out.exists():
            out.unlink()
        os.link(src, out)
        n = int(np.load(src, mmap_mode="r").shape[0])
        _write_json(meta_path, {**base_meta, "n_sample": n, "corpus_size": n, "mode": "linked_sample_is_corpus",
                                "sha256": _sha256_file(out)})
        return out
    corpus, _, _ = _load_hdf5_train_queries(dataset, data_root)
    pick = np.load(pick_path).astype(np.int64, copy=False)
    n_sample, n_corpus = int(pick.shape[0]), int(corpus.shape[0])
    # FAISS' BLAS path for large batches runs on ~1.5 cores here; the SIMD path is exact too and ~2.5x faster.
    faiss.cvar.distance_compute_blas_threshold = 10**9
    faiss.omp_set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    data = np.ascontiguousarray(_normalize_if_cosine(corpus, spec.metric), dtype=np.float32)
    index = faiss.IndexFlatL2(data.shape[1]) if spec.metric == "l2" else faiss.IndexFlatIP(data.shape[1])
    index.add(data)
    labels = np.empty((n_sample, k), dtype=np.int32)
    print(f"[labels] {dataset} seed {seed}: {n_sample} router vectors against {n_corpus} corpus vectors", flush=True)
    for start in range(0, n_sample, batch_size):
        end = min(start + batch_size, n_sample)
        _, ids = index.search(data[pick[start:end]], k + 1)
        for i, row in enumerate(ids):
            labels[start + i] = _filter_self_neighbors(row, int(pick[start + i]), k)
        if (start // batch_size) % 20 == 0:
            print(f"[labels] {dataset} seed {seed}: {end}/{n_sample}", flush=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.npy")
    np.save(tmp, labels)
    os.replace(tmp, out)
    _write_json(meta_path, {**base_meta, "n_sample": n_sample, "corpus_size": n_corpus, "mode": "computed",
                            "sha256": _sha256_file(out)})
    return out


def verify_full_labels(dataset: str, data_root: Path, *, seed: int, max_samples: int = 1_000_000) -> str:
    """Check the label file against the sha256 recorded when it was computed; returns the digest."""
    path, meta_path = full_label_paths(dataset, data_root, seed=seed, max_samples=max_samples)
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"{path} missing: run `make labels` first")
    recorded = json.loads(meta_path.read_text(encoding="utf-8"))["sha256"]
    actual = _sha256_file(path)
    if actual != recorded:
        raise RuntimeError(f"{path}: sha256 {actual} differs from the recorded {recorded}")
    return actual


def load_full_labels(dataset: str, data_root: Path, *, seed: int, max_samples: int = 1_000_000) -> np.ndarray:
    path, meta_path = full_label_paths(dataset, data_root, seed=seed, max_samples=max_samples)
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"{path} missing: run `make labels` first")
    return np.load(path).astype(np.int32, copy=False)


def load_learned_dataset(
    dataset: str,
    data_root: Path,
    *,
    max_samples: int = 1_000_000,
    k: int = 100,
    seed: int = 0,
    force_prepare: bool = False,
    split: str = "test",
    label_source: str = "sample",
) -> LearnedDataset:
    """``split``: queries are the fixed test split (default), the validation split, or all of them.

    ``label_source="full"`` returns the exact full-corpus labels (``make labels``) in place of the
    within-sample ones; their ids index the corpus (``index_train``).
    """
    if label_source not in ("sample", "full"):
        raise ValueError(f"label_source must be 'sample' or 'full', got {label_source!r}")
    spec = DATASETS[dataset]
    data_root = data_root.expanduser().resolve()

    if dataset in SMALL_CORPORA:
        base = prepare_small_corpus(dataset, data_root, force=force_prepare)
        router_train = np.load(base / "train.npy").astype(np.float32, copy=False)
        router_neighbors = np.load(base / "groundTruth.npy").astype(np.int32, copy=False)
        queries = np.load(base / "queries.npy").astype(np.float32, copy=False)
        eval_neighbors = np.load(base / "neighbors100.npy").astype(np.int32, copy=False)
        q_cap = min(spec.eval_queries, queries.shape[0], eval_neighbors.shape[0])
        sel = _split_indices(dataset, data_root, q_cap, split)
        return LearnedDataset(
            dataset=dataset,
            router_train=router_train,
            router_neighbors=router_neighbors,
            index_train=router_train,
            queries=_take(queries[:q_cap], sel).astype(np.float32, copy=False),
            eval_neighbors=_take(eval_neighbors[:q_cap], sel).astype(np.int32, copy=False),
            sample_ids=None,
            label_source=label_source,
        )

    base = prepare_learned_dataset(
        dataset,
        data_root,
        max_samples=max_samples,
        k=k,
        seed=seed,
        force=force_prepare,
    )
    full_train, _, _ = _load_hdf5_train_queries(dataset, data_root)
    data_dir = data_root / spec.key
    router_train = np.load(base / "router_train.npy").astype(np.float32, copy=False)
    router_neighbors = np.load(base / "router_groundtruth.npy").astype(np.int32, copy=False)
    queries = np.load(data_dir / "queries.npy").astype(np.float32, copy=False)
    eval_neighbors = np.load(data_dir / "neighbors100.npy").astype(np.int32, copy=False)
    sample_ids = None
    router_pick_path = base / "router_pick.npy"
    if router_pick_path.exists():
        sample_ids = np.load(router_pick_path).astype(np.int32, copy=False)
    if label_source == "full":
        router_neighbors = load_full_labels(dataset, data_root, seed=seed, max_samples=max_samples)
    q_cap = min(spec.eval_queries, queries.shape[0], eval_neighbors.shape[0])
    sel = _split_indices(dataset, data_root, q_cap, split)
    return LearnedDataset(
        dataset=dataset,
        router_train=router_train,
        router_neighbors=router_neighbors,
        index_train=full_train.astype(np.float32, copy=False),
        queries=_take(queries[:q_cap], sel).astype(np.float32, copy=False),
        eval_neighbors=_take(eval_neighbors[:q_cap], sel).astype(np.int32, copy=False),
        sample_ids=sample_ids,
        label_source=label_source,
    )


def load_search_dataset(
    dataset: str, data_root: Path, split: str = "test"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = DATASETS[dataset]
    data_root = data_root.expanduser().resolve()

    if dataset in SMALL_CORPORA:
        base = data_root / dataset
        train = np.load(base / "train.npy")
        queries = np.load(base / "queries.npy")
        neighbors = np.load(base / "neighbors100.npy")
    else:
        h5_path = data_root / spec.key / spec.hdf5_filename
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {h5_path}")
        with h5py.File(h5_path, "r") as handle:
            train = np.array(handle["train"], dtype=np.float32)
            queries = np.array(handle["test"], dtype=np.float32)
            neighbors = np.array(handle["neighbors"], dtype=np.int32)

    q_cap = min(spec.eval_queries, queries.shape[0], neighbors.shape[0])
    sel = _split_indices(dataset, data_root, q_cap, split)
    return (
        train.astype(np.float32, copy=False),
        _take(queries[:q_cap], sel).astype(np.float32, copy=False),
        _take(neighbors[:q_cap], sel).astype(np.int32, copy=False),
    )


def load_validation_queries(dataset: str, data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """(queries, exact neighbours) of the validation split; reads the converted npy files only."""
    spec = DATASETS[dataset]
    base = Path(data_root).expanduser().resolve() / spec.key
    queries = np.load(base / "queries.npy", mmap_mode="r")
    neighbors = np.load(base / "neighbors100.npy", mmap_mode="r")
    q_cap = min(spec.eval_queries, queries.shape[0], neighbors.shape[0])
    val_idx, _ = load_query_split(dataset, data_root, q_cap)
    return (
        np.ascontiguousarray(queries[val_idx], dtype=np.float32),
        np.ascontiguousarray(neighbors[val_idx], dtype=np.int32),
    )


def load_queries_only(dataset: str, data_root: Path, split: str = "test") -> np.ndarray:
    spec = DATASETS[dataset]
    data_root = data_root.expanduser().resolve()

    if dataset in SMALL_CORPORA:
        queries = np.load(data_root / dataset / "queries.npy")
    else:
        h5_path = data_root / spec.key / spec.hdf5_filename
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {h5_path}")
        with h5py.File(h5_path, "r") as handle:
            queries = np.array(handle["test"], dtype=np.float32)

    q_cap = min(spec.eval_queries, queries.shape[0])
    sel = _split_indices(dataset, data_root, q_cap, split)
    return _take(queries[:q_cap], sel).astype(np.float32, copy=False)


def convert_dataset(dataset: str, data_root: Path) -> Path:
    """Write queries.npy and neighbors100.npy for one dataset from its hdf5 (atomic)."""
    if dataset in SMALL_CORPORA:
        return prepare_small_corpus(dataset, data_root)
    spec = DATASETS[dataset]
    h5_path = data_root / spec.key / spec.hdf5_filename
    if not h5_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {h5_path}")
    with h5py.File(h5_path, "r") as handle:
        queries = np.array(handle["test"], dtype=np.float32)
        neighbors = np.array(handle["neighbors"], dtype=np.int32)
    out_dir = data_root / spec.key
    for name, arr in (("queries", queries.astype(np.float32, copy=False)),
                      ("neighbors100", neighbors.astype(np.int32, copy=False))):
        tmp = out_dir / f"{name}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, out_dir / f"{name}.npy")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset metadata and download helper.")
    parser.add_argument("datasets", nargs="*", help="Datasets to list or download.")
    parser.add_argument("--data-root", default="data", help="Dataset root directory.")
    parser.add_argument("--download", action="store_true", help="Download or prepare datasets.")
    parser.add_argument("--force", action="store_true", help="Force regeneration where supported.")
    parser.add_argument("--list", action="store_true", help="List supported datasets.")
    parser.add_argument(
        "--convert", action="store_true",
        help="Write queries.npy and neighbors100.npy from each hdf5 (glove10k: generate it).",
    )
    parser.add_argument("--labels", action="store_true", help="Compute exact full-corpus router labels (make labels).")
    parser.add_argument("--seeds", default="0,1,2", help="Seeds for --labels (a corpus whose router sample is the full corpus has one).")
    parser.add_argument("--split", action="store_true", help="Write data/<corpus>/query_split.npz (once).")
    args = parser.parse_args()

    if args.list:
        for key in ("glove", "sift", "gist", "deep1m", "glove10k", "sift10k"):
            spec = DATASETS[key]
            print(
                f"{spec.key:8s} metric={spec.metric:6s} dim={spec.dim:4d} "
                f"N={spec.indexed_size:>9d} Q={spec.query_count:>5d} B={spec.partitions:>4d}"
            )
        return

    datasets = parse_datasets(args.datasets)
    data_root = Path(args.data_root).expanduser().resolve()

    if args.convert:
        for key in datasets:
            print(f"[datasets] converted: {convert_dataset(key, data_root)}")
        return

    if args.labels:
        seeds = [int(t) for t in args.seeds.split(",") if t.strip()]
        done = set()
        for seed in seeds:  # seed 0 of every corpus first
            for key in datasets:
                k_ = (key, router_sample_key(key, max_samples=1_000_000, seed=seed))
                if k_ in done:
                    continue
                done.add(k_)
                print(f"[datasets] full-corpus labels: {compute_full_corpus_labels(key, data_root, seed=seed, force=args.force)}")
        return

    if args.split:
        for key in datasets:
            base = data_root / DATASETS[key].key
            n = min(
                DATASETS[key].eval_queries,
                int(np.load(base / "queries.npy", mmap_mode="r").shape[0]),
                int(np.load(base / "neighbors100.npy", mmap_mode="r").shape[0]),
            )
            print(f"[datasets] query split: {ensure_query_split(key, data_root, n)}")
        return

    if not args.download:
        for key in datasets:
            spec = DATASETS[key]
            print(f"{key}: {spec.public_url if key not in SMALL_CORPORA else 'generated from ' + SMALL_CORPORA[key]}")
        return

    for key in datasets:
        if key in SMALL_CORPORA:
            out_dir = prepare_small_corpus(key, data_root, force=args.force)
            print(f"[datasets] ready: {out_dir}")
            continue
        dst = download_ann_dataset(key, data_root)
        print(f"[datasets] downloaded: {dst}")


if __name__ == "__main__":
    main()
