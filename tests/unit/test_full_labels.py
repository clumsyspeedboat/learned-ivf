"""Exact full-corpus router labels (PLAN section 2) and training over corpus-wide list assignments."""
from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

import datasets as ds
from methods import router_family as rf
from presets import DatasetSpec


def _toy_corpus(tmp_path, monkeypatch, n=60, d=6, metric="l2"):
    rng = np.random.default_rng(3)
    train = rng.normal(size=(n, d)).astype(np.float32)
    test = rng.normal(size=(10, d)).astype(np.float32)
    nb = np.tile(np.arange(100) % n, (10, 1)).astype(np.int32)
    root = tmp_path / "data"
    (root / "sift").mkdir(parents=True)
    with h5py.File(root / "sift" / "sift-128-euclidean.hdf5", "w") as h:
        h["train"], h["test"], h["neighbors"] = train, test, nb
    spec = DatasetSpec(key="sift", ann_bench_name="sift-128-euclidean", metric=metric, dim=d, indexed_size=n,
                       query_count=10, eval_queries=10, partitions=4, normalize=False)
    monkeypatch.setitem(ds.DATASETS, "sift", spec)
    return root, train


def _brute(train, i, k, metric):
    if metric == "l2":
        score = -((train - train[i]) ** 2).sum(1)
    else:
        tn = train / np.linalg.norm(train, axis=1, keepdims=True)
        score = tn @ tn[i]
    score[i] = -np.inf
    return np.argsort(-score, kind="stable")[:k]


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_full_labels_are_exact_over_the_whole_corpus_with_self_excluded(tmp_path, monkeypatch, metric):
    root, train = _toy_corpus(tmp_path, monkeypatch, metric=metric)
    out = ds.compute_full_corpus_labels("sift", root, seed=0, k=5, max_samples=20)
    labels = np.load(out)
    pick = np.load(out.parent / "router_pick.npy")
    assert labels.shape == (20, 5) and labels.max() < 60
    for row, c in zip(labels, pick):
        assert c not in row
        assert set(row.tolist()) == set(_brute(train, int(c), 5, metric).tolist())
    meta = json.loads((out.parent / ds.FULL_LABEL_META).read_text())
    assert meta["sha256"] == ds._sha256_file(out) and meta["corpus_size"] == 60 and meta["mode"] == "computed"
    # ids reach outside the sample: the point of full-corpus labels
    assert set(labels.ravel().tolist()) - set(pick.tolist())
    assert (ds.load_full_labels("sift", root, seed=0, max_samples=20) == labels).all()


def test_full_labels_link_the_existing_file_when_the_sample_is_the_corpus(tmp_path, monkeypatch):
    root, train = _toy_corpus(tmp_path, monkeypatch)
    out = ds.compute_full_corpus_labels("sift", root, seed=0, k=5, max_samples=1000)
    sample_gt = np.load(out.parent / "router_groundtruth.npy")
    assert out.parent.name == "full" and (np.load(out) == sample_gt).all()
    assert json.loads((out.parent / ds.FULL_LABEL_META).read_text())["mode"] == "linked_sample_is_corpus"


def test_loader_switches_label_source(tmp_path, monkeypatch):
    root, _ = _toy_corpus(tmp_path, monkeypatch)
    ds.compute_full_corpus_labels("sift", root, seed=0, k=5, max_samples=20)
    np.save(root / "sift" / "queries.npy", np.zeros((10, 6), np.float32))
    np.save(root / "sift" / "neighbors100.npy", np.zeros((10, 100), np.int32))
    sample = ds.load_learned_dataset("sift", root, max_samples=20, k=5, seed=0)
    full = ds.load_learned_dataset("sift", root, max_samples=20, k=5, seed=0, label_source="full")
    assert sample.label_source == "sample" and full.label_source == "full"
    assert sample.router_neighbors.max() < 20 <= full.router_neighbors.max()
    assert full.index_train.shape[0] == 60 and full.router_train.shape[0] == 20


def test_training_over_the_corpus_relists_every_corpus_point():
    rng = np.random.default_rng(0)
    corpus = rng.normal(size=(64, 6)).astype(np.float32)
    sample = corpus[:32].copy()
    labels = rng.integers(0, 64, size=(32, 5)).astype(np.int32)  # corpus ids, many outside the sample
    cfg = rf.RouterConfig(dataset="sift", method="LIVF+PQ", init_mode="ivf", repetitions=1, min_reps=1, partitions=4,
                          hidden=4, epochs=2, batch_size=8, drop_tail=False, reassign_interval=1,
                          reassign_batch_size=16, label_source="full")
    init = rf.InitState(assignments=np.zeros((1, 32), np.int32),
                        ivf_centroids=corpus[:4].copy(), ivf_perms=np.arange(4, dtype=np.int32)[None],
                        ivf_inv_perms=np.arange(4, dtype=np.int32)[None])
    init = rf._expand_init_to_corpus(init, corpus, cfg)
    assert init.assignments.shape == (1, 64)
    assert (init.assignments[0] == np.argmin(((corpus[:, None] - corpus[None, :4]) ** 2).sum(-1), axis=1)).all()
    assign, weights = rf._fit_single_rep(0, sample, labels, init.assignments[0], cfg, corpus=corpus)
    assert assign.shape == (64,) and 0 <= assign.min() and assign.max() < 4
    with pytest.raises(ValueError):
        rf._fit_single_rep(0, sample, labels, init.assignments[0][:32], cfg, corpus=corpus)


def test_label_audit_reports_perfect_overlap_for_exact_labels(tmp_path, monkeypatch):
    from report.label_audit import audit_corpus, render

    root, _ = _toy_corpus(tmp_path, monkeypatch, n=150)
    ds.compute_full_corpus_labels("sift", root, seed=0, k=100, max_samples=20)
    row = audit_corpus("sift", root, seed=0, n=20, max_samples=20)
    assert row["overlap10"] == 1.0 and row["overlap100"] == 1.0 and len(row["sha256"]) == 64
    assert "sift" in render([row])


def test_label_audit_detects_a_wrong_label(tmp_path, monkeypatch):
    from report.label_audit import audit_corpus

    root, _ = _toy_corpus(tmp_path, monkeypatch, n=150)
    out = ds.compute_full_corpus_labels("sift", root, seed=0, k=100, max_samples=20)
    labels = np.load(out)
    labels[:, 0] = labels[:, 99]  # duplicate a far neighbour in place of the nearest
    np.save(out, labels)
    row = audit_corpus("sift", root, seed=0, n=20, max_samples=20)
    assert row["overlap10"] < 1.0 and row["overlap100"] < 1.0


def test_training_trace_records_loss_per_epoch_and_share_moved_per_round():
    rng = np.random.default_rng(0)
    corpus = rng.normal(size=(64, 6)).astype(np.float32)
    sample = corpus[:32].copy()
    labels = rng.integers(0, 64, size=(32, 5)).astype(np.int32)
    cfg = rf.RouterConfig(dataset="sift", method="LIVF+PQ", init_mode="ivf", repetitions=1, min_reps=1, partitions=4,
                          hidden=4, epochs=4, batch_size=8, drop_tail=False, reassign_interval=2,
                          reassign_batch_size=16, label_source="full")
    init = np.zeros(64, np.int32)
    trace: list = []
    rf._fit_single_rep(0, sample, labels, init, cfg, corpus=corpus, trace=trace)
    assert [e["epoch"] for e in trace] == [1, 2, 3, 4]
    assert all("loss" in e and np.isfinite(e["loss"]) for e in trace)
    assert [e["epoch"] for e in trace if e.get("reassigned")] == [2, 4]
    assert all(0.0 <= e["moved"] <= 1.0 for e in trace if e.get("reassigned"))
    frozen = rf.RouterConfig(**{**cfg.__dict__, "reassign_interval": 0})
    trace = []
    rf._fit_single_rep(0, sample, labels, init, frozen, corpus=corpus, trace=trace)
    assert not any(e.get("reassigned") for e in trace) and all(e["moved"] == 0.0 for e in trace)


def test_label_audit_handles_the_small_corpora(tmp_path):
    from report.label_audit import audit_corpus

    rng = np.random.default_rng(0)
    train = rng.normal(size=(200, 8)).astype(np.float32)
    d = tmp_path / "sift10k"
    d.mkdir()
    gt = np.stack([np.argsort(((train - train[i]) ** 2).sum(1), kind="stable")[1:101] for i in range(200)]).astype(np.int32)
    np.save(d / "train.npy", train)
    np.save(d / "groundTruth.npy", gt)
    row = audit_corpus("sift10k", tmp_path, n=50)
    assert row["overlap10"] == 1.0 and row["overlap100"] == 1.0 and row["router_sample"] == 200
