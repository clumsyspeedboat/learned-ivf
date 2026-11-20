"""Total work = scan + routing + tables: one rule per method, in code and here (PLAN section 4)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from measurement_contract import (
    distance_scoring_equivalent_work,
    routing_work_centroid,
    routing_work_lira,
    routing_work_mlp,
    table_work_precomputed_residual,
    total_work_equivalent,
)
from methods.faiss_baselines import FaissConfig, Hnsw, Ivf, IvfPQ, IvfPQFastScanR, IvfPQR
from methods.router_family import QueryResult, RouterConfig, RouterFamily


def test_formulas():
    assert routing_work_centroid(1024) == 1024.0
    assert routing_work_mlp(100, 512, 1024) == (100 * 512 + 512 * 1024) / 100
    assert routing_work_mlp(100, 512, 1024, networks=4) == 4 * routing_work_mlp(100, 512, 1024)
    assert table_work_precomputed_residual(128, 32, 10) == 256 + 10 * 256 * 32 / 128
    assert table_work_precomputed_residual(128, 32, 0) == 256.0
    tw = total_work_equivalent(dimension=100, exact_candidates=256, candidates_before_prefix=3000,
                               candidates_after_prefix=900, pq_m=25, prefix_m=5, routing_work=7.0, table_work=11.0)
    scan = distance_scoring_equivalent_work(dimension=100, exact_candidates=256, candidates_before_prefix=3000,
                                            candidates_after_prefix=900, pq_m=25, prefix_m=5)
    assert tw.scan == scan and tw.total == scan + 7.0 + 11.0 and tw.as_row()["work_total"] == tw.total
    with pytest.raises(ValueError):
        total_work_equivalent(dimension=100, routing_work=float("nan"))


def _qr(**kw):
    base = dict(avg_computations=900.0, candidates_before_prefilter=3000.0, exact_rerank_count=256.0, avg_probe_count=8.0)
    base.update(kw)
    return SimpleNamespace(**base)


def _bundle(d=100, n=50):
    return SimpleNamespace(index_train=np.zeros((n, d), dtype=np.float32))


def _family(**kw):
    cfg = RouterConfig(dataset="glove10k", method="LIVF+PQ", init_mode="ivf", repetitions=1, min_reps=1,
                       pq_enabled=True, pq_m=25, pq_prefilter_enabled=True, **kw)
    return RouterFamily(cfg), cfg


def test_livf_family_rules():
    fam, cfg = _family()
    L, d = cfg.index_partitions, 100
    tw = fam._total_work(_qr(), _bundle(d))
    assert tw.routing == routing_work_mlp(d, cfg.hidden, L)
    assert tw.tables == 256 + 8.0 * 256 * 25 / d
    assert tw.scan == fam._scoring_work(_qr(), _bundle(d))
    # centroid routing: L distances, no MLP
    fam, cfg = _family(query_routing="kmeans_centroids")
    assert fam._total_work(_qr(), _bundle(d)).routing == float(L)
    fam, _ = _family(query_routing="list_centroids")
    assert fam._total_work(_qr(), _bundle(d)).routing == float(L)
    # distance entropy on top of MLP routing adds the L centroid distances
    fam, cfg = _family(probing_signal="geometric")
    assert fam._total_work(_qr(), _bundle(d)).routing == routing_work_mlp(d, cfg.hidden, L) + L
    # distance entropy with centroid routing reuses the same distances
    fam, _ = _family(probing_signal="geometric", query_routing="kmeans_centroids")
    assert fam._total_work(_qr(), _bundle(d)).routing == float(L)


def test_unquantised_and_bliss_rules():
    cfg = RouterConfig(dataset="glove10k", method="LIVF", init_mode="ivf", repetitions=1, min_reps=1, pq_enabled=False)
    tw = RouterFamily(cfg)._total_work(_qr(avg_computations=700.0, candidates_before_prefilter=None,
                                           exact_rerank_count=None), _bundle())
    assert tw.tables == 0.0 and tw.scan == 700.0
    bliss = RouterConfig(dataset="glove10k", method="BLISS", init_mode="hash", repetitions=4, min_reps=2, pq_enabled=False)
    tw = RouterFamily(bliss)._total_work(_qr(avg_computations=700.0, candidates_before_prefilter=None,
                                             exact_rerank_count=None), _bundle())
    assert tw.routing == routing_work_mlp(100, bliss.hidden, bliss.index_partitions, networks=4)


def _stats(mean):
    return SimpleNamespace(mean=mean, minimum=mean, maximum=mean, mode="x")


def test_faiss_family_rules():
    d, lists = 100, FaissConfig(dataset="glove10k").partitions
    ivf = Ivf(FaissConfig(dataset="glove10k"))
    tw = ivf._total_work(d, _stats(1200.0), 0.0, 10)
    assert (tw.scan, tw.routing, tw.tables, tw.comparable) == (1200.0, float(lists), 0.0, True)
    pqr = IvfPQR(FaissConfig(dataset="glove10k", return_candidates_k=256))
    m, _ = pqr._code_params(d)
    tw = pqr._total_work(d, _stats(1200.0), 256.0, 10)
    assert tw.routing == float(lists) and tw.tables == table_work_precomputed_residual(d, m, 10)
    assert tw.scan == distance_scoring_equivalent_work(dimension=d, exact_candidates=256.0,
                                                       candidates_after_prefix=1200.0, pq_m=m)
    # the same table rule as the L-IVF cascade for the same code layout (residual PQ, precomputed list terms)
    fam, cfg = _family()
    same = fam._total_work(_qr(avg_probe_count=10.0), _bundle(d))
    assert same.tables == table_work_precomputed_residual(d, cfg.pq_m, 10.0)
    fs = IvfPQFastScanR(FaissConfig(dataset="glove10k", return_candidates_k=256))
    tw = fs._total_work(d, _stats(1200.0), 256.0, 10)
    assert tw.comparable is False and tw.tables == table_work_precomputed_residual(d, fs._code_params(d)[0], 10, 16)
    hn = Hnsw(FaissConfig(dataset="glove10k"))
    tw = hn._total_work(d, _stats(900.0), 0.0, None)
    assert (tw.scan, tw.routing, tw.tables) == (900.0, 0.0, 0.0)
    assert IvfPQ(FaissConfig(dataset="glove10k"))._total_work(d, _stats(1.0), 0.0, 5).tables > 256.0


def test_scann_and_mrpt_rules():
    from methods.mrpt_baseline import Mrpt
    from methods.scann_baseline import Scann

    tw = Mrpt(FaissConfig(dataset="glove10k"))._total_work(100, _stats(500.0), 0.0, None)
    assert (tw.scan, tw.routing, tw.tables) == (500.0, 0.0, 0.0)
    tw = Scann(FaissConfig(dataset="glove10k"))._total_work(100, _stats(float("nan")), 0.0, 5)
    assert tw.comparable is False and np.isnan(tw.scan)


def test_lira_routing_equals_the_probe_models_multiply_adds():
    torch = pytest.importorskip("torch")
    from methods.lira_runtime import LiraProbeMLP

    d, L = 96, 1024
    net = LiraProbeMLP(L, d, L)
    macs = sum(m.in_features * m.out_features for m in net.modules() if isinstance(m, torch.nn.Linear))
    assert routing_work_lira(d, L) == L + macs / d


def test_faiss_ivfpq_precomputes_its_list_tables():
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 32)).astype(np.float32)
    q = faiss.IndexFlatL2(32)
    index = faiss.IndexIVFPQ(q, 32, 16, 8, 8)
    index.train(x)
    index.add(x)
    assert index.by_residual and index.use_precomputed_table != 0
