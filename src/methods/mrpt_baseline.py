"""MRPT (Hyvönen et al., IEEE BigData 2016): random-projection trees with voting.

Reviewer add-on baseline. It uses the authors' ``mrpt`` package (2.0.4) with its own
autotuner, the way ANN-Benchmarks runs it: one index is grown without a target recall
(``build_autotune_sample(None, k=10)``), and each operating point is ``subset(target)`` for a
target recall@10. Queries return the top-100 by exact distance among the elected candidates,
so recall@1/10/100 come from one ranking like every other method here.

Everything outside the index (timing contract, sidecars, payload accounting) is the FAISS
baseline's, so MRPT rows have the same schema as HNSW/IVF rows. Differences, all explicit:

* operating points are target recalls in percent (``target_recall-90``), not probe counts;
* ``avg_computations`` is the number of elected candidates that get an exact distance, counted
  per query by asking the subset index for ``k = 2**18`` (MRPT pads with -1 past its candidates;
  queries that fill the cap are counted in ``mrpt_candidate_count_saturated_queries``);
  tree traversal (one projection per tree level) is not included;
* MRPT keeps no vectors in its index file, so the corpus is an external payload;
* its tree projections are drawn by the library's own RNG (``std::random_device``), which the
  Python API does not let us seed, so repeat runs differ slightly.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from artifacts import ensure_dir, write_json
from console import banner, info
from measurement_contract import CandidateStats
from methods.faiss_baselines import FaissBaseline, FaissBuild, _normalize_if_cosine

AVG_COMPUTATIONS_MODE_MRPT = "avg_exact_scored_mrpt_elected_candidates_per_query"
MRPT_TUNING_K = 10
MRPT_TUNING_TEST_QUERIES = 100  # library default; tuning queries are sampled from the corpus, never the test set
_COUNT_CHUNK = 64
# Candidate counting asks for k = this cap; a query that fills it is flagged as saturated.
_COUNT_CAP = 1 << 18


def _import_mrpt():
    try:
        import mrpt  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "MRPT needs the authors' package: pip install --no-deps --target <dir> mrpt==2.0.4, "
            "then put <dir> on PYTHONPATH (scripts/run_addon.sh does this via ADDON_SITE)."
        ) from exc
    return mrpt


class Mrpt(FaissBaseline):
    name = "MRPT"
    index_kind = "mrpt"
    backend = "mrpt"

    def _build(self, train: np.ndarray, queries: np.ndarray, exp_dir: Path) -> FaissBuild:
        mrpt = _import_mrpt()
        train_vecs = np.ascontiguousarray(_normalize_if_cosine(train, self.cfg.metric), dtype=np.float32)
        query_vecs = np.ascontiguousarray(_normalize_if_cosine(queries, self.cfg.metric), dtype=np.float32)
        banner("method", f"{self.name} | dataset={self.cfg.dataset} | index=mrpt-autotuned")
        info(f"train={train_vecs.shape[0]}, queries={query_vecs.shape[0]}, dim={train_vecs.shape[1]}, metric={self.cfg.metric}")
        t0 = time.perf_counter()
        base = mrpt.MRPTIndex(train_vecs)
        base.build_autotune_sample(None, MRPT_TUNING_K, n_test=MRPT_TUNING_TEST_QUERIES)
        build_train_s = time.perf_counter() - t0
        staging = ensure_dir(exp_dir / "staging")
        write_json(
            staging / "mrpt_meta.json",
            {
                "method": self.name,
                "package": "mrpt",
                "package_version": _package_version(),
                "tuning": {"k": MRPT_TUNING_K, "n_test": MRPT_TUNING_TEST_QUERIES, "target_recall": None},
                "build_autotune_s": build_train_s,
                "ntotal": int(train_vecs.shape[0]),
                "dim": int(train_vecs.shape[1]),
            },
        )
        build = FaissBuild(
            index=None,
            train_vecs=train_vecs,
            query_vecs=query_vecs,
            list_sizes=None,
            rerank_train=train_vecs,
            rerank_queries=query_vecs,
            rerank_train_sq_norms=None,
            build_train_s=build_train_s,
            build_add_s=0.0,
        )
        build.mrpt_base = base  # type: ignore[attr-defined]
        build.mrpt_staging = staging  # type: ignore[attr-defined]
        build.mrpt_params = {}  # type: ignore[attr-defined]
        return build

    def _set_operating_point(self, build: FaissBuild, value: int) -> tuple[str, int, int]:
        target = int(value)
        if not 0 < target < 100:
            raise ValueError(f"MRPT target recall must be a percentage in (0, 100), got {value}")
        t0 = time.perf_counter()
        build.index = build.mrpt_base.subset(target / 100.0)  # type: ignore[attr-defined]
        subset_s = time.perf_counter() - t0
        params = dict(build.index.parameters())
        params["subset_s"] = subset_s
        build.mrpt_params = params  # type: ignore[attr-defined]
        # The serving artifact for this operating point: the subset's trees only.
        build.index.save(str(Path(build.mrpt_staging) / "mrpt.index"))  # type: ignore[attr-defined]
        info(
            f"  - MRPT target={target}%: trees={params.get('n_trees')}, depth={params.get('depth')}, "
            f"votes={params.get('votes')}, estimated recall={params.get('estimated_recall')}"
        )
        return "target_recall", target, target

    def _query(
        self,
        *,
        build: FaissBuild,
        train: np.ndarray,
        queries: np.ndarray,
        batch_size: int,
        query_limit: int | None = None,
    ):
        del train, queries
        query_count = int(build.query_vecs.shape[0])
        if query_limit is not None:
            query_count = min(query_count, max(0, int(query_limit)))
        query_vecs = build.query_vecs[:query_count]
        k = int(self.cfg.k)
        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        for start in range(0, query_count, int(batch_size)):
            end = min(start + int(batch_size), query_count)
            ids = build.index.ann(query_vecs[start:end], k=k)
            parts.append(np.asarray(ids, dtype=np.int32).reshape(end - start, k))
        retrieved = np.concatenate(parts, axis=0) if parts else np.empty((0, k), dtype=np.int32)
        search_s = time.perf_counter() - t0
        return retrieved, search_s, 0.0, None, None

    def _candidate_accounting(self, *, build: FaissBuild, op_effective: int, retrieved: np.ndarray, hnsw_ndis_total):
        del op_effective, hnsw_ndis_total
        cap = min(int(build.train_vecs.shape[0]), _COUNT_CAP)
        counts = np.empty(retrieved.shape[0], dtype=np.float64)
        chunk = max(1, min(_COUNT_CHUNK, (256 << 20) // max(1, 4 * cap)))
        for start in range(0, retrieved.shape[0], chunk):
            end = min(start + chunk, retrieved.shape[0])
            ids = np.asarray(build.index.ann(build.query_vecs[start:end], k=cap)).reshape(end - start, cap)
            counts[start:end] = np.count_nonzero(ids >= 0, axis=1)
        build.mrpt_count_saturated = int(np.count_nonzero(counts >= cap))  # type: ignore[attr-defined]
        stats = CandidateStats(
            mean=float(counts.mean()),
            minimum=float(counts.min()),
            maximum=float(counts.max()),
            mode=AVG_COMPUTATIONS_MODE_MRPT,
        )
        return stats, counts

    def _external_vector_payload_mb(self, canonical_vector_payload_mb: float) -> float:
        return canonical_vector_payload_mb  # the trees index into the corpus; vectors live outside the index file

    def _isolated_memory(self, *, exp_dir: Path, data_root: Path):
        del exp_dir, data_root
        return None  # the isolated probe loads FAISS indexes; MRPT reports in-process memory deltas

    def _evaluate_rows(self, **kwargs):
        row = super()._evaluate_rows(**kwargs)
        build = kwargs["build"]
        params = dict(getattr(build, "mrpt_params", {}))
        row.update(
            {
                "qps_batch_1_contract": "mrpt_end_to_end_batch_1",
                "qps_batch_256_contract": "mrpt_end_to_end_batch_256",
                "qps_native_batched_contract": "mrpt_end_to_end_batch_256",
                "mrpt_target_recall_at_10": int(kwargs["op_requested"]) / 100.0,
                "mrpt_n_trees": params.get("n_trees"),
                "mrpt_depth": params.get("depth"),
                "mrpt_votes": params.get("votes"),
                "mrpt_estimated_recall": params.get("estimated_recall"),
                "mrpt_estimated_qtime_s": params.get("estimated_qtime"),
                "mrpt_subset_s": params.get("subset_s"),
                "mrpt_candidate_count_cap": min(int(build.train_vecs.shape[0]), _COUNT_CAP),
                "mrpt_candidate_count_saturated_queries": int(getattr(build, "mrpt_count_saturated", 0)),
                "exact_distance_candidates": row.get("avg_computations"),
            }
        )
        return row


def _package_version() -> str | None:
    try:
        import importlib.metadata as md
        return md.version("mrpt")
    except Exception:
        return os.environ.get("MRPT_VERSION")
