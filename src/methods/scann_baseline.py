"""ScaNN (Guo et al., ICML 2020; SOAR: Sun et al., NeurIPS 2023) as a classical baseline for the qps campaign.

Uses Google's ``scann`` package (pip install --no-deps --target build/pydeps-scann scann). Configuration is
fixed in advance: a partition tree with ``num_leaves`` equal to the dataset's list count, anisotropic
asymmetric hashing ``score_ah(2, anisotropic_quantization_threshold=0.2)``, exact re-ranking of 256
candidates, and SOAR spilled assignment (``soar_lambda=1.5``, ``overretrieve_factor=2.0``) when this build
accepts it. The operating point is ``num_leaves_to_search``.

Rows report recall and QPS only. ScaNN does not expose how many candidates it scores, so every work
field is left empty (the add-on 2 check B5 exempts this method) rather than estimated. Batches of one
use ``search``; larger batches use ``search_batched`` (single-process, like the FAISS paths here).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from artifacts import ensure_dir, write_json
from console import banner, info
from measurement_contract import CandidateStats, TotalWork
from methods.faiss_baselines import FaissBaseline, FaissBuild, _normalize_if_cosine

SCANN_REORDER = 256
SCANN_AH_DIMS_PER_BLOCK = 2
SCANN_AH_THRESHOLD = 0.2
SCANN_SOAR_LAMBDA = 1.5
SCANN_OVERRETRIEVE = 2.0
MODE_NOT_REPORTED = "not_reported_scann"
_WORK_FIELDS = (
    "avg_computations", "avg_candidates", "computation_min", "computation_max",
    "candidates_before_prefilter", "candidates_after_prefilter", "exact_distance_candidates",
    "distance_scoring_equivalent_work", "work_scan", "work_routing", "work_tables", "work_total",
)


def _import_scann():
    try:
        import scann  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "ScaNN needs the scann package: pip install --no-deps --target build/pydeps-scann scann, "
            "then put build/pydeps-scann on PYTHONPATH (scripts/cell.sh and the Makefile do this)."
        ) from exc
    return scann


def _builder(scann, vectors: np.ndarray, k: int, leaves: int, sample: int, *, soar: bool):
    b = scann.scann_ops_pybind.builder(vectors, int(k), "dot_product")
    kwargs = dict(num_leaves=int(leaves), num_leaves_to_search=int(max(1, min(leaves, 10))), training_sample_size=int(sample))
    if soar:
        kwargs.update(soar_lambda=SCANN_SOAR_LAMBDA, overretrieve_factor=SCANN_OVERRETRIEVE)
    return (
        b.tree(**kwargs)
        .score_ah(SCANN_AH_DIMS_PER_BLOCK, anisotropic_quantization_threshold=SCANN_AH_THRESHOLD)
        .reorder(SCANN_REORDER)
        .build()
    )


class Scann(FaissBaseline):
    name = "ScaNN"
    index_kind = "scann"
    backend = "scann"
    use_soar = True  # SOAR spilled assignment, when this build accepts it

    def _build(self, train: np.ndarray, queries: np.ndarray, exp_dir: Path) -> FaissBuild:
        scann = _import_scann()
        train_vecs = np.ascontiguousarray(_normalize_if_cosine(train, self.cfg.metric), dtype=np.float32)
        query_vecs = np.ascontiguousarray(_normalize_if_cosine(queries, self.cfg.metric), dtype=np.float32)
        leaves = int(self.cfg.partitions)
        sample = min(int(train_vecs.shape[0]), int(self.cfg.train_samples))
        banner("method", f"{self.name} | dataset={self.cfg.dataset} | index=scann-tree-ah-reorder")
        info(f"train={train_vecs.shape[0]}, queries={query_vecs.shape[0]}, dim={train_vecs.shape[1]}, leaves={leaves}")
        t0 = time.perf_counter()
        soar, soar_error = bool(self.use_soar), None
        try:
            searcher = _builder(scann, train_vecs, self.cfg.k, leaves, sample, soar=soar)
        except Exception as exc:  # SOAR not supported by this build: documented fallback
            if not soar:
                raise
            soar, soar_error = False, f"{type(exc).__name__}: {exc}"
            searcher = _builder(scann, train_vecs, self.cfg.k, leaves, sample, soar=False)
        build_train_s = time.perf_counter() - t0
        staging = ensure_dir(exp_dir / "staging")
        serialized = False
        try:
            searcher.serialize(str(ensure_dir(staging / "scann")))
            serialized = True
        except Exception as exc:  # pragma: no cover
            info(f"  - ScaNN serialize unavailable: {exc}")
        write_json(
            staging / "scann_meta.json",
            {
                "method": self.name, "package": "scann", "package_version": _package_version(),
                "num_leaves": leaves, "training_sample_size": sample, "reorder": SCANN_REORDER,
                "score_ah": {"dims_per_block": SCANN_AH_DIMS_PER_BLOCK, "threshold": SCANN_AH_THRESHOLD},
                "soar": soar, "soar_lambda": SCANN_SOAR_LAMBDA if soar else None,
                "overretrieve_factor": SCANN_OVERRETRIEVE if soar else None,
                "soar_error": soar_error, "serialized": serialized, "build_s": build_train_s,
                "ntotal": int(train_vecs.shape[0]), "dim": int(train_vecs.shape[1]),
            },
        )
        build = FaissBuild(
            index=None, train_vecs=train_vecs, query_vecs=query_vecs, list_sizes=None,
            rerank_train=train_vecs, rerank_queries=query_vecs, rerank_train_sq_norms=None,
            build_train_s=build_train_s, build_add_s=0.0,
        )
        build.scann_searcher = searcher  # type: ignore[attr-defined]
        build.scann_soar = soar  # type: ignore[attr-defined]
        build.scann_leaves = leaves  # type: ignore[attr-defined]
        build.scann_to_search = 1  # type: ignore[attr-defined]
        return build

    def _set_operating_point(self, build: FaissBuild, value: int) -> tuple[str, int, int]:
        requested = int(value)
        effective = max(1, min(requested, int(build.scann_leaves)))  # type: ignore[attr-defined]
        build.scann_to_search = effective  # type: ignore[attr-defined]
        return "num_leaves_to_search", requested, effective

    def _query(self, *, build, train, queries, batch_size: int, query_limit: int | None = None):
        del train, queries
        count = int(build.query_vecs.shape[0])
        if query_limit is not None:
            count = min(count, max(0, int(query_limit)))
        qv = build.query_vecs[:count]
        k = int(self.cfg.k)
        searcher, leaves = build.scann_searcher, int(build.scann_to_search)  # type: ignore[attr-defined]
        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        for start in range(0, count, int(batch_size)):
            end = min(start + int(batch_size), count)
            if end - start == 1:
                ids, _ = searcher.search(qv[start], final_num_neighbors=k, leaves_to_search=leaves)
                ids = np.asarray(ids).reshape(1, -1)
            else:
                ids, _ = searcher.search_batched(qv[start:end], final_num_neighbors=k, leaves_to_search=leaves)
                ids = np.asarray(ids)
            out = np.full((end - start, k), -1, dtype=np.int32)
            out[:, : ids.shape[1]] = ids[:, :k]
            parts.append(out)
        retrieved = np.concatenate(parts, axis=0) if parts else np.empty((0, k), dtype=np.int32)
        return retrieved, time.perf_counter() - t0, 0.0, None, None

    def _candidate_accounting(self, *, build, op_effective, retrieved, hnsw_ndis_total):
        del build, op_effective, retrieved, hnsw_ndis_total
        nan = float("nan")
        return CandidateStats(mean=nan, minimum=nan, maximum=nan, mode=MODE_NOT_REPORTED), None

    def _total_work(self, dimension, candidate_stats, exact_rerank_work, nprobe):
        # No work model for ScaNN (context only): the row carries NaN, which _evaluate_rows empties.
        del dimension, candidate_stats, exact_rerank_work, nprobe
        nan = float("nan")
        return TotalWork(nan, nan, nan, "not modelled (ScaNN)", "not modelled (ScaNN)", comparable=False)

    def _external_vector_payload_mb(self, canonical_vector_payload_mb: float) -> float:
        return 0.0  # the serialized searcher holds the vectors it re-ranks with

    def _isolated_memory(self, *, exp_dir: Path, data_root: Path):
        del exp_dir, data_root
        return None

    def _evaluate_rows(self, **kwargs):
        row = super()._evaluate_rows(**kwargs)
        build = kwargs["build"]
        for key in _WORK_FIELDS:
            row[key] = None
        row["work_comparable"] = False
        row["work_routing_rule"] = row["work_table_rule"] = "not modelled (ScaNN)"
        row["avg_computations_mode"] = row["avg_candidates_mode"] = MODE_NOT_REPORTED
        row["distance_scoring_equivalent_mode"] = MODE_NOT_REPORTED
        row.update(
            {
                "qps_batch_1_contract": "scann_end_to_end_batch_1",
                "qps_batch_256_contract": "scann_end_to_end_batch_256",
                "qps_native_batched_contract": "scann_end_to_end_batch_256",
                "scann_num_leaves": int(build.scann_leaves),
                "scann_num_leaves_to_search": int(kwargs["op_effective"]),
                "scann_reorder": SCANN_REORDER,
                "scann_soar": bool(build.scann_soar),
            }
        )
        # The base class wrote the operating-point file before these overrides; rewrite it.
        write_json(Path(row["experiment_dir"]) / "operating_points" / f"{row['operating_point_id']}.json", row)
        return row


def _package_version() -> str | None:
    try:
        import importlib.metadata as md
        return md.version("scann")
    except Exception:
        return None


class ScannNoSoar(Scann):
    """Same settings as ``Scann`` without SOAR (the spilled assignment mirrors the copies factor of the L-IVF grid)."""

    name = "ScaNN-NoSOAR"
    use_soar = False
