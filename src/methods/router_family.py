from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.cluster import MiniBatchKMeans
from sklearn.utils import murmurhash3_32

from artifacts import ensure_dir, write_csv, write_json, write_per_query_recall
from console import banner, info, print_table
from datasets import LearnedDataset, load_learned_dataset
from index_manifest import write_index_manifest
from measurement_contract import (
    AVG_COMPUTATIONS_MODE_ROUTER,
    AVG_COMPUTATIONS_MODE_PQ_CASCADE,
    BALANCED_FIXED_PROBE_BY_DATASET,
    BENCHMARK_BATCH_1,
    BENCHMARK_BATCH_256,
    INDEX_OVERHEAD_MODE,
    QUERY_MEM_MODE_ISOLATED,
    QUERY_MEM_MODE_IN_PROCESS,
    TIMING_TRIALS,
    WARMUP_QUERIES,
    TotalWork,
    distance_scoring_equivalent_work,
    per_query_recall_profile,
    per_query_recalls,
    recall_at_k,
    recall_profile,
    serving_payload_metrics,
    summarize_timing_trials,
    table_work_precomputed_residual,
    timing_contract_metrics,
    routing_work_centroid,
    routing_work_mlp,
    total_work_equivalent,
)
from pq import (
    FaissPQEngine,
    packed_code_size,
    pad_to_m,
)
from presets import DATASETS

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None  # type: ignore[assignment]

_search_livfpq_batch_native: Callable[..., tuple] | None = None
_search_livfpq_codes_batch_native: Callable[..., tuple] | None = None
_CPP_IMPORT_ERROR: Exception | None = None
_MISSING_CPP_SYMBOLS: tuple[str, ...] = ()

try:
    import livfpq_native as _cpp_ops

    _adc_score_native = getattr(_cpp_ops, "adc_score_cpp", None)
    _collect_candidates_native = getattr(_cpp_ops, "collect_candidates_cpp", None)
    _search_livfpq_batch_native = getattr(_cpp_ops, "search_livfpq_batch_cpp", None)
    _search_livfpq_codes_batch_native = getattr(
        _cpp_ops, "search_livfpq_codes_batch_cpp", None
    )
    _search_exact_batch_native = getattr(_cpp_ops, "search_exact_batch_cpp", None)
    _MISSING_CPP_SYMBOLS = tuple(
        name
        for name, value in {
            "adc_score_cpp": _adc_score_native,
            "collect_candidates_cpp": _collect_candidates_native,
            "search_livfpq_batch_cpp": _search_livfpq_batch_native,
            "search_livfpq_codes_batch_cpp": _search_livfpq_codes_batch_native,
            "search_exact_batch_cpp": _search_exact_batch_native,
        }.items()
        if value is None
    )
    _HAS_NATIVE_OPS = not _MISSING_CPP_SYMBOLS
    _NATIVE_BACKEND = "cpp" if _HAS_NATIVE_OPS else "incomplete_cpp"
except ImportError as exc:  # pragma: no cover
    _adc_score_native = None
    _collect_candidates_native = None
    _search_livfpq_batch_native = None
    _search_livfpq_codes_batch_native = None
    _search_exact_batch_native = None
    _CPP_IMPORT_ERROR = exc
    _HAS_NATIVE_OPS = False
    _NATIVE_BACKEND = "missing_cpp"

try:
    import numba  # type: ignore
    from numba import njit  # type: ignore

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    numba = None  # type: ignore[assignment]
    njit = None  # type: ignore[assignment]
    _HAS_NUMBA = False


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            rss_pages = int(handle.readline().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return (rss_pages * page_size) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _base_vector_payload_mb(bundle: LearnedDataset) -> float:
    """Size of one canonical float32 corpus-vector store."""
    n, d = bundle.index_train.shape
    return float(n) * float(d) * 4.0 / (1024.0 * 1024.0)

def _requires_full_vectors(cfg: RouterConfig) -> bool:
    """Whether the serving path dereferences raw corpus vectors."""

    return not (cfg.pq_enabled and not cfg.exact_rerank_enabled)



def _require_cpp_backend(feature: str) -> None:
    if _HAS_NATIVE_OPS:
        return
    if _CPP_IMPORT_ERROR is not None:
        detail = f" import failed: {_CPP_IMPORT_ERROR}"
    elif _MISSING_CPP_SYMBOLS:
        detail = f" missing symbols: {', '.join(_MISSING_CPP_SYMBOLS)}"
    else:
        detail = ""
    raise RuntimeError(
        f"LIVF+PQ {feature} requires the C++ backend; no Python/Cython fallback is allowed."
        f"{detail} Build it with `pip install -e .` (or `cmake --build build`)."
    )


def _fused_prefilter_enabled(cfg: RouterConfig) -> bool:
    return bool(cfg.pq_prefilter_fused) and _search_livfpq_batch_native is not None


def _fused_prefilter_mode(cfg: RouterConfig) -> str:
    if _fused_prefilter_enabled(cfg):
        return "query"
    if not cfg.pq_prefilter_fused:
        return "disabled_by_config"
    return "unavailable_cpp"


def _auto_pq_m(dim: int, target_dsub: int = 4) -> int:
    """Choose the number of PQ subquantizers from vector dimensionality.

    The LIVF+PQ variants keep the target subvector width roughly stable
    across datasets instead of hardcoding one global ``pq_m``.  Exact divisors
    are preferred so every subquantizer sees the same number of dimensions and
    FAISS does not have to rely on padding for common benchmark shapes.
    """
    best = max(1, dim // target_dsub)
    # Try to find an exact divisor of dim near the target
    for m in range(best, 0, -1):
        if dim % m == 0:
            return m
    return best


def _prefilter_subquantizers_for(pq_m: int) -> int:
    """Prefix length for the difficulty-aware PQ prefilter.

    Half the subquantizers, clamped to [8, 32]. The fused C++ path builds full
    ADC tables once and resumes final scoring from the prefix partial sum, so
    a longer prefix costs almost nothing extra while making the keep decision
    materially more faithful for high-``pq_m`` indexes (e.g. GIST at pq_m=96,
    where the previous fixed prefix of 8 covered under a tenth of the code).
    """
    return max(1, min(max(8, int(pq_m) // 2), 32, int(pq_m)))


def _estimate_pq_storage_mb(*, n: int, dim: int, pq_m: int, pq_bits: int) -> dict[str, float]:
    """Estimate PQ storage with packed sub-byte code streams."""
    pq_m = max(1, int(pq_m))
    pq_bits = max(1, int(pq_bits))
    d_pad = int(np.ceil(float(dim) / float(pq_m)) * pq_m)
    centroids = 0.0
    code_bytes_per_vector = packed_code_size(pq_m, pq_bits)
    code_mb = float(n * code_bytes_per_vector) / (1024.0 * 1024.0)
    codebook_mb = float(pq_m * (2**pq_bits) * (d_pad // pq_m) * 4) / (1024.0 * 1024.0)
    total_mb = code_mb + codebook_mb + centroids
    return {
        "estimated_pq_code_bytes_per_vector": float(code_bytes_per_vector),
        "estimated_pq_codes_mb": code_mb,
        "estimated_pq_codebooks_mb": codebook_mb,
        "estimated_pq_storage_mb": total_mb,
        "estimated_d_pad": float(d_pad),
    }


def _candidate_pq_ms(dim: int, auto_m: int, configured: tuple[int, ...]) -> list[int]:
    raw = set(int(x) for x in configured if int(x) > 0)
    raw.update({16, 24, 25, 32, 48, 64, 96, 128, int(auto_m)})
    candidates = sorted(m for m in raw if m <= max(int(auto_m), 16))
    if not candidates:
        return [max(1, int(auto_m))]
    # Exact divisors avoid padding when possible; keep padded candidates because
    # they are useful for small dimensions such as d=100.
    return candidates


def _memory_aware_pq_m(
    *,
    dataset: str,
    pq_bits: int,
    target_dsub: int,
    max_pq_m: int | None,
    memory_budget_mb: float | None,
    candidates: tuple[int, ...],
) -> tuple[int, dict[str, object]]:
    spec = DATASETS[dataset]
    auto_m = _auto_pq_m(spec.dim, target_dsub=target_dsub)
    # Byte-budgeted planner (DASFAA rerun): no subquantizer-count cap unless one is asked for; the planner's
    # own request (d/4, a divisor of d) is served. The submitted 96 cap left GIST at 40% of its plan.
    cap = int(max_pq_m) if max_pq_m is not None else int(auto_m)
    feasible: list[tuple[int, dict[str, float]]] = []
    rejected: list[dict[str, object]] = []
    for m in _candidate_pq_ms(spec.dim, auto_m, candidates):
        estimate = _estimate_pq_storage_mb(
            n=spec.indexed_size,
            dim=spec.dim,
            pq_m=m,
            pq_bits=pq_bits,
        )
        reason = None
        if m > cap:
            reason = "above_pq_m_cap"
        elif memory_budget_mb is not None and estimate["estimated_pq_storage_mb"] > float(memory_budget_mb):
            reason = "above_memory_budget"
        if reason is None:
            feasible.append((m, estimate))
        else:
            rejected.append({"pq_m": m, "reason": reason, **estimate})
    if feasible:
        selected_m, selected_estimate = max(feasible, key=lambda item: item[0])
    else:
        selected_m = min(auto_m, cap)
        selected_estimate = _estimate_pq_storage_mb(
            n=spec.indexed_size,
            dim=spec.dim,
            pq_m=selected_m,
            pq_bits=pq_bits,
        )
    payload: dict[str, object] = {
        "pq_m_strategy": "memory_aware",
        "dataset": dataset,
        "dim": int(spec.dim),
        "indexed_size": int(spec.indexed_size),
        "target_dsub": int(target_dsub),
        "auto_pq_m": int(auto_m),
        "selected_pq_m": int(selected_m),
        "pq_m_cap": int(cap),
        "memory_budget_mb": memory_budget_mb,
        "pq_bits": int(pq_bits),
        "feasible_pq_m": [int(m) for m, _ in feasible],
        "rejected_pq_m": rejected,
        **selected_estimate,
    }
    return int(selected_m), payload


def _planner_metadata_from_config(cfg: RouterConfig) -> dict[str, object] | None:
    if not cfg.pq_enabled or cfg.pq_m_strategy == "fixed":
        return None
    if cfg.pq_m_strategy == "memory_aware":
        _, payload = _memory_aware_pq_m(
            dataset=cfg.dataset,
            pq_bits=cfg.pq_bits,
            target_dsub=cfg.planner_target_dsub,
            max_pq_m=cfg.pq_m_max,
            memory_budget_mb=cfg.pq_m_memory_budget_mb,
            candidates=cfg.pq_m_candidates,
        )
        payload.update(
            {
                "method": cfg.method,
                "adaptive_keep_enabled": bool(cfg.adaptive_keep_enabled),
                "difficulty_keep_enabled": bool(cfg.difficulty_keep_enabled),
                "adaptive_keep_min_fraction": float(cfg.adaptive_keep_min_fraction),
                "adaptive_keep_max_fraction": float(cfg.adaptive_keep_max_fraction),
            }
        )
        return payload
    spec = DATASETS[cfg.dataset]
    estimate = _estimate_pq_storage_mb(
        n=spec.indexed_size,
        dim=spec.dim,
        pq_m=cfg.pq_m,
        pq_bits=cfg.pq_bits,
    )
    return {
        "dataset": cfg.dataset,
        "method": cfg.method,
        "pq_m_strategy": cfg.pq_m_strategy,
        "selected_pq_m": int(cfg.pq_m),
        "auto_pq_m": int(_auto_pq_m(spec.dim, target_dsub=cfg.planner_target_dsub)),
        "pq_bits": int(cfg.pq_bits),
        "pq_m_cap": cfg.pq_m_max,
        "memory_budget_mb": cfg.pq_m_memory_budget_mb,
        "adaptive_keep_enabled": bool(cfg.adaptive_keep_enabled),
        "difficulty_keep_enabled": bool(cfg.difficulty_keep_enabled),
        "adaptive_keep_min_fraction": float(cfg.adaptive_keep_min_fraction),
        "adaptive_keep_max_fraction": float(cfg.adaptive_keep_max_fraction),
        **estimate,
    }


def _router_training_diagnostics(
    *,
    router_train: np.ndarray,
    weights: list[RouterWeights],
    init_assignments: np.ndarray,
    train_assignments: np.ndarray,
    ivf_list_ids: np.ndarray | None,
    cfg: RouterConfig,
) -> dict[str, float]:
    """Summarize training-time signals used by the LIVF+PQ planner.

    These diagnostics are computed from artifacts already produced during fit.
    They deliberately avoid held-out recall evaluation, so the planner stays a
    build-time policy rather than a validation sweep.
    """
    if not weights:
        return {}
    sample_n = min(4096, router_train.shape[0])
    rng = np.random.default_rng(cfg.seed)
    if sample_n < router_train.shape[0]:
        sample_idx = rng.choice(router_train.shape[0], size=sample_n, replace=False)
        sample = router_train[sample_idx].astype(np.float32, copy=False)
    else:
        sample = router_train.astype(np.float32, copy=False)

    entropy_sum = np.zeros(sample.shape[0], dtype=np.float32)
    top_prob_sum = np.zeros(sample.shape[0], dtype=np.float32)
    margin_sum = np.zeros(sample.shape[0], dtype=np.float32)
    for rep_weights in weights:
        logits = _router_forward(sample, rep_weights)
        entropy, top_prob = _softmax_entropy(logits)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted, dtype=np.float32)
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        top2 = np.partition(probs, kth=-2, axis=1)[:, -2:]
        top2.sort(axis=1)
        entropy_sum += entropy
        top_prob_sum += top_prob
        margin_sum += (top2[:, 1] - top2[:, 0]).astype(np.float32, copy=False)

    reps = max(len(weights), 1)
    entropy = entropy_sum / reps
    top_prob = top_prob_sum / reps
    margin = margin_sum / reps
    entropy_norm = entropy / max(float(np.log(max(cfg.index_partitions, 2))), 1e-6)

    movement = 0.0
    if init_assignments.shape == train_assignments.shape and train_assignments.size:
        movement = float(np.mean(init_assignments != train_assignments))

    bucket_cv = 0.0
    bucket_max_over_mean = 0.0
    if ivf_list_ids is not None and ivf_list_ids.size:
        counts = np.bincount(ivf_list_ids.astype(np.int64, copy=False), minlength=cfg.index_partitions).astype(
            np.float64,
            copy=False,
        )
        mean = float(np.mean(counts)) if counts.size else 0.0
        if mean > 0.0:
            bucket_cv = float(np.std(counts) / mean)
            bucket_max_over_mean = float(np.max(counts) / mean)

    return {
        "router_entropy_mean": float(np.mean(entropy)),
        "router_entropy_norm_mean": float(np.mean(entropy_norm)),
        "router_entropy_norm_p75": float(np.percentile(entropy_norm, 75)),
        "router_top1_prob_mean": float(np.mean(top_prob)),
        "router_top1_margin_mean": float(np.mean(margin)),
        "assignment_movement_fraction": movement,
        "bucket_cv": bucket_cv,
        "bucket_max_over_mean": bucket_max_over_mean,
    }


def _apply_diagnostic_planner(
    cfg: RouterConfig,
    diagnostics: dict[str, float],
) -> tuple[RouterConfig, dict[str, object]]:
    """Choose final PQ planner settings from training diagnostics."""
    memory_m, memory_payload = _memory_aware_pq_m(
        dataset=cfg.dataset,
        pq_bits=cfg.pq_bits,
        target_dsub=cfg.planner_target_dsub,
        max_pq_m=cfg.pq_m_max,
        memory_budget_mb=cfg.pq_m_memory_budget_mb,
        candidates=cfg.pq_m_candidates,
    )
    entropy = float(diagnostics.get("router_entropy_norm_mean", 0.0))
    movement = float(diagnostics.get("assignment_movement_fraction", 0.0))
    imbalance = min(1.0, max(0.0, (float(diagnostics.get("bucket_max_over_mean", 1.0)) - 1.0) / 3.0))
    diagnostic_difficulty = min(1.0, max(0.0, 0.50 * entropy + 0.30 * movement + 0.20 * imbalance))

    # The planner currently treats the memory-aware candidate as the upper
    # reliable point and uses training diagnostics to tune filtering behavior.
    # This preserves the best b6 planner result while making the choice explicit
    # and auditable from build-time signals.
    selected_m = int(memory_m)
    planned_cfg = replace(
        cfg,
        pq_m=selected_m,
        pq_m_strategy="diagnostic",
        pq_prefilter_subquantizers=_prefilter_subquantizers_for(selected_m),
    )
    payload: dict[str, object] = {
        **memory_payload,
        "pq_m_strategy": "diagnostic",
        "method": cfg.method,
        "selected_pq_m": selected_m,
        "diagnostic_difficulty": diagnostic_difficulty,
        "adaptive_keep_enabled": bool(planned_cfg.adaptive_keep_enabled),
        "difficulty_keep_enabled": bool(planned_cfg.difficulty_keep_enabled),
        "adaptive_keep_min_fraction": float(planned_cfg.adaptive_keep_min_fraction),
        "adaptive_keep_max_fraction": float(planned_cfg.adaptive_keep_max_fraction),
        "pq_prefilter_keep_fraction": float(planned_cfg.pq_prefilter_keep_fraction),
        "pq_prefilter_subquantizers": int(planned_cfg.pq_prefilter_subquantizers),
        "training_diagnostics": diagnostics,
    }
    return planned_cfg, payload


def _pq_reconstruction_diagnostics(
    *,
    index_train: np.ndarray,
    centroids: np.ndarray,
    list_ids: np.ndarray,
    pq_codes: np.ndarray,
    pq_engine: FaissPQEngine,
    pq_dim_perm: np.ndarray | None,
    cfg: RouterConfig,
) -> dict[str, float]:
    sample_n = min(4096, index_train.shape[0])
    rng = np.random.default_rng(cfg.seed + 17)
    if sample_n < index_train.shape[0]:
        sample_idx = rng.choice(index_train.shape[0], size=sample_n, replace=False)
    else:
        sample_idx = np.arange(index_train.shape[0])
    train_used = _normalize_if_cosine(index_train[sample_idx], cfg.metric)
    centroids_used = _normalize_if_cosine(centroids, cfg.metric)
    residuals = train_used - centroids_used[list_ids[sample_idx]]
    residuals_pad, _ = pad_to_m(residuals.astype(np.float32, copy=False), cfg.pq_m)
    if pq_dim_perm is not None:
        residuals_pad = residuals_pad[:, pq_dim_perm]
    decoded = pq_engine.decode_serving_codes(pq_codes[sample_idx]).astype(np.float32, copy=False)
    mse = float(np.mean((residuals_pad - decoded) ** 2))
    variance = float(np.mean(residuals_pad**2))
    distortion = float(mse / max(variance, 1e-12))
    prefix_ratio = float(min(cfg.pq_prefilter_subquantizers, cfg.pq_m) / max(cfg.pq_m, 1))
    prefix_ambiguity = min(1.0, max(0.0, 0.35 * distortion + 0.65 * (1.0 - prefix_ratio)))
    return {
        "pq_reconstruction_mse": mse,
        "pq_residual_variance": variance,
        "pq_distortion_ratio": distortion,
        "prefix_subquantizer_ratio": prefix_ratio,
        "prefix_pq_ambiguity": prefix_ambiguity,
    }


def _finalize_diagnostic_planner_after_pq(
    cfg: RouterConfig,
    planner_metadata: dict[str, object] | None,
    pq_diagnostics: dict[str, float],
) -> tuple[RouterConfig, dict[str, object] | None]:
    if planner_metadata is None:
        return cfg, None
    ambiguity = float(pq_diagnostics.get("prefix_pq_ambiguity", 0.0))
    updated_cfg = cfg
    if cfg.adaptive_keep_enabled and cfg.difficulty_keep_enabled:
        keep_min = min(0.55, max(float(cfg.adaptive_keep_min_fraction), 0.30 + 0.15 * ambiguity))
        keep_max = min(0.95, max(float(cfg.adaptive_keep_max_fraction), 0.82 + 0.12 * ambiguity))
        updated_cfg = replace(
            updated_cfg,
            adaptive_keep_min_fraction=keep_min,
            adaptive_keep_max_fraction=keep_max,
        )
    planner_metadata = {
        **planner_metadata,
        **pq_diagnostics,
        "adaptive_keep_min_fraction": float(updated_cfg.adaptive_keep_min_fraction),
        "adaptive_keep_max_fraction": float(updated_cfg.adaptive_keep_max_fraction),
        "pq_prefilter_keep_fraction": float(updated_cfg.pq_prefilter_keep_fraction),
        "pq_prefilter_subquantizers": int(updated_cfg.pq_prefilter_subquantizers),
    }
    return updated_cfg, planner_metadata


def _ensure_tf_graph():
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("TensorFlow is required for learned router training.") from exc
    if tf.executing_eagerly():
        tf.compat.v1.disable_eager_execution()
    return tf


@dataclass(frozen=True)
class RouterConfig:
    dataset: str
    method: str
    init_mode: str
    repetitions: int = 4
    partitions: int | None = None
    probe_depth: int = 10
    min_reps: int = 2
    # One deterministic top-100 ranking supports Recall@1/10/100.  Tiny unit
    # fixtures may explicitly lower k, but paper runs must leave this at 100.
    k: int = 100
    hidden: int = 512
    epochs: int = 20
    batch_size: int = 1024
    reassign_batch_size: int = 1024
    query_batch_size: int = 256
    learning_rate: float = 1e-3
    reassign_interval: int = 5
    top_k_reassign: int = 2
    drop_tail: bool = True
    weight_init: str = "truncated_normal"
    clamp_targets: bool = False
    label_smoothing: float = 0.0
    prepare_max_samples: int = 1_000_000
    prepare_k: int = 100
    ivf_train_samples: int = 200_000
    ivf_niter: int = 25
    ivf_permute_reps: bool = True
    exact_rerank_enabled: bool = True
    pq_enabled: bool = False
    pq_m: int = 16
    pq_bits: int = 8
    pq_train_samples: int = 200_000
    pq_prefilter_enabled: bool = False
    pq_prefilter_fused: bool = True
    pq_prefilter_subquantizers: int = 4
    pq_prefilter_keep_fraction: float = 0.5
    pq_prefilter_min_candidates: int = 256
    pq_subquantizer_reorder: bool = False
    pq_m_strategy: str = "fixed"
    pq_m_candidates: tuple[int, ...] = (16, 24, 25, 32, 48, 64, 96, 128)
    pq_m_max: int | None = None
    pq_m_memory_budget_mb: float | None = None
    planner_target_dsub: int = 4
    diagnostic_planner_enabled: bool = False
    adaptive_keep_enabled: bool = False
    difficulty_keep_enabled: bool = False
    adaptive_keep_min_fraction: float = 0.25
    adaptive_keep_max_fraction: float = 0.75
    pq_opq: bool = False
    assignment_strategy: str = "single"
    assignment_threshold: float = 0.9
    max_assignments: int = 1
    probing_strategy: str = "fixed"
    m_base: int = 5
    m_max: int = 50
    entropy_scale: float = 10.0
    entropy_scale_auto: bool = False  # auto-calibrate entropy_scale during fit()
    # Final run: calibrate the entropy scale at serving time for each operating point's m_base, on the cell's own
    # routing-entropy distribution over 2,000 router-training vectors (``staging/entropy_sample.npy``).
    entropy_scale_auto_serving: bool = False
    # Reviewer add-on. router_loss: "bce" (multi-label sigmoid, the method) or "softmax_ce"
    # (categorical cross-entropy on the normalised neighbour-list histogram). probing_signal:
    # "router" (softmax entropy of the MLP) or "geometric" (entropy of a softmax over squared
    # distances to the list centroids, quantile-matched to the router's entropy distribution).
    router_loss: str = "bce"
    probing_signal: str = "router"
    # Serving controls (checkpoint ablations). Defaults reproduce LIVF+PQ exactly.
    primary_assignment: str = "router_top1"  # also "capacity_capped", "kmeans"
    capacity_factor: float = 1.2  # cap = ceil(capacity_factor * N / B)
    capacity_candidates: int = 16  # lists considered per vector when capping
    probe_allocation: str = "formula"  # also "entropy_rank"
    rank_alpha: float = 0.5
    query_routing: str = "router"  # also "kmeans_centroids"
    copies_enabled: bool = True  # False only for NoCopiesSameLists
    # Geometric-recipe copy budget: when set, round(copy_fraction * N) points are spilled (None = the
    # budget L-IVF's confidence rule would spend on the same router).
    copy_fraction: float | None = None
    # Serve the router's argmax list as primary through the explicit-primary lookup (factorial cells).
    argmax_primaries: bool = False
    # Train a fresh router on the k-means lists and PQ state of the main LIVF+PQ checkpoint (no re-clustering).
    train_from_shared_init: bool = False
    # Router-training labels: "sample" = neighbours within the router sample (the add-on campaigns);
    # "full" = exact neighbours over the whole corpus (final run; list assignments then cover every corpus point).
    label_source: str = "sample"
    return_candidates_k: int | None = None
    seed: int = 0

    @property
    def metric(self) -> str:
        return DATASETS[self.dataset].metric

    @property
    def index_partitions(self) -> int:
        return int(self.partitions or DATASETS[self.dataset].partitions)


@dataclass
class RouterWeights:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray


@dataclass
class InitState:
    assignments: np.ndarray
    ivf_centroids: np.ndarray | None = None
    ivf_perms: np.ndarray | None = None
    ivf_inv_perms: np.ndarray | None = None


@dataclass
class FitState:
    exp_dir: Path
    weights: list[RouterWeights]
    lookups: list[tuple[np.ndarray, np.ndarray]]
    point_to_buckets: np.ndarray
    train_seconds: float
    index_seconds: float
    ivf_centroids: np.ndarray | None = None
    ivf_perms: np.ndarray | None = None
    ivf_inv_perms: np.ndarray | None = None
    ivf_list_ids: np.ndarray | None = None
    pq_codebooks: np.ndarray | None = None
    pq_codes: np.ndarray | None = None
    pq_engine: FaissPQEngine | None = None
    pq_dim_perm: np.ndarray | None = None
    calibrated_entropy_scale: float | None = None
    planner_metadata: dict[str, object] | None = None
    # Reviewer add-on: centroids, temperature and quantile map of the geometric probing signal.
    geo_signal: dict[str, np.ndarray] | None = None
    # Quantiles of the database-side router entropy (entropy-rank probe allocation).
    entropy_reference: np.ndarray | None = None
    # Entropies of the cell's own routing distribution on 2,000 router-training vectors (serving-time scale).
    entropy_sample: np.ndarray | None = None
    # Runtime-only cache of the k-means centroid router (centroids view, squared norms).
    kmeans_router: tuple[np.ndarray, np.ndarray] | None = None
    # Centroids of the served primary lists (geo view), NaN rows for empty lists; list_centroids routing.
    list_centroids: np.ndarray | None = None
    list_router: tuple[np.ndarray, np.ndarray] | None = None
    # Runtime-only cache for the native serving path (dim perm, precomputed
    # list/codebook ADC terms, metric-normalized centroids). Never persisted.
    adc_precompute: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class QueryResult:
    probe_depth: int
    recall_at_10: float
    avg_computations: float
    computation_min: float
    computation_max: float
    qps: float | None
    query_mem_delta_mb: float
    # Diagnostic fields (populated when evaluate(..., diagnostic=True))
    timing_breakdown: dict | None = None
    candidates_before_prefilter: float | None = None
    exact_rerank_count: float | None = None
    avg_keep_fraction: float | None = None
    avg_probe_count: float | None = None
    avg_prefix_ambiguity: float | None = None
    per_query: list[dict] | None = None
    recall_at_1: float | None = None
    recall_at_100: float | None = None
    # Process CPU consumed by the same serving interval used for ``qps``.
    # Ground-truth recall and diagnostic construction are intentionally
    # excluded so CPU work remains comparable with FAISS and LIRA.
    query_cpu_s: float | None = None


def _prepare_batches(n: int, batch_size: int, drop_tail: bool) -> tuple[int, list[int]]:
    train_limit = n - (n % batch_size) if drop_tail else n
    return train_limit, list(range(0, train_limit, batch_size))


def _topk_sorted(logits: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return np.argmax(logits, axis=1, keepdims=True).astype(np.int32, copy=False)
    part = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(logits, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    return np.take_along_axis(part, order, axis=1).astype(np.int32, copy=False)


def _top1_probabilities(logits: np.ndarray) -> np.ndarray:
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_shifted = np.exp(shifted, dtype=np.float32)
    return (np.max(exp_shifted, axis=1) / np.maximum(np.sum(exp_shifted, axis=1), 1e-12)).astype(
        np.float32,
        copy=False,
    )


def _softmax_entropy(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_shifted = np.exp(shifted, dtype=np.float32)
    probs = exp_shifted / np.maximum(np.sum(exp_shifted, axis=1, keepdims=True), 1e-12)
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
    return entropy.astype(np.float32, copy=False), np.max(probs, axis=1).astype(np.float32, copy=False)


def _adaptive_keep_fraction(
    *,
    entropy: float,
    probe_count: int,
    cfg: RouterConfig,
    m_cap: int,
    prefix_pq_ambiguity: float | None = None,
) -> float:
    return _adaptive_keep_components(
        entropy=entropy,
        probe_count=probe_count,
        cfg=cfg,
        m_cap=m_cap,
        prefix_pq_ambiguity=prefix_pq_ambiguity,
    )["keep_fraction"]


def _adaptive_keep_components_batch(
    *,
    entropy: np.ndarray,
    probe_counts: np.ndarray,
    cfg: RouterConfig,
    m_cap: int,
    prefix_pq_ambiguity: float | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized difficulty-aware keep policy over a query batch.

    Router difficulty blends normalized entropy with the realized probe
    budget; when a training-derived prefix-PQ ambiguity is available and
    difficulty keep is enabled, harder-to-prefilter indexes shift the keep
    range upward. Computed in float64 to match the scalar semantics exactly.
    """
    entropy = np.asarray(entropy, dtype=np.float64)
    probe_counts = np.asarray(probe_counts, dtype=np.float64)
    entropy_norm = entropy / max(float(np.log(max(cfg.index_partitions, 2))), 1e-6)
    if m_cap > cfg.m_base:
        probe_norm = (probe_counts - float(cfg.m_base)) / max(float(m_cap - cfg.m_base), 1.0)
    else:
        probe_norm = np.zeros_like(probe_counts)
    router_difficulty = np.clip(np.maximum(entropy_norm, probe_norm), 0.0, 1.0)
    if cfg.difficulty_keep_enabled and prefix_pq_ambiguity is not None:
        prefix_difficulty = min(1.0, max(0.0, float(prefix_pq_ambiguity)))
        blended = (
            0.70 * router_difficulty
            + 0.30 * prefix_difficulty
            + 0.15 * router_difficulty * prefix_difficulty
        )
        difficulty = np.minimum(np.maximum(router_difficulty, blended), 1.0)
    else:
        difficulty = router_difficulty
    lo = min(float(cfg.adaptive_keep_min_fraction), float(cfg.adaptive_keep_max_fraction))
    hi = max(float(cfg.adaptive_keep_min_fraction), float(cfg.adaptive_keep_max_fraction))
    keep_fraction = lo + (hi - lo) * difficulty
    return {
        "router_entropy": entropy,
        "router_entropy_norm": entropy_norm,
        "probe_norm": probe_norm,
        "router_difficulty": router_difficulty,
        "difficulty_score": difficulty,
        "keep_fraction": keep_fraction,
    }


def _adaptive_keep_components(
    *,
    entropy: float,
    probe_count: int,
    cfg: RouterConfig,
    m_cap: int,
    prefix_pq_ambiguity: float | None = None,
) -> dict[str, float]:
    batch = _adaptive_keep_components_batch(
        entropy=np.asarray([entropy], dtype=np.float64),
        probe_counts=np.asarray([probe_count], dtype=np.float64),
        cfg=cfg,
        m_cap=m_cap,
        prefix_pq_ambiguity=prefix_pq_ambiguity,
    )
    out = {key: float(value[0]) for key, value in batch.items()}
    out["prefix_pq_ambiguity"] = float(prefix_pq_ambiguity) if prefix_pq_ambiguity is not None else float("nan")
    return out


def _bucket_stats(list_ids: np.ndarray | None, partitions: int) -> dict[str, object] | None:
    if list_ids is None:
        return None
    counts = np.bincount(list_ids.astype(np.int64, copy=False), minlength=partitions).astype(np.float64, copy=False)
    mean = float(np.mean(counts)) if counts.size else 0.0
    return {
        "partitions": int(partitions),
        "non_empty_buckets": int(np.count_nonzero(counts)),
        "bucket_size_min": float(np.min(counts)) if counts.size else 0.0,
        "bucket_size_p50": float(np.percentile(counts, 50)) if counts.size else 0.0,
        "bucket_size_p95": float(np.percentile(counts, 95)) if counts.size else 0.0,
        "bucket_size_max": float(np.max(counts)) if counts.size else 0.0,
        "bucket_size_mean": mean,
        "bucket_imbalance_max_over_mean": float(np.max(counts) / mean) if mean > 0.0 else 0.0,
    }


def _router_forward(x: np.ndarray, weights: RouterWeights) -> np.ndarray:
    # One BLAS thread: with OPENBLAS_NUM_THREADS=32 the pool's workers spin between router calls and
    # burned ~10 ms of CPU per query in the submitted campaign without making routing faster.
    with threadpool_limits(limits=1, user_api="blas"):
        hidden = np.maximum(x @ weights.W1 + weights.b1, 0.0).astype(np.float32, copy=False)
        return (hidden @ weights.W2 + weights.b2).astype(np.float32, copy=False)


def _selector_probe_counts(
    entropy_avg: np.ndarray,
    *,
    partitions: int,
    m_base: int,
    m_cap: int,
    entropy_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized router entropy to a per-query probe budget.

    m(q) = clip(floor(m_base + lambda * (exp(Hnorm) - 1)), m_base, m_cap)

    IMPORTANT — m_cap is NOT a free knob. Normalized entropy is bounded,
    Hnorm = H / log(B) <= 1, so the schedule has a hard ceiling:

        m(q) <= m_base + lambda * (e - 1)  ~=  m_base + 1.718 * lambda

    Any m_cap above that ceiling can never bind and is silently inert. With
    the historical hand-set schedule (m_base=5, lambda=10) the ceiling is
    ~22.2 probes, which is why the former "m_max=80" variants probed
    identically to m_max=10 plus tail. Conversely, with the auto-calibrated
    scale lambda = m_base / (exp(Hnorm_p75) - 1), the ceiling becomes
    m_base * (1 + (e-1)/(exp(Hnorm_p75)-1)), i.e. it depends on the measured
    entropy distribution. Choose m_cap at or below the ceiling implied by the
    effective lambda, or the configured cap misdescribes the method.
    """
    entropy_norm = np.clip(entropy_avg / max(np.log(float(partitions)), 1e-12), 0.0, None).astype(
        np.float32,
        copy=False,
    )
    probe_counts = np.floor(float(m_base) + float(entropy_scale) * (np.exp(entropy_norm) - 1.0)).astype(np.int32)
    probe_counts = np.clip(probe_counts, int(m_base), int(m_cap))
    return entropy_norm, probe_counts


def _calibrate_entropy_scale(
    entropies: np.ndarray,
    *,
    partitions: int,
    m_base: int,
    target_probes_p75: float | None = None,
) -> float:
    """Find entropy_scale so that the p75-entropy query gets ~target_probes_p75 probes.

    Default target is m_base * 2, anchoring the adaptive range to [m_base, ~2*m_base] for
    typical queries while still allowing much higher counts for true outliers.
    """
    if target_probes_p75 is None:
        target_probes_p75 = float(m_base * 2)
    log_p = max(np.log(float(partitions)), 1e-12)
    e_norm = np.clip(entropies / log_p, 0.0, None)
    p75 = float(np.percentile(e_norm, 75))
    denom = np.exp(p75) - 1.0
    if denom < 1e-8:
        return 5.0  # fallback if entropy is near zero
    return float((target_probes_p75 - m_base) / denom)


def _normalize_if_cosine(arr: np.ndarray, metric: str) -> np.ndarray:
    if str(metric).lower() != "cosine":
        return arr.astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def _exact_scores_for_ids(
    *,
    train_view: np.ndarray,
    train_sq_norms: np.ndarray | None,
    query_vec: np.ndarray,
    ids: np.ndarray,
    metric: str,
) -> np.ndarray:
    metric_key = str(metric).lower()
    if metric_key == "cosine":
        return train_view[ids] @ query_vec
    if metric_key == "l2":
        q_norm = float(np.dot(query_vec, query_vec))
        return -(train_sq_norms[ids] + q_norm - 2.0 * (train_view[ids] @ query_vec))
    return train_view[ids] @ query_vec


def _query_buffer(
    *,
    index_full_dataset: bool,
    n_points: int,
    repetitions: int,
    probe_depth: int,
    partitions: int,
    min_reps: int,
    k: int,
) -> tuple[int, int]:
    raw = int(2 * repetitions * n_points * probe_depth / (partitions * max(min_reps, 1)))
    if index_full_dataset:
        aligned = 1024 * (raw // 1024)
        return raw, max(aligned, k)
    return raw, max(1024, int(raw * 2), k)


def _build_inverted(assign: np.ndarray, partitions: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(assign, minlength=partitions).astype(np.int64, copy=False)
    offsets = np.zeros(partitions + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    ids = np.argsort(assign, kind="stable").astype(np.int32, copy=False)
    return offsets, ids


def _build_inverted_multi(ids: np.ndarray, assign: np.ndarray, partitions: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(assign, minlength=partitions).astype(np.int64, copy=False)
    offsets = np.zeros(partitions + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    # Canonical posting order: by list, then by point id, whatever order the copies were appended in. Cells that
    # build the same lists (the L-IVF rule through different code paths) then hold byte-identical postings.
    order = np.lexsort((ids, assign)).astype(np.int64, copy=False)
    return offsets, ids[order].astype(np.int32, copy=False)


def _write_training_artifacts(
    exp_dir: Path,
    cfg: RouterConfig,
    weights: list[RouterWeights],
    lookups: list[tuple[np.ndarray, np.ndarray]],
    point_to_buckets: np.ndarray,
    train_assignments: np.ndarray,
    train_seconds: float,
    index_seconds: float,
    *,
    ivf_centroids: np.ndarray | None = None,
    ivf_perms: np.ndarray | None = None,
    ivf_inv_perms: np.ndarray | None = None,
    ivf_list_ids: np.ndarray | None = None,
    pq_codebooks: np.ndarray | None = None,
    pq_codes: np.ndarray | None = None,
    pq_dim_perm: np.ndarray | None = None,
    calibrated_entropy_scale: float | None = None,
    planner_metadata: dict[str, object] | None = None,
) -> None:
    models_dir = ensure_dir(exp_dir / "models")
    lookups_dir = ensure_dir(exp_dir / "staging" / "lookups")
    staging_dir = ensure_dir(exp_dir / "staging")
    write_json(
        exp_dir / "config.json",
        {
            "method": cfg.method,
            "backend": "tensorflow",
            **asdict(cfg),
        },
    )
    np.savez(
        models_dir / "router_weights.npz",
        W1=np.stack([w.W1 for w in weights], axis=0),
        b1=np.stack([w.b1 for w in weights], axis=0),
        W2=np.stack([w.W2 for w in weights], axis=0),
        b2=np.stack([w.b2 for w in weights], axis=0),
    )
    np.save(staging_dir / "assignments.npy", train_assignments.astype(np.int32, copy=False))
    # The list every point held after the last reassignment round (what "lists as trained" serves).
    np.save(staging_dir / "final_assignment.npy", train_assignments[0].astype(np.int32, copy=False))
    np.save(staging_dir / "point_to_buckets.npy", point_to_buckets.astype(np.int32, copy=False))
    if ivf_centroids is not None:
        np.save(staging_dir / "ivf_centroids.npy", ivf_centroids.astype(np.float32, copy=False))
    if ivf_perms is not None:
        np.save(staging_dir / "ivf_permutations.npy", ivf_perms.astype(np.int32, copy=False))
    if ivf_inv_perms is not None:
        np.save(staging_dir / "ivf_inv_permutations.npy", ivf_inv_perms.astype(np.int32, copy=False))
    if ivf_list_ids is not None:
        np.save(staging_dir / "ivf_list_ids_index.npy", ivf_list_ids.astype(np.int32, copy=False))
    if pq_codebooks is not None:
        np.save(staging_dir / "pq_codebooks.npy", pq_codebooks.astype(np.float32, copy=False))
    if pq_dim_perm is not None:
        np.save(staging_dir / "pq_dim_perm.npy", pq_dim_perm.astype(np.int32, copy=False))
    if pq_codes is not None:
        np.save(staging_dir / "pq_codes.npy", pq_codes.astype(np.uint8, copy=False))
        write_json(
            staging_dir / "pq_metadata.json",
            {
                "pq_m": int(cfg.pq_m),
                "pq_bits": int(cfg.pq_bits),
                "pq_code_shape": [int(x) for x in pq_codes.shape],
                "pq_code_storage": "uint8_matrix" if int(cfg.pq_bits) == 8 else "faiss_lsb_packed",
                "pq_code_bytes_per_vector": int(pq_codes.shape[1]) if pq_codes.ndim == 2 else None,
                "pq_unpacked_code_bytes_per_vector": int(cfg.pq_m),
            },
        )
    for rep, (offsets, ids) in enumerate(lookups):
        np.save(lookups_dir / f"rep{rep}_offsets.npy", offsets.astype(np.int64, copy=False))
        np.save(lookups_dir / f"rep{rep}_ids.npy", ids.astype(np.int32, copy=False))
    write_json(
        exp_dir / "train_metrics.json",
        {
            "dataset": cfg.dataset,
            "method": cfg.method,
            "train_s": train_seconds,
            "full_index_lookup_s": index_seconds,
            "calibrated_entropy_scale": calibrated_entropy_scale,
            "effective_entropy_scale": (
                calibrated_entropy_scale if calibrated_entropy_scale is not None else float(cfg.entropy_scale)
            ),
        },
    )
    if planner_metadata is not None:
        write_json(exp_dir / "planner_choices.json", planner_metadata)
        write_json(
            exp_dir / "memory_breakdown.json",
            {
                "dataset": cfg.dataset,
                "method": cfg.method,
                "pq_enabled": bool(cfg.pq_enabled),
                "pq_m": int(cfg.pq_m),
                "pq_bits": int(cfg.pq_bits),
                **planner_metadata,
            },
        )
    stats = _bucket_stats(ivf_list_ids, cfg.index_partitions)
    if stats is not None:
        write_json(exp_dir / "bucket_stats.json", stats)
    write_index_manifest(exp_dir)


def _load_fit_state(exp_dir: Path, cfg: RouterConfig) -> FitState:
    payload = np.load(exp_dir / "models" / "router_weights.npz")
    weights: list[RouterWeights] = []
    for rep in range(payload["W1"].shape[0]):
        weights.append(
            RouterWeights(
                W1=payload["W1"][rep].astype(np.float32, copy=False),
                b1=payload["b1"][rep].astype(np.float32, copy=False),
                W2=payload["W2"][rep].astype(np.float32, copy=False),
                b2=payload["b2"][rep].astype(np.float32, copy=False),
            )
        )
    lookups: list[tuple[np.ndarray, np.ndarray]] = []
    lookups_dir = exp_dir / "staging" / "lookups"
    for rep in range(cfg.repetitions):
        offsets = np.load(lookups_dir / f"rep{rep}_offsets.npy").astype(np.int64, copy=False)
        ids = np.load(lookups_dir / f"rep{rep}_ids.npy").astype(np.int32, copy=False)
        lookups.append((offsets, ids))
    point_to_buckets = np.load(exp_dir / "staging" / "point_to_buckets.npy").astype(np.int32, copy=False)
    staging_dir = exp_dir / "staging"
    metrics_path = exp_dir / "train_metrics.json"
    train_seconds = 0.0
    index_seconds = 0.0
    calibrated_entropy_scale = None
    planner_metadata = None
    if metrics_path.exists():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            train_seconds = float(payload.get("train_s", 0.0))
            index_seconds = float(payload.get("full_index_lookup_s", 0.0))
            if payload.get("calibrated_entropy_scale") is not None:
                calibrated_entropy_scale = float(payload["calibrated_entropy_scale"])
        except Exception:
            train_seconds = 0.0
            index_seconds = 0.0
    planner_path = exp_dir / "planner_choices.json"
    if planner_path.exists():
        try:
            planner_metadata = json.loads(planner_path.read_text(encoding="utf-8"))
        except Exception:
            planner_metadata = None
    return FitState(
        exp_dir=exp_dir,
        weights=weights,
        lookups=lookups,
        point_to_buckets=point_to_buckets,
        train_seconds=train_seconds,
        index_seconds=index_seconds,
        ivf_centroids=(
            np.load(staging_dir / "ivf_centroids.npy").astype(np.float32, copy=False)
            if (staging_dir / "ivf_centroids.npy").exists()
            else None
        ),
        ivf_perms=(
            np.load(staging_dir / "ivf_permutations.npy").astype(np.int32, copy=False)
            if (staging_dir / "ivf_permutations.npy").exists()
            else None
        ),
        ivf_inv_perms=(
            np.load(staging_dir / "ivf_inv_permutations.npy").astype(np.int32, copy=False)
            if (staging_dir / "ivf_inv_permutations.npy").exists()
            else None
        ),
        ivf_list_ids=(
            np.load(staging_dir / "ivf_list_ids_index.npy").astype(np.int32, copy=False)
            if (staging_dir / "ivf_list_ids_index.npy").exists()
            else None
        ),
        pq_codebooks=(
            np.load(staging_dir / "pq_codebooks.npy").astype(np.float32, copy=False)
            if (staging_dir / "pq_codebooks.npy").exists()
            else None
        ),
        pq_codes=(
            np.load(staging_dir / "pq_codes.npy").astype(np.uint8, copy=False)
            if (staging_dir / "pq_codes.npy").exists()
            else None
        ),
        pq_dim_perm=(
            np.load(staging_dir / "pq_dim_perm.npy").astype(np.int32, copy=False)
            if (staging_dir / "pq_dim_perm.npy").exists()
            else None
        ),
        pq_engine=(
            FaissPQEngine.from_codebooks(
                np.load(staging_dir / "pq_codebooks.npy").astype(np.float32, copy=False),
                cfg.pq_bits,
                opq_matrix=(
                    np.load(exp_dir / "opq_matrix.npy").astype(np.float32, copy=False)
                    if (exp_dir / "opq_matrix.npy").exists()
                    else None
                ),
            )
            if (staging_dir / "pq_codebooks.npy").exists()
            else None
        ),
        calibrated_entropy_scale=calibrated_entropy_scale,
        planner_metadata=planner_metadata,
        geo_signal=_load_geo_signal(staging_dir, cfg),
        entropy_reference=(
            np.load(staging_dir / "entropy_reference.npz")["quantiles"]
            if (staging_dir / "entropy_reference.npz").exists()
            else None
        ),
        list_centroids=(
            np.load(staging_dir / "list_centroids.npy")
            if (staging_dir / "list_centroids.npy").exists()
            else None
        ),
        entropy_sample=(
            np.load(staging_dir / "entropy_sample.npy")
            if (staging_dir / "entropy_sample.npy").exists()
            else None
        ),
    )


def _load_router_checkpoint(
    checkpoint_dir: Path,
    cfg: RouterConfig,
) -> tuple[list[RouterWeights], np.ndarray, InitState, dict[str, float], dict[str, object]]:
    """Load only the build state shared by causal router ablations.

    PQ codebooks, postings, and materialization are deliberately *not* loaded:
    each ablation rebuilds those artifacts under its named policy while using
    byte-identical router weights and IVF centroids.  This prevents a nominal
    serving/materialization ablation from becoming a second stochastic router
    training run.
    """

    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "models" / "router_weights.npz"
    assignments_path = checkpoint_dir / "staging" / "assignments.npy"
    if not config_path.exists() or not weights_path.exists() or not assignments_path.exists():
        raise FileNotFoundError(f"Incomplete router checkpoint: {checkpoint_dir}")
    source_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    checks = {
        "dataset": cfg.dataset,
        "seed": int(cfg.seed),
        "repetitions": int(cfg.repetitions),
        "hidden": int(cfg.hidden),
    }
    for key, expected in checks.items():
        actual = source_cfg.get(key)
        if actual != expected:
            raise ValueError(
                f"Router checkpoint mismatch for {key}: expected {expected!r}, got {actual!r} "
                f"from {checkpoint_dir}"
            )

    blob = np.load(weights_path)
    weights = [
        RouterWeights(
            W1=blob["W1"][rep].astype(np.float32, copy=False),
            b1=blob["b1"][rep].astype(np.float32, copy=False),
            W2=blob["W2"][rep].astype(np.float32, copy=False),
            b2=blob["b2"][rep].astype(np.float32, copy=False),
        )
        for rep in range(blob["W1"].shape[0])
    ]
    train_assignments = np.load(assignments_path).astype(np.int32, copy=False)
    staging = checkpoint_dir / "staging"
    init_state = InitState(
        assignments=train_assignments.copy(),
        ivf_centroids=(
            np.load(staging / "ivf_centroids.npy").astype(np.float32, copy=False)
            if (staging / "ivf_centroids.npy").exists()
            else None
        ),
        ivf_perms=(
            np.load(staging / "ivf_permutations.npy").astype(np.int32, copy=False)
            if (staging / "ivf_permutations.npy").exists()
            else None
        ),
        ivf_inv_perms=(
            np.load(staging / "ivf_inv_permutations.npy").astype(np.int32, copy=False)
            if (staging / "ivf_inv_permutations.npy").exists()
            else None
        ),
    )
    train_metrics_path = checkpoint_dir / "train_metrics.json"
    source_timings: dict[str, float] = {}
    if train_metrics_path.exists():
        payload = json.loads(train_metrics_path.read_text(encoding="utf-8"))
        for key in (
            "initialization_s",
            "router_train_s",
            "train_s",
            "index_build_compute_s",
            "artifact_write_s",
            "build_total_s",
        ):
            if payload.get(key) is not None:
                source_timings[key] = float(payload[key])
    return weights, train_assignments, init_state, source_timings, source_cfg


def _build_timing_summary(exp_dir: Path) -> dict[str, float]:
    path = exp_dir / "train_metrics.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: float(payload[key])
        for key in (
            "initialization_s",
            "router_train_s",
            "train_s",
            "index_build_compute_s",
            "artifact_write_s",
            "build_total_s",
            "build_wall_s",
        )
        if payload.get(key) is not None
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_ABLATION_BEHAVIOR_FIELDS: dict[str, frozenset[str]] = {
    "LIVF+PQ-NoMultiAssign": frozenset({"assignment_strategy", "max_assignments"}),
    "LIVF+PQ-RandomReplicate": frozenset({"assignment_strategy"}),
    "LIVF+PQ-LoadAwareReplicate": frozenset({"assignment_strategy"}),
    "LIVF+PQ-GeoSpillReplicate": frozenset({"assignment_strategy"}),
    "LIVF+PQ-GeoEntropyProbe": frozenset({"probing_signal"}),
    "LIVF+PQ-CappedLists": frozenset({"primary_assignment"}),
    "LIVF+PQ-RankProbe": frozenset(
        {"probe_depth", "probing_strategy", "m_base", "m_max", "probe_allocation"}
    ),
    "LIVF+PQ-RankProbeA1": frozenset(
        {"probe_depth", "probing_strategy", "m_base", "m_max", "probe_allocation", "rank_alpha"}
    ),
    "LIVF+PQ-NoCopiesSameLists": frozenset({"copies_enabled"}),
    "LIVF+PQ-Repaired": frozenset(
        {"primary_assignment", "assignment_strategy", "probe_depth", "probing_strategy",
         "m_base", "m_max", "probe_allocation"}
    ),
    "GeoRecipe+PQ-C0": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max", "copy_fraction"}
    ),
    "GeoRecipe+PQ-C10": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max", "copy_fraction"}
    ),
    "GeoRecipe+PQ-C25": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max", "copy_fraction"}
    ),
    "GeoRecipe+PQ-C50": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max", "copy_fraction"}
    ),
    "GeoRecipe+PQ-NoCascade": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max",
         "pq_prefilter_enabled", "adaptive_keep_enabled", "difficulty_keep_enabled"}
    ),
    "Factorial-KMeansLists-MLP": frozenset(
        {"primary_assignment", "assignment_strategy", "probe_depth", "probing_strategy", "m_base", "m_max",
         "reassign_interval", "train_from_shared_init"}
    ),
    "Factorial-LearnedLists-Centroid": frozenset(
        {"argmax_primaries", "assignment_strategy", "query_routing", "probe_depth", "probing_strategy",
         "m_base", "m_max"}
    ),
    "Factorial-LearnedLists-MLP": frozenset(
        {"argmax_primaries", "assignment_strategy", "probe_depth", "probing_strategy", "m_base", "m_max"}
    ),
    "LIVF+PQ-Tau050": frozenset({"assignment_threshold"}),
    "LIVF+PQ-Tau090": frozenset({"assignment_threshold"}),
    "LIVF+PQ-R2": frozenset({"max_assignments"}),
    "LIVF+PQ-R4": frozenset({"max_assignments"}),
    "GeoRecipe+PQ": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth",
         "probing_strategy", "m_base", "m_max"}
    ),
    "LIVF+PQ-FixedProbe": frozenset({"probe_depth", "probing_strategy", "m_base", "m_max"}),
    "LIVF+PQ-NoCascade": frozenset(
        {"pq_prefilter_enabled", "adaptive_keep_enabled", "difficulty_keep_enabled"}
    ),
    "LIVF+PQ-StandardCodes": frozenset({"pq_m", "pq_bits", "pq_prefilter_subquantizers"}),
}


_ABLATION_BEHAVIOR_FIELDS.update({
    "LIVF+PQ-Capped": _ABLATION_BEHAVIOR_FIELDS["LIVF+PQ-CappedLists"],
    "LIVF+PQ-RandomCopies": _ABLATION_BEHAVIOR_FIELDS["LIVF+PQ-RandomReplicate"],
    "LIVF+PQ-DistEntropy": _ABLATION_BEHAVIOR_FIELDS["LIVF+PQ-GeoEntropyProbe"],
    "LIVF+PQ-RankAlloc050": _ABLATION_BEHAVIOR_FIELDS["LIVF+PQ-RankProbe"],
    "LIVF+PQ-AsTrained": frozenset({"primary_assignment"}),
    "Recipe-NoCascade": _ABLATION_BEHAVIOR_FIELDS["GeoRecipe+PQ-NoCascade"],
    "Recipe-C10": _ABLATION_BEHAVIOR_FIELDS["GeoRecipe+PQ-C10"],
    "Recipe-C25": _ABLATION_BEHAVIOR_FIELDS["GeoRecipe+PQ-C25"],
    "Recipe-C50": _ABLATION_BEHAVIOR_FIELDS["GeoRecipe+PQ-C50"],
    "Recipe-RandomCopies": frozenset(
        {"primary_assignment", "query_routing", "assignment_strategy", "probe_depth", "probing_strategy",
         "m_base", "m_max"}
    ),
})


def _resolve_ablation_from_checkpoint(
    cfg: RouterConfig,
    source_cfg: dict[str, object],
) -> RouterConfig:
    """Apply resolved full-method planner choices without widening an ablation."""

    inherited: dict[str, object] = {
        "adaptive_keep_min_fraction": float(
            source_cfg.get("adaptive_keep_min_fraction", cfg.adaptive_keep_min_fraction)
        ),
        "adaptive_keep_max_fraction": float(
            source_cfg.get("adaptive_keep_max_fraction", cfg.adaptive_keep_max_fraction)
        ),
        "pq_prefilter_keep_fraction": float(
            source_cfg.get("pq_prefilter_keep_fraction", cfg.pq_prefilter_keep_fraction)
        ),
        "diagnostic_planner_enabled": False,
        "pq_m_strategy": "shared_full_checkpoint",
    }
    if cfg.method != "LIVF+PQ-StandardCodes":
        inherited.update(
            {
                "pq_m": int(source_cfg.get("pq_m", cfg.pq_m)),
                "pq_bits": int(source_cfg.get("pq_bits", cfg.pq_bits)),
                "pq_prefilter_subquantizers": int(
                    source_cfg.get("pq_prefilter_subquantizers", cfg.pq_prefilter_subquantizers)
                ),
            }
        )
    return replace(cfg, **inherited)


def _ablation_config_contract(
    *,
    source_cfg: dict[str, object],
    resolved_cfg: RouterConfig,
) -> dict[str, object]:
    """Fail closed when an ablation changes more than its declared mechanism."""

    method = resolved_cfg.method
    if method not in _ABLATION_BEHAVIOR_FIELDS:
        raise ValueError(f"No causal ablation contract declared for {method}")
    resolved = json.loads(json.dumps(asdict(resolved_cfg), sort_keys=True, default=str))
    comparable_source = {
        key: json.loads(json.dumps(source_cfg.get(key), sort_keys=True, default=str))
        for key in resolved
    }
    changed = {
        key: {"full": comparable_source.get(key), "ablation": value}
        for key, value in resolved.items()
        if comparable_source.get(key) != value
    }
    # These fields describe checkpoint reuse rather than a serving/build
    # mechanism. They are expected to differ after planner decisions have been
    # inherited from the completed full-method checkpoint.
    provenance_only = {"method", "diagnostic_planner_enabled", "pq_m_strategy"}
    behavioral = set(changed) - provenance_only
    allowed = set(_ABLATION_BEHAVIOR_FIELDS[method])
    unexpected = sorted(behavioral - allowed)
    if unexpected:
        raise RuntimeError(
            f"{method} violates its causal contract; unexpected config changes: {unexpected}"
        )
    missing = sorted(allowed - behavioral)
    if missing:
        raise RuntimeError(
            f"{method} does not realize its declared causal change: {missing}"
        )
    return {
        "ablation": method,
        "baseline": "LIVF+PQ",
        "declared_behavior_fields": sorted(allowed),
        "actual_behavior_fields": sorted(behavioral),
        "provenance_only_fields": sorted(set(changed) & provenance_only),
        "config_differences": changed,
        "status": "validated",
    }


def _isolated_query_memory(
    *,
    exp_dir: Path,
    dataset: str,
    data_root: Path,
    probe_depth: int,
) -> dict[str, float] | None:
    env = os.environ.copy()
    src_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src_root if not env.get("PYTHONPATH") else f"{src_root}:{env['PYTHONPATH']}"
    cmd = [
        sys.executable,
        "-m",
        "run_router_query_isolated",
        "--dataset",
        dataset,
        "--data-root",
        str(data_root),
        "--experiment-dir",
        str(exp_dir),
        "--probe-depth",
        str(probe_depth),
        "--max-queries",
        "1024",
    ]
    proc = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    payload = json.loads(proc.stdout.strip())
    if not isinstance(payload, dict):
        return None
    return {str(k): float(v) for k, v in payload.items() if v is not None}


def _kmeans_cache_paths(data_root: Path, cfg: RouterConfig) -> tuple[Path, Path]:
    dataset_dir = data_root / cfg.dataset
    stem = f"kmeans_labels_B{cfg.index_partitions}_seed{cfg.seed}"
    labels_path = dataset_dir / f"{stem}.npy"
    meta_path = dataset_dir / f"{stem}.meta.json"
    return labels_path, meta_path


def _hash_assignments(train: np.ndarray, cfg: RouterConfig) -> InitState:
    n = train.shape[0]
    assignments = np.empty((cfg.repetitions, n), dtype=np.int32)
    for rep in range(cfg.repetitions):
        seed = int(cfg.seed + rep)
        assignments[rep] = np.fromiter(
            (murmurhash3_32(int(i), seed=seed) % cfg.index_partitions for i in range(n)),
            dtype=np.int32,
            count=n,
        )
    return InitState(assignments=assignments)


def _kahip_assignments(train: np.ndarray, neighbors: np.ndarray, cfg: RouterConfig) -> InitState:
    """Neural LSH's partition: KaHIP balanced min-cut of the symmetric exact kNN graph (Dong et al., ICLR 2020).

    Uses the packaged KaHIP partitioner (`kahip` on PyPI, the library the Neural LSH code calls) on the
    10-NN graph of the router-training sample; the cached exact neighbours supply the graph.
    """
    import kahip

    n = int(train.shape[0])
    knn = np.asarray(neighbors[:, :10], dtype=np.int64)
    if knn.size and int(knn.max()) >= n:
        raise ValueError("router neighbours do not index the router-training sample")
    rows = np.repeat(np.arange(n, dtype=np.int64), knn.shape[1])
    cols = knn.reshape(-1)
    keep = rows != cols
    a = np.concatenate([rows[keep], cols[keep]])
    b = np.concatenate([cols[keep], rows[keep]])
    pairs = np.unique(a * n + b)
    src, dst = pairs // n, pairs % n
    xadj = np.zeros(n + 1, dtype=np.int64)
    np.add.at(xadj, src + 1, 1)
    xadj = np.cumsum(xadj)
    t0 = time.perf_counter()
    _cut, blocks = kahip.kaffpa(
        [1] * n, xadj.tolist(), [1] * len(dst), dst.tolist(),
        int(cfg.index_partitions), 0.03, True, int(cfg.seed), 1,  # imbalance 3%, ECO mode
    )
    info(f"kahip: n={n}, edges={len(dst) // 2}, blocks={cfg.index_partitions}, cut={_cut}, {time.perf_counter() - t0:.1f}s")
    return InitState(assignments=np.asarray(blocks, dtype=np.int32).reshape(1, n))


def _kmeans_assignments(train: np.ndarray, cfg: RouterConfig, data_root: Path) -> InitState:
    labels_path, meta_path = _kmeans_cache_paths(data_root, cfg)
    expected_meta = {
        "dataset": cfg.dataset,
        "metric": cfg.metric,
        "train_rows": int(train.shape[0]),
        "dim": int(train.shape[1]),
        "B": int(cfg.index_partitions),
        "seed": int(cfg.seed),
    }

    def _fit_labels() -> np.ndarray:
        batch_size = min(10_000, max(1_000, train.shape[0]))
        kmeans = MiniBatchKMeans(
            n_clusters=cfg.index_partitions,
            batch_size=batch_size,
            max_iter=100,
            random_state=cfg.seed,
            verbose=0,
        )
        labels = kmeans.fit_predict(train).astype(np.int32, copy=False)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        labels_tmp = labels_path.with_name(labels_path.stem + f".tmp-{os.getpid()}.npy")
        np.save(labels_tmp, labels)
        os.replace(labels_tmp, labels_path)
        write_json(meta_path, expected_meta)
        return labels

    rebuild = True
    if labels_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            labels = np.load(labels_path).astype(np.int32, copy=False)
            rebuild = (
                meta != expected_meta
                or labels.shape[0] != train.shape[0]
                or labels.min(initial=0) < 0
                or int(labels.max(initial=0)) + 1 > cfg.index_partitions
            )
        except Exception:
            rebuild = True
    if rebuild:
        labels = _fit_labels()

    assignments = np.empty((cfg.repetitions, train.shape[0]), dtype=np.int32)
    rng = np.random.default_rng(cfg.seed)
    for rep in range(cfg.repetitions):
        if cfg.ivf_permute_reps:
            perm = rng.permutation(cfg.index_partitions).astype(np.int32, copy=False)
            assignments[rep] = perm[labels]
        else:
            assignments[rep] = labels
    return InitState(assignments=assignments)


def _ivf_assignments(train: np.ndarray, cfg: RouterConfig) -> InitState:
    n, d = train.shape
    train_used = _normalize_if_cosine(train, cfg.metric)
    sample_n = min(cfg.ivf_train_samples, n)
    rng = np.random.default_rng(cfg.seed)
    if sample_n < n:
        sample_idx = rng.choice(n, size=sample_n, replace=False)
        sample = train_used[sample_idx]
    else:
        sample = train_used

    if faiss is not None:
        kmeans = faiss.Kmeans(
            d,
            cfg.index_partitions,
            niter=cfg.ivf_niter,
            verbose=False,
            seed=cfg.seed,
        )
        kmeans.train(sample.astype(np.float32, copy=False))
        _, list_ids = kmeans.index.search(train_used.astype(np.float32, copy=False), 1)
        base_ids = list_ids.reshape(-1).astype(np.int32, copy=False)
        centroids = np.asarray(kmeans.centroids, dtype=np.float32).reshape(cfg.index_partitions, d)
    else:
        batch_size = min(10_000, max(1_000, sample_n))
        kmeans = MiniBatchKMeans(
            n_clusters=cfg.index_partitions,
            batch_size=batch_size,
            max_iter=cfg.ivf_niter,
            random_state=cfg.seed,
            verbose=0,
        )
        kmeans.fit(sample)
        base_ids = kmeans.predict(train_used).astype(np.int32, copy=False)
        centroids = kmeans.cluster_centers_.astype(np.float32, copy=False)

    assignments = np.empty((cfg.repetitions, n), dtype=np.int32)
    perms = np.empty((cfg.repetitions, cfg.index_partitions), dtype=np.int32)
    inv_perms = np.empty((cfg.repetitions, cfg.index_partitions), dtype=np.int32)
    for rep in range(cfg.repetitions):
        perm = rng.permutation(cfg.index_partitions).astype(np.int32, copy=False)
        perms[rep] = perm
        inv = np.empty_like(perm)
        inv[perm] = np.arange(cfg.index_partitions, dtype=np.int32)
        inv_perms[rep] = inv
        assignments[rep] = perm[base_ids] if cfg.ivf_permute_reps else base_ids
        if not cfg.ivf_permute_reps:
            perms[rep] = np.arange(cfg.index_partitions, dtype=np.int32)
            inv_perms[rep] = np.arange(cfg.index_partitions, dtype=np.int32)
    return InitState(
        assignments=assignments,
        ivf_centroids=centroids,
        ivf_perms=perms,
        ivf_inv_perms=inv_perms,
    )


def _ivf_list_ids(index_train: np.ndarray, centroids: np.ndarray, metric: str) -> np.ndarray:
    train_used = _normalize_if_cosine(index_train, metric)
    centroids_used = _normalize_if_cosine(centroids, metric)
    if faiss is not None:
        index = faiss.IndexFlatL2(centroids_used.shape[1])
        index.add(centroids_used.astype(np.float32, copy=False))
        _, list_ids = index.search(train_used.astype(np.float32, copy=False), 1)
        return list_ids.reshape(-1).astype(np.int32, copy=False)
    x_norm = np.sum(train_used * train_used, axis=1, keepdims=True)
    c_norm = np.sum(centroids_used * centroids_used, axis=1, keepdims=True).T
    d2 = x_norm + c_norm - 2.0 * (train_used @ centroids_used.T)
    return np.argmin(d2, axis=1).astype(np.int32, copy=False)


def _subquantizer_dim_perm(sample_pad: np.ndarray, pq_m: int) -> np.ndarray:
    """Order subquantizer blocks by residual energy, most informative first.

    The prefix prefilter scores only the leading subquantizers, so putting the
    highest-variance dimension blocks first makes the prefix ranking more
    faithful at no serving cost. Returns a permutation over padded dimensions
    that regroups blocks in descending block-variance order.
    """
    d_pad = sample_pad.shape[1]
    dsub = d_pad // pq_m
    block_energy = sample_pad.var(axis=0).reshape(pq_m, dsub).sum(axis=1)
    block_order = np.argsort(-block_energy, kind="stable")
    dims = np.arange(d_pad, dtype=np.int32).reshape(pq_m, dsub)
    return dims[block_order].reshape(-1)


def _build_pq_artifacts(
    index_train: np.ndarray,
    *,
    centroids: np.ndarray,
    list_ids: np.ndarray,
    cfg: RouterConfig,
) -> tuple[np.ndarray, np.ndarray, FaissPQEngine, np.ndarray]:
    train_used = _normalize_if_cosine(index_train, cfg.metric)
    centroids_used = _normalize_if_cosine(centroids, cfg.metric)
    residuals = train_used - centroids_used[list_ids]
    residuals_pad, d_pad = pad_to_m(residuals.astype(np.float32, copy=False), cfg.pq_m)
    sample_n = min(cfg.pq_train_samples, residuals_pad.shape[0])
    rng = np.random.default_rng(cfg.seed)
    if sample_n < residuals_pad.shape[0]:
        sample_idx = rng.choice(residuals_pad.shape[0], size=sample_n, replace=False)
        sample = residuals_pad[sample_idx]
    else:
        sample = residuals_pad
    if cfg.pq_subquantizer_reorder:
        dim_perm = _subquantizer_dim_perm(sample, cfg.pq_m)
        sample = np.ascontiguousarray(sample[:, dim_perm])
        residuals_pad = np.ascontiguousarray(residuals_pad[:, dim_perm])
    else:
        dim_perm = np.arange(d_pad, dtype=np.int32)
    engine = FaissPQEngine(d_pad, cfg.pq_m, cfg.pq_bits, opq=cfg.pq_opq)
    engine.train(sample, seed=cfg.seed)
    codes = engine.encode(residuals_pad)
    codebooks = engine.get_codebooks()
    return (
        codebooks.astype(np.float32, copy=False),
        codes.astype(np.uint8, copy=False),
        engine,
        dim_perm.astype(np.int32, copy=False),
    )


def _router_weights(tf, d: int, hidden: int, partitions: int, weight_init: str):
    if weight_init == "truncated_normal":
        W1 = tf.compat.v1.get_variable(
            "W1",
            initializer=tf.compat.v1.truncated_normal([d, hidden], stddev=0.05, dtype=tf.float32),
        )
        b1 = tf.compat.v1.get_variable(
            "b1",
            initializer=tf.compat.v1.truncated_normal([hidden], stddev=0.05, dtype=tf.float32),
        )
        W2 = tf.compat.v1.get_variable(
            "W2",
            initializer=tf.compat.v1.truncated_normal([hidden, partitions], stddev=0.05, dtype=tf.float32),
        )
        b2 = tf.compat.v1.get_variable(
            "b2",
            initializer=tf.compat.v1.truncated_normal([partitions], stddev=0.05, dtype=tf.float32),
        )
    else:
        W1 = tf.compat.v1.get_variable(
            "W1", shape=[d, hidden], initializer=tf.compat.v1.initializers.glorot_uniform()
        )
        b1 = tf.compat.v1.get_variable("b1", shape=[hidden], initializer=tf.compat.v1.zeros_initializer())
        W2 = tf.compat.v1.get_variable(
            "W2", shape=[hidden, partitions], initializer=tf.compat.v1.initializers.glorot_uniform()
        )
        b2 = tf.compat.v1.get_variable("b2", shape=[partitions], initializer=tf.compat.v1.zeros_initializer())
    return W1, b1, W2, b2


def _build_graph(
    tf,
    *,
    d: int,
    hidden: int,
    partitions: int,
    assign: np.ndarray,
    neighbors_per_item: int,
    weight_init: str,
    clamp_targets: bool,
    label_smoothing: float,
    learning_rate: float,
    top_k: int,
    router_loss: str = "bce",
):
    graph = tf.Graph()
    with graph.as_default():
        x_pl = tf.compat.v1.placeholder(tf.float32, shape=(None, d), name="x")
        neighbors_pl = tf.compat.v1.placeholder(tf.int64, shape=(None,), name="neighbors")
        lookup_init = tf.constant(assign, dtype=tf.int64)
        lookup_var = tf.compat.v1.get_variable("lookup_assignments", initializer=lookup_init, trainable=False)
        lookup_update_pl = tf.compat.v1.placeholder(tf.int64, shape=(assign.shape[0],), name="lookup_update")
        lookup_assign_op = tf.compat.v1.assign(lookup_var, lookup_update_pl)

        W1, b1, W2, b2 = _router_weights(tf, d, hidden, partitions, weight_init)
        hidden_act = tf.nn.relu(tf.matmul(x_pl, W1) + b1)
        logits = tf.matmul(hidden_act, W2) + b2

        batch_rows = tf.shape(neighbors_pl, out_type=tf.int64)[0] // neighbors_per_item
        row_ids = tf.reshape(tf.tile(tf.range(batch_rows, dtype=tf.int64)[:, None], [1, neighbors_per_item]), [-1])
        bucket_ids = tf.gather(lookup_var, neighbors_pl)
        scatter_indices = tf.stack([row_ids, bucket_ids], axis=1)
        sparse = tf.SparseTensor(
            indices=scatter_indices,
            values=tf.ones_like(row_ids, dtype=tf.float32),
            dense_shape=[batch_rows, partitions],
        )
        targets = tf.compat.v1.sparse_tensor_to_dense(sparse, validate_indices=False)
        if clamp_targets:
            targets = tf.minimum(targets, 1.0)
        if label_smoothing > 0.0:
            targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
        if router_loss == "bce":
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits))
        elif router_loss == "softmax_ce":
            # The same neighbour-list histogram, normalised to a distribution over lists: the
            # serving-time softmax is then the trained likelihood rather than a re-normalisation of
            # independent sigmoids. Every row has neighbours_per_item > 0 entries, so no zero rows.
            dist = targets / tf.maximum(tf.reduce_sum(targets, axis=1, keepdims=True), 1e-12)
            loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=dist, logits=logits))
        else:
            raise ValueError(f"unknown router_loss {router_loss!r}")
        optimiser = tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate).minimize(loss)
        topk = tf.nn.top_k(logits, k=top_k, sorted=True)

    return {
        "graph": graph,
        "x_pl": x_pl,
        "neighbors_pl": neighbors_pl,
        "lookup_update_pl": lookup_update_pl,
        "lookup_assign_op": lookup_assign_op,
        "logits": logits,
        "loss": loss,
        "optimiser": optimiser,
        "topk_indices": topk.indices,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
    }


def _greedy_reassign_python(top_candidates: np.ndarray, counts: np.ndarray) -> np.ndarray:
    n, k = top_candidates.shape
    out = np.empty(n, dtype=np.int32)
    for i in range(n):
        best = 0
        best_count = counts[top_candidates[i, 0]]
        for j in range(1, k):
            bucket = top_candidates[i, j]
            bucket_count = counts[bucket]
            if bucket_count < best_count:
                best = j
                best_count = bucket_count
        chosen = top_candidates[i, best]
        out[i] = chosen
        counts[chosen] += 1
    return out


if _HAS_NUMBA:
    _greedy_reassign_numba = njit(cache=True)(_greedy_reassign_python)
else:  # pragma: no cover
    _greedy_reassign_numba = None


def _greedy_reassign(top_candidates: np.ndarray, partitions: int) -> np.ndarray:
    counts = np.zeros(partitions, dtype=np.int64)
    if _greedy_reassign_numba is not None:
        return _greedy_reassign_numba(top_candidates.astype(np.int32, copy=False), counts)
    return _greedy_reassign_python(top_candidates.astype(np.int32, copy=False), counts)


def _greedy_reassign_with_counts(top_candidates: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if _greedy_reassign_numba is not None:
        return _greedy_reassign_numba(top_candidates.astype(np.int32, copy=False), counts)
    return _greedy_reassign_python(top_candidates.astype(np.int32, copy=False), counts)


def _fit_single_rep(
    rep: int,
    train: np.ndarray,
    neighbors: np.ndarray,
    initial_assign: np.ndarray,
    cfg: RouterConfig,
    corpus: np.ndarray | None = None,
    trace: list[dict[str, object]] | None = None,
) -> tuple[np.ndarray, RouterWeights]:
    """Train one router. ``corpus`` is given when the labels are full-corpus neighbours (ids index the corpus):
    ``initial_assign`` then covers every corpus point and each reassignment round re-lists the whole corpus,
    while the router is still trained on the ``train`` sample."""
    tf = _ensure_tf_graph()
    n, d = train.shape
    train_limit, batch_starts = _prepare_batches(n, cfg.batch_size, cfg.drop_tail)
    if corpus is not None and initial_assign.shape[0] != corpus.shape[0]:
        raise ValueError("full-corpus labels need one initial list per corpus point")
    assign = initial_assign.astype(np.int64, copy=True)
    tf.compat.v1.set_random_seed(cfg.seed + rep)
    np.random.seed(cfg.seed + rep)
    ops = _build_graph(
        tf,
        d=d,
        hidden=cfg.hidden,
        partitions=cfg.index_partitions,
        assign=assign,
        neighbors_per_item=neighbors.shape[1],
        weight_init=cfg.weight_init,
        clamp_targets=cfg.clamp_targets,
        label_smoothing=cfg.label_smoothing,
        learning_rate=cfg.learning_rate,
        top_k=cfg.top_k_reassign,
        router_loss=cfg.router_loss,
    )
    cfg_tf = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    cfg_tf.gpu_options.allow_growth = True  # type: ignore[attr-defined]
    intra = os.environ.get("TF_NUM_INTRAOP_THREADS")
    inter = os.environ.get("TF_NUM_INTEROP_THREADS")
    if intra:
        cfg_tf.intra_op_parallelism_threads = int(intra)
    if inter:
        cfg_tf.inter_op_parallelism_threads = int(inter)
    with tf.compat.v1.Session(graph=ops["graph"], config=cfg_tf) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        for epoch in range(1, cfg.epochs + 1):
            loss_last = 0.0
            t0 = time.perf_counter()
            for start in batch_starts:
                end = start + cfg.batch_size
                _, loss_last = sess.run(
                    [ops["optimiser"], ops["loss"]],
                    feed_dict={
                        ops["x_pl"]: train[start:end],
                        ops["neighbors_pl"]: neighbors[start:end].reshape(-1),
                    },
                )
            train_s = time.perf_counter() - t0

            moved = 0.0
            reassign_s = 0.0
            if cfg.reassign_interval > 0 and epoch % cfg.reassign_interval == 0:
                t0 = time.perf_counter()
                # Full-corpus labels: every corpus point holds a list, so every corpus point is re-listed.
                source = train if corpus is None else corpus
                limit = train_limit if corpus is None else int(corpus.shape[0])
                top_candidates = np.empty((limit, cfg.top_k_reassign), dtype=np.int32)
                fill = 0
                for start in range(0, limit, cfg.reassign_batch_size):
                    end = min(start + cfg.reassign_batch_size, limit)
                    top_batch = sess.run(
                        ops["topk_indices"],
                        feed_dict={ops["x_pl"]: np.ascontiguousarray(source[start:end], dtype=np.float32)},
                    )
                    top_candidates[fill : fill + top_batch.shape[0]] = top_batch.astype(np.int32, copy=False)
                    fill += top_batch.shape[0]
                new_assign = assign.copy()
                new_assign[:limit] = _greedy_reassign(top_candidates, cfg.index_partitions)
                moved = float(np.mean(new_assign != assign))
                assign = new_assign
                sess.run(ops["lookup_assign_op"], feed_dict={ops["lookup_update_pl"]: assign})
                reassign_s = time.perf_counter() - t0
            if trace is not None:
                entry: dict[str, object] = {"rep": int(rep), "epoch": int(epoch), "loss": float(loss_last),
                                            "train_s": float(train_s), "moved": float(moved)}
                if cfg.reassign_interval > 0 and epoch % cfg.reassign_interval == 0:
                    entry.update(reassigned=True, reassign_s=float(reassign_s))
                trace.append(entry)
            info(
                f"[{cfg.method} rep {rep + 1}/{cfg.repetitions}] "
                f"epoch={epoch:02d} loss={loss_last:.4f} train_s={train_s:.1f} "
                f"reassign_s={reassign_s:.1f} moved={moved:.3f}"
            )

        W1, b1, W2, b2 = sess.run([ops["W1"], ops["b1"], ops["W2"], ops["b2"]])
    return (
        assign.astype(np.int32, copy=False),
        RouterWeights(
            W1=W1.astype(np.float32, copy=False),
            b1=b1.astype(np.float32, copy=False),
            W2=W2.astype(np.float32, copy=False),
            b2=b2.astype(np.float32, copy=False),
        ),
    )


# Budget-matched replication controls (reviewer request: confidence-based
# replication against random and load-aware replication). Both make exactly the
# number of extra copies the confidence rule would make on the same router, and
# both copy a point only into one of its own top-``max_assignments`` lists, so
# they differ from the full method in *which* copies are made and nothing else.
REPLICATION_CONTROL_STRATEGIES = (
    "random_budget_matched",
    "load_aware_budget_matched",
    "geometric_spill_budget_matched",
)
GEO_CALIBRATION_SAMPLE = 20_000
GEO_QUANTILES = 1001


def _list_centroids(x: np.ndarray, assign: np.ndarray, partitions: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the vectors whose primary (top-1) list is p; ``valid`` marks non-empty lists."""

    from scipy import sparse

    counts = np.bincount(assign, minlength=partitions)
    valid = counts > 0
    sums = np.zeros((partitions, x.shape[1]), dtype=np.float64)
    step = 262_144
    for start in range(0, x.shape[0], step):
        rows = assign[start : start + step]
        member = sparse.csr_matrix(
            (np.ones(rows.shape[0]), (rows, np.arange(rows.shape[0]))), shape=(partitions, rows.shape[0])
        )
        sums += member @ x[start : start + step].astype(np.float64)
    sums[valid] /= counts[valid, None]
    return sums.astype(np.float32), valid


def _centroid_sq_dists(x: np.ndarray, centroids: np.ndarray, c_norm2: np.ndarray) -> np.ndarray:
    """Squared L2 distance to every list centroid; empty lists are +inf."""

    x = x.astype(np.float32, copy=False)
    d2 = np.sum(x * x, axis=1, keepdims=True) - 2.0 * (x @ centroids.T) + c_norm2[None, :]
    return np.maximum(d2, 0.0, out=d2)


def _geometric_softmax_stats(d2: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Entropy and top-1 probability of p_j proportional to exp(-d2_j / tau)."""

    z = -(d2 - d2.min(axis=1, keepdims=True)) / float(tau)
    probs = np.exp(z)
    probs /= probs.sum(axis=1, keepdims=True)
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
    return entropy.astype(np.float32), probs.max(axis=1).astype(np.float32)


def _geo_view(x: np.ndarray, metric: str) -> np.ndarray:
    # Cosine corpora are compared on the unit sphere, where squared L2 is 2 - 2cos.
    return _normalize_if_cosine(x, metric) if metric == "cosine" else x.astype(np.float32, copy=False)


def _geometric_temperature(d2_sorted_first_two: np.ndarray) -> float:
    """tau = median gap between the nearest and second-nearest centroid (squared distances).

    Scale-free and fixed before any query is seen: a point at the median gap gets p1/p2 = e.
    """

    gap = d2_sorted_first_two[:, 1] - d2_sorted_first_two[:, 0]
    tau = float(np.median(gap))
    return tau if tau > 1e-12 else float(np.mean(gap) + 1e-6)


def _geometric_spill_copies(
    index_train: np.ndarray,
    top: np.ndarray,
    budget_points: int,
    cfg: RouterConfig,
    selection: str = "lowest_top1",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """IVF-style spilling at the confidence rule's budget.

    The ``budget_points`` points with the lowest geometric top-1 probability (softmax over squared
    distances to the centroids of the served lists) are copied into their next ``A - 1`` nearest
    lists by centroid distance, skipping their own primary list. Only the replication signal and
    its targets differ from LIVF+PQ; the primary lists, codes and serving are unchanged.
    """

    n, max_assignments = top.shape
    extra = max_assignments - 1
    partitions = cfg.index_partitions
    x_all = _geo_view(index_train, cfg.metric)
    centroids, valid = _list_centroids(x_all, top[:, 0], partitions)
    c_norm2 = np.where(valid, np.sum(centroids * centroids, axis=1), np.inf).astype(np.float32)
    width = min(partitions, max_assignments + 1)
    near = np.empty((n, width), dtype=np.int32)
    near_d2 = np.empty((n, 2), dtype=np.float32)
    batch = 8192
    for start in range(0, n, batch):
        d2 = _centroid_sq_dists(x_all[start : start + batch], centroids, c_norm2)
        part = np.argpartition(d2, width - 1, axis=1)[:, :width]
        part_d2 = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(part_d2, axis=1, kind="stable")
        near[start : start + batch] = np.take_along_axis(part, order, axis=1)
        near_d2[start : start + batch] = np.take_along_axis(part_d2, order, axis=1)[:, :2]
    tau = _geometric_temperature(near_d2)
    top1_prob = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch):
        d2 = _centroid_sq_dists(x_all[start : start + batch], centroids, c_norm2)
        top1_prob[start : start + batch] = _geometric_softmax_stats(d2, tau)[1]
    if selection == "random":
        # Random points (seeded), same budget, copied into their next nearest lists.
        pick = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 0x5A7])).choice(
            n, size=min(int(budget_points), n), replace=False
        )
        chosen = np.sort(pick).astype(np.int32)
    elif selection == "lowest_top1":
        chosen = np.sort(np.argsort(top1_prob, kind="stable")[:budget_points]).astype(np.int32)
    else:
        raise ValueError(f"unknown spill selection {selection!r}")
    cand = near[chosen]
    not_primary = cand != top[chosen, :1]
    # Stable pick of the first ``extra`` non-primary entries per row.
    rank = np.cumsum(not_primary, axis=1)
    pick = not_primary & (rank <= extra)
    lists = cand[pick].reshape(chosen.shape[0], extra)
    ids = np.repeat(chosen, extra)
    diag = {
        "geo_tau": tau,
        "geo_primary_is_nearest_centroid": float(np.mean(near[:, 0] == top[:, 0])),
    }
    return ids.astype(np.int32), lists.reshape(-1).astype(np.int32), diag


def _router_entropy_avg(x: np.ndarray, weights: list[RouterWeights]) -> np.ndarray:
    total = np.zeros(x.shape[0], dtype=np.float32)
    for w in weights:
        total += _softmax_entropy(_router_forward(x, w))[0]
    return total / max(len(weights), 1)


def _strictly_increasing(q: np.ndarray) -> np.ndarray:
    q = np.maximum.accumulate(q.astype(np.float64))
    return q + np.arange(q.shape[0], dtype=np.float64) * 1e-9 * max(1.0, float(np.abs(q).max()))


def _build_geo_signal(
    index_train: np.ndarray,
    point_to_buckets: np.ndarray,
    weights: list[RouterWeights],
    cfg: RouterConfig,
) -> dict[str, np.ndarray]:
    """Geometric probing signal, matched in distribution to the router entropy.

    The query-time signal is the entropy of a softmax over squared distances to the served lists'
    centroids. On a calibration sample of index points (never test queries) it is mapped through
    its own quantiles onto the router-entropy quantiles, so the probe schedule (m_base, lambda,
    m_max) produces the same probe-count distribution on that sample at every operating point and
    only the ranking of queries -- which ones get more probes -- comes from geometry.
    """

    if cfg.repetitions != 1 or len(weights) != 1:
        raise ValueError("geometric probing signal is defined for a single repetition")
    partitions = cfg.index_partitions
    x_all = _geo_view(index_train, cfg.metric)
    centroids, valid = _list_centroids(x_all, point_to_buckets[:, 0], partitions)
    c_norm2 = np.where(valid, np.sum(centroids * centroids, axis=1), np.inf).astype(np.float32)
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 0x6E0]))
    sample = np.sort(rng.choice(index_train.shape[0], size=min(GEO_CALIBRATION_SAMPLE, index_train.shape[0]), replace=False))
    d2 = _centroid_sq_dists(x_all[sample], centroids, c_norm2)
    tau = _geometric_temperature(np.sort(np.partition(d2, 1, axis=1)[:, :2], axis=1))
    geo_entropy = _geometric_softmax_stats(d2, tau)[0]
    if cfg.probing_signal == "centroid":
        # The entropy of the cell's own centroid-routing distribution, not mapped onto the router's.
        identity = np.array([0.0, 1e9])
        return {"centroids": centroids, "c_norm2": c_norm2, "tau": np.asarray([tau], dtype=np.float64),
                "src_quantiles": identity, "dst_quantiles": identity.copy()}
    router_entropy = _router_entropy_avg(index_train[sample].astype(np.float32, copy=False), weights)
    levels = np.linspace(0.0, 1.0, GEO_QUANTILES)
    return {
        "centroids": centroids,
        "c_norm2": c_norm2,
        "tau": np.asarray([tau], dtype=np.float64),
        "src_quantiles": _strictly_increasing(np.quantile(geo_entropy, levels)),
        "dst_quantiles": np.quantile(router_entropy.astype(np.float64), levels),
    }


def _routing_entropy_sample(
    bundle: LearnedDataset, weights: list[RouterWeights], geo_signal: dict[str, np.ndarray] | None, cfg: RouterConfig
) -> np.ndarray:
    """Entropy of the cell's own routing distribution on 2,000 router-training vectors (scale calibration)."""
    sample_n = min(2000, bundle.router_train.shape[0])
    idx = np.random.RandomState(cfg.seed).choice(bundle.router_train.shape[0], sample_n, replace=False)
    sample = bundle.router_train[idx].astype(np.float32, copy=False)
    if cfg.probing_signal == "centroid" or (cfg.query_routing != "router" and geo_signal is not None):
        if geo_signal is None:
            raise ValueError("centroid-routing entropy needs the centroid signal")
        d2 = _centroid_sq_dists(_geo_view(sample, cfg.metric), geo_signal["centroids"], geo_signal["c_norm2"])
        return _geometric_softmax_stats(d2, float(geo_signal["tau"][0]))[0].astype(np.float32)
    return _router_entropy_avg(sample, weights).astype(np.float32)


def _geometric_query_entropy(queries: np.ndarray, geo: dict[str, np.ndarray], metric: str) -> np.ndarray:
    d2 = _centroid_sq_dists(_geo_view(queries, metric), geo["centroids"], geo["c_norm2"])
    raw = _geometric_softmax_stats(d2, float(geo["tau"][0]))[0]
    return np.interp(raw.astype(np.float64), geo["src_quantiles"], geo["dst_quantiles"]).astype(np.float32)


def _load_geo_signal(staging_dir: Path, cfg: RouterConfig) -> dict[str, np.ndarray] | None:
    path = staging_dir / "geo_signal.npz"
    if cfg.probing_signal not in ("geometric", "centroid"):
        return None
    if not path.exists():
        raise FileNotFoundError(f"{cfg.method} serves a geometric signal but {path} is missing")
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def _router_topk_and_confidence(
    index_train: np.ndarray,
    rep_weights: RouterWeights,
    cfg: RouterConfig,
    max_assignments: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = index_train.shape[0]
    top = np.empty((n, max_assignments), dtype=np.int32)
    top1_prob = np.empty(n, dtype=np.float32)
    for start in range(0, n, cfg.reassign_batch_size):
        end = min(start + cfg.reassign_batch_size, n)
        logits = _router_forward(index_train[start:end], rep_weights)
        top[start:end] = _topk_sorted(logits, max_assignments)
        top1_prob[start:end] = _top1_probabilities(logits)
    return top, top1_prob


def _water_fill_quota(base: np.ndarray, available: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Copies per list that raise the smallest lists first, ``sum == budget``.

    Finds the lowest integer level ``L`` with ``sum(min(available, max(0, L - base))) >= budget``
    and gives each list enough copies to reach ``L`` (capped by its candidates). The overshoot at
    the level is removed from randomly chosen lists that sit exactly at ``L``.
    """

    base = base.astype(np.int64, copy=False)
    available = available.astype(np.int64, copy=False)
    budget = int(min(int(budget), int(available.sum())))
    if budget <= 0:
        return np.zeros_like(base)

    def filled(level: int) -> np.ndarray:
        return np.minimum(available, np.maximum(0, level - base))

    lo, hi = int(base.min()), int((base + available).max())
    while lo < hi:
        mid = (lo + hi) // 2
        if int(filled(mid).sum()) >= budget:
            hi = mid
        else:
            lo = mid + 1
    quota = filled(lo)
    excess = int(quota.sum()) - budget
    if excess > 0:
        at_level = np.flatnonzero((quota > 0) & (base + quota == lo))
        trim = rng.choice(at_level, size=excess, replace=False)
        quota[trim] -= 1
    return quota


def _replication_control_copies(
    top: np.ndarray,
    top1_prob: np.ndarray,
    cfg: RouterConfig,
    rep: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extra (point, list) copies under a budget-matched control. Returns ids, lists, budget."""

    n, max_assignments = top.shape
    extra = max_assignments - 1
    budget_points = int(np.count_nonzero(top1_prob < float(cfg.assignment_threshold)))
    budget = budget_points * extra
    strategy_tag = REPLICATION_CONTROL_STRATEGIES.index(cfg.assignment_strategy)
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), int(rep), 0x5EED, strategy_tag]))
    if cfg.assignment_strategy == "random_budget_matched":
        # The same number of points as the confidence rule, drawn uniformly, each copied into its
        # own 2nd..max_assignments lists: tests whether confidence picks the right points.
        chosen = np.sort(rng.choice(n, size=budget_points, replace=False)).astype(np.int32)
        ids = np.repeat(chosen, extra)
        lists = top[chosen, 1:].reshape(-1)
        return ids.astype(np.int32, copy=False), lists.astype(np.int32, copy=False), budget
    # load_aware_budget_matched: candidate copies are every point's 2nd..max_assignments lists;
    # the budget is spent on the smallest lists first (water-filling over top-1 list sizes), and
    # inside each list the copies are drawn uniformly from its candidates.
    cand_ids = np.repeat(np.arange(n, dtype=np.int32), extra)
    cand_lists = top[:, 1:].reshape(-1).astype(np.int32, copy=False)
    partitions = cfg.index_partitions
    base = np.bincount(top[:, 0], minlength=partitions)
    available = np.bincount(cand_lists, minlength=partitions)
    quota = _water_fill_quota(base, available, budget, rng)
    order = rng.permutation(cand_lists.shape[0])
    order = order[np.argsort(cand_lists[order], kind="stable")]
    sorted_lists = cand_lists[order]
    starts = np.searchsorted(sorted_lists, np.arange(partitions), side="left")
    rank_in_list = np.arange(sorted_lists.shape[0]) - starts[sorted_lists]
    keep = order[rank_in_list < quota[sorted_lists]]
    keep.sort()
    return cand_ids[keep], cand_lists[keep], budget


def _capacity_assign_python(order: np.ndarray, cand: np.ndarray, cap: int, counts: np.ndarray) -> np.ndarray:
    """First pass: first candidate list below the cap; -1 when every candidate is full."""
    n, width = cand.shape
    out = np.full(n, -1, dtype=np.int32)
    for t in range(order.shape[0]):
        i = order[t]
        for j in range(width):
            lst = cand[i, j]
            if counts[lst] < cap:
                out[i] = lst
                counts[lst] += 1
                break
    return out


def _capacity_fallback_python(ranking: np.ndarray, cap: int, counts: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Second pass: highest-ranked list whose count is still below the cap (rows in visiting order)."""
    m, width = ranking.shape
    out = np.empty(m, dtype=np.int32)
    for i in range(m):
        out[i] = -1
        for j in range(width):
            lst = ranking[i, j]
            if counts[lst] < cap:
                out[i] = lst
                counts[lst] += 1
                ranks[i] = j
                break
    return out


if _HAS_NUMBA:
    _capacity_assign_numba = njit(cache=True)(_capacity_assign_python)
    _capacity_fallback_numba = njit(cache=True)(_capacity_fallback_python)
else:  # pragma: no cover
    _capacity_assign_numba = None
    _capacity_fallback_numba = None


def _capacity_capped_primaries(
    cand: np.ndarray,
    top1_prob: np.ndarray,
    cap: int,
    *,
    partitions: int | None = None,
    rank_fn=None,
    fallback_batch: int = 1024,
) -> tuple[np.ndarray, dict[str, object]]:
    """Exactly capacity-capped primary list per vector.

    Pass 1: vectors are visited in descending top-1 probability (stable, ties by vector id) and take
    the first candidate list whose count is below ``cap``. Pass 2: vectors whose candidates are all
    full are visited in the same order and take the highest-ranked list, over the router's full
    ranking (``rank_fn(ids) -> (len(ids), B)`` list ids, best first), whose count is below ``cap``.
    Needs ``cap * B >= N``, so every vector is placed.
    """

    n, width = cand.shape
    if partitions is None:
        partitions = int(cand.max()) + 1 if cand.size else 1
    if cap * partitions < n:
        raise ValueError("capacity cap * lists must be at least the number of vectors")
    order = np.argsort(-top1_prob.astype(np.float64), kind="stable").astype(np.int64)
    counts = np.zeros(partitions, dtype=np.int64)
    cand32 = np.ascontiguousarray(cand, dtype=np.int32)
    first = _capacity_assign_numba if _capacity_assign_numba is not None else _capacity_assign_python
    assign = np.asarray(first(order, cand32, int(cap), counts), dtype=np.int32)
    pending = order[assign[order] < 0]
    fallback_ranks = np.empty(0, dtype=np.int64)
    if pending.shape[0]:
        if rank_fn is None:
            raise ValueError("vectors with only full candidates need rank_fn for the fallback pass")
        second = _capacity_fallback_numba if _capacity_fallback_numba is not None else _capacity_fallback_python
        ranks_all = []
        for start in range(0, pending.shape[0], fallback_batch):
            ids = pending[start : start + fallback_batch]
            ranking = np.ascontiguousarray(rank_fn(ids), dtype=np.int32)
            ranks = np.full(ids.shape[0], -1, dtype=np.int64)
            placed = np.asarray(second(ranking, int(cap), counts, ranks), dtype=np.int32)
            if np.any(placed < 0):
                raise RuntimeError("capacity fallback found no list below the cap")
            assign[ids] = placed
            ranks_all.append(ranks)
        fallback_ranks = np.concatenate(ranks_all)
    return assign, {
        "overflow_points": 0,
        "fallback_points": int(pending.shape[0]),
        "fallback_ranks": fallback_ranks,
        "placed_counts": counts,
    }


def _router_top_and_confidence_full(
    index_train: np.ndarray,
    rep_weights: RouterWeights,
    cfg: RouterConfig,
    width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Router top-``width`` lists (sorted), argmax list and top-1 probability for every vector."""

    n = index_train.shape[0]
    top = np.empty((n, width), dtype=np.int32)
    top1 = np.empty(n, dtype=np.int32)
    top1_prob = np.empty(n, dtype=np.float32)
    for start in range(0, n, cfg.reassign_batch_size):
        end = min(start + cfg.reassign_batch_size, n)
        logits = _router_forward(index_train[start:end], rep_weights)
        top[start:end] = _topk_sorted(logits, width)
        top1[start:end] = np.argmax(logits, axis=1).astype(np.int32, copy=False)
        top1_prob[start:end] = _top1_probabilities(logits)
    return top, top1, top1_prob


def _copy_targets_excluding_primary(top: np.ndarray, primary: np.ndarray, extra: int) -> np.ndarray:
    """First ``extra`` router lists per row that differ from the row's primary list."""

    not_primary = top != primary[:, None]
    rank = np.cumsum(not_primary, axis=1)
    pick = not_primary & (rank <= extra)
    return top[pick].reshape(top.shape[0], extra).astype(np.int32, copy=False)


def _rank_probe_counts(
    entropy: np.ndarray,
    reference_quantiles: np.ndarray,
    *,
    m: int,
    alpha: float,
    partitions: int,
) -> np.ndarray:
    """Entropy-rank allocation: m(q) = clip(round(m * (1 + alpha * (2u - 1))), 1, min(B, 3m))."""

    levels = max(int(reference_quantiles.shape[0]) - 1, 1)
    u = np.searchsorted(reference_quantiles, entropy.astype(np.float64)) / float(levels)
    u = np.clip(u, 0.0, 1.0)
    w = 1.0 + float(alpha) * (2.0 * u - 1.0)
    counts = np.rint(float(m) * w)
    return np.clip(counts, 1, min(int(partitions), 3 * int(m))).astype(np.int32)


def _entropy_reference_quantiles(
    router_train: np.ndarray,
    weights: list[RouterWeights],
    cfg: RouterConfig,
) -> np.ndarray:
    """1,001 quantiles of the router entropy on the 2,000-vector sample (database vectors only)."""

    sample_n = min(2000, router_train.shape[0])
    sample_idx = np.random.RandomState(cfg.seed).choice(router_train.shape[0], sample_n, replace=False)
    sample = router_train[sample_idx].astype(np.float32, copy=False)
    entropy = _router_entropy_avg(sample, weights)
    return np.quantile(entropy.astype(np.float64), np.linspace(0.0, 1.0, GEO_QUANTILES))


def _kmeans_router_view(state: FitState, metric: str) -> tuple[np.ndarray, np.ndarray]:
    if state.kmeans_router is None:
        if state.ivf_centroids is None:
            raise ValueError("kmeans_centroids query routing needs the k-means centroids")
        view = _geo_view(state.ivf_centroids, metric)
        state.kmeans_router = (view, np.sum(view * view, axis=1).astype(np.float32))
    return state.kmeans_router


def _expand_init_to_corpus(init_state: InitState, corpus: np.ndarray, cfg: RouterConfig) -> InitState:
    """Initial list of every corpus point from the k-means centroids (the sample's lists are the same rule)."""
    if init_state.ivf_centroids is None:
        raise ValueError("full-corpus labels need the k-means initialisation (init_mode='ivf')")
    cents = np.ascontiguousarray(init_state.ivf_centroids, dtype=np.float32)
    if faiss is None:  # pragma: no cover
        raise RuntimeError("faiss is required for full-corpus list assignment")
    index = faiss.IndexFlatL2(cents.shape[1])
    index.add(cents)
    base = np.empty(corpus.shape[0], dtype=np.int32)
    for start in range(0, corpus.shape[0], 262_144):
        view = _normalize_if_cosine(corpus[start : start + 262_144], cfg.metric).astype(np.float32, copy=False)
        base[start : start + view.shape[0]] = index.search(view, 1)[1].reshape(-1)
    perms = init_state.ivf_perms
    assignments = np.stack([perms[r][base] for r in range(cfg.repetitions)]).astype(np.int32, copy=False)
    return InitState(
        assignments=assignments,
        ivf_centroids=init_state.ivf_centroids,
        ivf_perms=init_state.ivf_perms,
        ivf_inv_perms=init_state.ivf_inv_perms,
    )


def _shared_kmeans_init(router_train: np.ndarray, centroids: np.ndarray, cfg: RouterConfig) -> InitState:
    """Router-training labels from loaded k-means centroids (no clustering), as ``_ivf_assignments`` assigns them."""

    train_used = _normalize_if_cosine(router_train, cfg.metric).astype(np.float32, copy=False)
    cents = np.ascontiguousarray(centroids, dtype=np.float32)
    if faiss is not None:
        index = faiss.IndexFlatL2(cents.shape[1])
        index.add(cents)
        _, ids = index.search(train_used, 1)
        base = ids.reshape(-1).astype(np.int32, copy=False)
    else:
        d2 = (np.sum(train_used**2, axis=1, keepdims=True) + np.sum(cents**2, axis=1)[None, :]
              - 2.0 * train_used @ cents.T)
        base = np.argmin(d2, axis=1).astype(np.int32, copy=False)
    parts = cfg.index_partitions
    identity = np.tile(np.arange(parts, dtype=np.int32), (cfg.repetitions, 1))
    return InitState(
        assignments=np.tile(base, (cfg.repetitions, 1)),
        ivf_centroids=cents,
        ivf_perms=identity,
        ivf_inv_perms=identity.copy(),
    )


def _load_shared_pq(staging: Path, cfg: RouterConfig):
    """PQ codebooks, codes and dimension permutation of the main cell (byte-identical sharing)."""

    codebooks = np.load(staging / "pq_codebooks.npy").astype(np.float32, copy=False)
    codes = np.load(staging / "pq_codes.npy").astype(np.uint8, copy=False)
    perm_path = staging / "pq_dim_perm.npy"
    d_pad = codebooks.shape[0] * codebooks.shape[2]
    dim_perm = (
        np.load(perm_path).astype(np.int32, copy=False)
        if perm_path.exists()
        else np.arange(d_pad, dtype=np.int32)
    )
    engine = FaissPQEngine.from_codebooks(codebooks, cfg.pq_bits, opq_matrix=None)
    return codebooks, codes, engine, dim_perm


def _list_router_view(state: FitState) -> tuple[np.ndarray, np.ndarray]:
    """Centroids of the served primary lists and their squared norms (+inf for empty lists)."""

    if state.list_router is None:
        if state.list_centroids is None:
            raise ValueError("list_centroids query routing needs list_centroids.npy")
        valid = ~np.isnan(state.list_centroids).any(axis=1)
        cents = np.nan_to_num(state.list_centroids, nan=0.0).astype(np.float32, copy=False)
        c_norm2 = np.where(valid, np.sum(cents * cents, axis=1), np.inf).astype(np.float32)
        state.list_router = (cents, c_norm2)
    return state.list_router


def _route_queries(
    batch: np.ndarray,
    state: FitState,
    cfg: RouterConfig,
    *,
    probe_depth: int,
    m_cap: int,
    adaptive_probing: bool,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank lists for a query batch and decide each query's probe count.

    Shared by both serving loops. Returns ``(topm (batch, reps, m_cap), probe_counts, entropy)``.
    """

    rank_probing = cfg.probe_allocation == "entropy_rank"
    per_rep_topm: list[np.ndarray] = []
    entropy_sum = np.zeros(batch.shape[0], dtype=np.float32)
    if cfg.query_routing == "list_centroids":
        centroids, c_norm2 = _list_router_view(state)
        d2 = _centroid_sq_dists(_geo_view(batch, metric), centroids, c_norm2)
        per_rep_topm.append(_topk_sorted(-d2, m_cap))
    elif cfg.query_routing == "kmeans_centroids":
        centroids, c_norm2 = _kmeans_router_view(state, metric)
        d2 = _centroid_sq_dists(_geo_view(batch, metric), centroids, c_norm2)
        per_rep_topm.append(_topk_sorted(-d2, m_cap))
    else:
        for rep_weights in state.weights:
            logits = _router_forward(batch, rep_weights)
            per_rep_topm.append(_topk_sorted(logits, m_cap))
            if (adaptive_probing and state.geo_signal is None) or rank_probing:
                ent, _ = _softmax_entropy(logits)
                entropy_sum += ent
    stacked = np.stack(per_rep_topm, axis=1)
    probe_counts = np.full(batch.shape[0], int(probe_depth), dtype=np.int32)
    entropy_avg = entropy_sum / max(cfg.repetitions, 1)
    if adaptive_probing and state.geo_signal is not None:
        entropy_avg = _geometric_query_entropy(batch, state.geo_signal, metric)
    if adaptive_probing:
        _, probe_counts = _selector_probe_counts(
            entropy_avg,
            partitions=cfg.index_partitions,
            m_base=int(cfg.m_base),
            m_cap=int(m_cap),
            entropy_scale=(
                _calibrate_entropy_scale(
                    state.entropy_sample, partitions=cfg.index_partitions, m_base=int(cfg.m_base)
                )
                if cfg.entropy_scale_auto_serving and state.entropy_sample is not None
                else float(
                    state.calibrated_entropy_scale
                    if state.calibrated_entropy_scale is not None
                    else cfg.entropy_scale
                )
            ),
        )
    elif rank_probing:
        if state.entropy_reference is None:
            raise FileNotFoundError(f"{cfg.method} allocates probes by entropy rank but has no entropy reference")
        probe_counts = _rank_probe_counts(
            entropy_avg,
            state.entropy_reference,
            m=int(probe_depth),
            alpha=float(cfg.rank_alpha),
            partitions=cfg.index_partitions,
        )
    return stacked, probe_counts, entropy_avg


def _full_index_lookups(
    index_train: np.ndarray,
    weights: list[RouterWeights],
    cfg: RouterConfig,
    *,
    stats: list[dict[str, object]] | None = None,
    kmeans_list_ids: np.ndarray | None = None,
    capacity_out: list[dict[str, object]] | None = None,
    budget_points_override: int | None = None,
    trained_list_ids: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    lookups: list[tuple[np.ndarray, np.ndarray]] = []
    point_to_buckets = np.empty((index_train.shape[0], cfg.repetitions), dtype=np.int32)
    adaptive_lookup = cfg.assignment_strategy == "confidence_threshold" and cfg.max_assignments > 1
    control_lookup = cfg.assignment_strategy in REPLICATION_CONTROL_STRATEGIES and cfg.max_assignments > 1
    if cfg.assignment_strategy in REPLICATION_CONTROL_STRATEGIES and not control_lookup:
        raise ValueError(f"{cfg.assignment_strategy} needs max_assignments > 1")
    max_assignments = int(max(1, min(cfg.max_assignments, cfg.index_partitions)))
    substituted = (
        cfg.primary_assignment != "router_top1" or not cfg.copies_enabled
        or cfg.argmax_primaries or cfg.copy_fraction is not None
    )
    if cfg.primary_assignment not in ("router_top1", "capacity_capped", "kmeans", "as_trained"):
        raise ValueError(f"unknown primary_assignment {cfg.primary_assignment!r}")
    if substituted and cfg.repetitions != 1:
        raise ValueError("substituted primaries are defined for a single repetition")
    for rep, rep_weights in enumerate(weights):
        if substituted:
            n = index_train.shape[0]
            partitions = cfg.index_partitions
            width = max_assignments
            if cfg.primary_assignment == "capacity_capped":
                width = max(width, min(int(cfg.capacity_candidates), partitions))
            top, top1, top1_prob = _router_top_and_confidence_full(index_train, rep_weights, cfg, width)
            cap_info: dict[str, object] = {}
            if cfg.primary_assignment == "router_top1":
                primary = top1  # the router's argmax, exactly what LIVF+PQ serves
            elif cfg.primary_assignment == "kmeans":
                if kmeans_list_ids is None:
                    raise ValueError("primary_assignment='kmeans' needs the k-means list ids")
                primary = np.asarray(kmeans_list_ids, dtype=np.int32)
            elif cfg.primary_assignment == "as_trained":
                # The list each point held after the last reassignment round of the router training.
                if trained_list_ids is None or trained_list_ids.shape[0] != n:
                    raise ValueError(
                        "primary_assignment='as_trained' needs the final assignment of every corpus point "
                        "(train with label_source='full')"
                    )
                primary = np.asarray(trained_list_ids, dtype=np.int32)
            else:
                cap = int(np.ceil(float(cfg.capacity_factor) * n / partitions))
                def _full_ranking(ids: np.ndarray, _w=rep_weights) -> np.ndarray:
                    logits = _router_forward(index_train[ids], _w)
                    return np.argsort(-logits, axis=1, kind="stable")

                primary, capped = _capacity_capped_primaries(
                    top[:, : min(int(cfg.capacity_candidates), partitions)], top1_prob, cap,
                    partitions=partitions, rank_fn=_full_ranking,
                )
                capped.pop("placed_counts")
                fb = capped.pop("fallback_ranks")
                sizes_p = np.bincount(primary, minlength=partitions).astype(np.float64)
                cap_info = {
                    "cap": cap,
                    "max_list": int(sizes_p.max()),
                    "overflow_points": int(capped["overflow_points"]),
                    "fallback_points": int(capped["fallback_points"]),
                    "fallback_rank_mean": float(fb.mean()) if fb.size else 0.0,
                    "fallback_rank_p95": float(np.percentile(fb, 95)) if fb.size else 0.0,
                    "top1_kept_fraction": float(np.mean(primary == top1)),
                    "empty_lists": int(np.count_nonzero(sizes_p == 0)),
                    "sum_n2_over_n": float(np.sum(sizes_p * sizes_p) / n),
                    "points": int(n),
                }
                if capacity_out is not None:
                    capacity_out.append(cap_info)
            point_to_buckets[:, rep] = primary
            confident = np.flatnonzero(top1_prob < float(cfg.assignment_threshold)).astype(np.int32)
            budget_points = int(confident.shape[0])
            if budget_points_override is not None:
                budget_points = int(budget_points_override)
            if cfg.copy_fraction is not None:
                budget_points = int(round(float(cfg.copy_fraction) * n))
            extra = max_assignments - 1
            geo_diag = {}
            if not cfg.copies_enabled or max_assignments <= 1 or cfg.assignment_strategy == "single":
                extra_ids = np.empty(0, dtype=np.int32)
                extra_lists = np.empty(0, dtype=np.int32)
                budget = 0
            elif cfg.assignment_strategy == "confidence_threshold":
                extra_ids = np.repeat(confident, extra)
                extra_lists = _copy_targets_excluding_primary(
                    top[confident, :max_assignments], primary[confident], extra
                ).reshape(-1)
                budget = budget_points * extra
            elif cfg.assignment_strategy == "geometric_spill_budget_matched" and budget_points <= 0:
                extra_ids = np.empty(0, dtype=np.int32)
                extra_lists = np.empty(0, dtype=np.int32)
                budget = 0
            elif cfg.assignment_strategy == "geometric_spill_budget_matched":
                spill_top = top[:, :max_assignments].copy()
                spill_top[:, 0] = primary
                extra_ids, extra_lists, geo_diag = _geometric_spill_copies(index_train, spill_top, budget_points, cfg)
                budget = budget_points * extra
            elif cfg.assignment_strategy == "random_geometric_budget_matched" and budget_points > 0:
                spill_top = top[:, :max_assignments].copy()
                spill_top[:, 0] = primary
                extra_ids, extra_lists, geo_diag = _geometric_spill_copies(
                    index_train, spill_top, budget_points, cfg, selection="random"
                )
                budget = budget_points * extra
            elif cfg.assignment_strategy == "confidence_budget_matched" and budget_points > 0:
                # The B points with the lowest router top-1 probability, copied into their next router-ranked lists.
                chosen = np.sort(np.argsort(top1_prob, kind="stable")[:budget_points]).astype(np.int32)
                extra_ids = np.repeat(chosen, extra)
                extra_lists = _copy_targets_excluding_primary(
                    top[chosen, :max_assignments], primary[chosen], extra
                ).reshape(-1)
                budget = budget_points * extra
            elif cfg.assignment_strategy in ("random_geometric_budget_matched", "confidence_budget_matched"):
                extra_ids = np.empty(0, dtype=np.int32)
                extra_lists = np.empty(0, dtype=np.int32)
                budget = 0
            else:
                raise ValueError(f"{cfg.assignment_strategy} is not supported with a substituted primary")
            rep_ids = np.concatenate([np.arange(n, dtype=np.int32), extra_ids.astype(np.int32, copy=False)])
            rep_buckets = np.concatenate([primary, extra_lists.astype(np.int32, copy=False)]).astype(np.int32, copy=False)
            lookups.append(_build_inverted_multi(rep_ids, rep_buckets, cfg.index_partitions))
            if stats is not None:
                sizes = np.bincount(rep_buckets, minlength=cfg.index_partitions)
                stats.append({
                    "rep": rep, "strategy": cfg.assignment_strategy, "points": int(n),
                    "primary_assignment": cfg.primary_assignment, "copies_enabled": bool(cfg.copies_enabled),
                    "copy_fraction": cfg.copy_fraction, "budget_points": int(budget_points),
                    "total_postings": int(n + extra_ids.shape[0]),
                    "copy_budget": int(budget), "extra_copies": int(extra_ids.shape[0]),
                    "replicated_points": int(np.unique(extra_ids).shape[0]),
                    "list_size_max": int(sizes.max()), "list_size_mean": float(sizes.mean()),
                    **geo_diag,
                })
        elif control_lookup:
            top, top1_prob = _router_topk_and_confidence(index_train, rep_weights, cfg, max_assignments)
            geo_diag: dict[str, object] = {}
            if cfg.assignment_strategy == "geometric_spill_budget_matched":
                budget_points = int(np.count_nonzero(top1_prob < float(cfg.assignment_threshold)))
                budget = budget_points * (max_assignments - 1)
                extra_ids, extra_lists, geo_diag = _geometric_spill_copies(index_train, top, budget_points, cfg)
                confident = np.flatnonzero(top1_prob < float(cfg.assignment_threshold))
                spilled = np.unique(extra_ids)
                union = np.union1d(confident, spilled).shape[0]
                geo_diag["jaccard_with_router_confidence"] = (
                    float(np.intersect1d(confident, spilled).shape[0] / union) if union else 1.0
                )
            else:
                extra_ids, extra_lists, budget = _replication_control_copies(top, top1_prob, cfg, rep)
            n = index_train.shape[0]
            point_to_buckets[:, rep] = top[:, 0]
            rep_ids = np.concatenate([np.arange(n, dtype=np.int32), extra_ids]).astype(np.int32, copy=False)
            rep_buckets = np.concatenate([top[:, 0], extra_lists]).astype(np.int32, copy=False)
            lookups.append(_build_inverted_multi(rep_ids, rep_buckets, cfg.index_partitions))
            if stats is not None:
                sizes = np.bincount(rep_buckets, minlength=cfg.index_partitions)
                stats.append({
                    "rep": rep, "strategy": cfg.assignment_strategy, "points": int(n),
                    "copy_budget": int(budget), "extra_copies": int(extra_ids.shape[0]),
                    "replicated_points": int(np.unique(extra_ids).shape[0]),
                    "list_size_max": int(sizes.max()), "list_size_mean": float(sizes.mean()),
                    **geo_diag,
                })
        elif adaptive_lookup:
            ids_parts: list[np.ndarray] = []
            bucket_parts: list[np.ndarray] = []
            top1_assign = np.empty(index_train.shape[0], dtype=np.int32)
            low_conf_points = 0
            fill = 0
            for start in range(0, index_train.shape[0], cfg.reassign_batch_size):
                end = min(start + cfg.reassign_batch_size, index_train.shape[0])
                logits = _router_forward(index_train[start:end], rep_weights)
                top_batch = _topk_sorted(logits, max_assignments)
                top1 = top_batch[:, 0].astype(np.int32, copy=False)
                top1_assign[fill : fill + top1.shape[0]] = top1
                top1_prob = _top1_probabilities(logits)
                batch_ids = np.arange(start, end, dtype=np.int32)
                ids_parts.append(batch_ids)
                bucket_parts.append(top1)
                low_conf = top1_prob < float(cfg.assignment_threshold)
                if np.any(low_conf):
                    low_conf_points += int(np.count_nonzero(low_conf))
                    exp_ids = batch_ids[low_conf]
                    exp_top = top_batch[low_conf]
                    for j in range(1, max_assignments):
                        ids_parts.append(exp_ids)
                        bucket_parts.append(exp_top[:, j].astype(np.int32, copy=False))
                fill += top1.shape[0]
            point_to_buckets[:, rep] = top1_assign
            rep_ids = np.concatenate(ids_parts, axis=0).astype(np.int32, copy=False)
            rep_buckets = np.concatenate(bucket_parts, axis=0).astype(np.int32, copy=False)
            lookups.append(_build_inverted_multi(rep_ids, rep_buckets, cfg.index_partitions))
            if stats is not None:
                sizes = np.bincount(rep_buckets, minlength=cfg.index_partitions)
                n = int(index_train.shape[0])
                stats.append({
                    "rep": rep, "strategy": cfg.assignment_strategy, "points": n,
                    "copy_budget": int(rep_ids.shape[0] - n), "extra_copies": int(rep_ids.shape[0] - n),
                    # Primaries and copies interleave per batch, so count the low-confidence points directly.
                    "replicated_points": low_conf_points if max_assignments > 1 else 0,
                    "budget_points": low_conf_points if max_assignments > 1 else 0,
                    "total_postings": int(rep_ids.shape[0]),
                    "list_size_max": int(sizes.max()), "list_size_mean": float(sizes.mean()),
                })
        else:
            counts = np.zeros(cfg.index_partitions, dtype=np.int64)
            assign = np.empty(index_train.shape[0], dtype=np.int32)
            fill = 0
            for start in range(0, index_train.shape[0], cfg.reassign_batch_size):
                end = min(start + cfg.reassign_batch_size, index_train.shape[0])
                logits = _router_forward(index_train[start:end], rep_weights)
                top_batch = _topk_sorted(logits, cfg.top_k_reassign)
                assign_batch = _greedy_reassign_with_counts(top_batch, counts)
                assign[fill : fill + assign_batch.shape[0]] = assign_batch
                fill += top_batch.shape[0]
            point_to_buckets[:, rep] = assign
            lookups.append(_build_inverted(assign, cfg.index_partitions))
    return lookups, point_to_buckets


def _collect_candidates(
    topm: np.ndarray,
    *,
    lookups: list[tuple[np.ndarray, np.ndarray]],
    min_reps: int,
    buffer: int,
) -> np.ndarray:
    _require_cpp_backend("candidate collection")
    return _collect_candidates_native(
        np.ascontiguousarray(topm, dtype=np.int32),
        lookups, int(min_reps), int(buffer),
    )


def _adc_serving_precompute(state: FitState, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare the query-independent serving inputs for the native ADC path.

    Returns ``(dim_perm, adc_precomp, centroids_used)`` where ``adc_precomp``
    holds the index-side ADC table terms ``||y||^2 + 2 C·y`` per
    (list, subquantizer, code). Centroids are metric-normalized here so the
    serving-side residual frame matches the frame the PQ codes were encoded
    in. Cached on the FitState because it only depends on build artifacts.
    """
    if state.adc_precompute is not None:
        return state.adc_precompute
    codebooks = state.pq_codebooks
    pq_m, ksub, dsub = codebooks.shape
    d_pad = pq_m * dsub
    centroids_used = _normalize_if_cosine(state.ivf_centroids, metric)
    dim_perm = (
        state.pq_dim_perm.astype(np.int32, copy=False)
        if state.pq_dim_perm is not None
        else np.arange(d_pad, dtype=np.int32)
    )
    centroids_pad = np.zeros((centroids_used.shape[0], d_pad), dtype=np.float32)
    centroids_pad[:, : centroids_used.shape[1]] = centroids_used
    centroids_grouped = centroids_pad[:, dim_perm].reshape(-1, pq_m, dsub)
    codebook_sq = np.sum(codebooks.astype(np.float32) ** 2, axis=2)  # (m, ksub)
    cross = np.einsum("ljr,jcr->ljc", centroids_grouped, codebooks, optimize=True)
    adc_precomp = np.ascontiguousarray(codebook_sq[None, :, :] + 2.0 * cross, dtype=np.float32)
    state.adc_precompute = (dim_perm, adc_precomp, centroids_used.astype(np.float32, copy=False))
    return state.adc_precompute


def _search_exact_batch(
    *,
    queries: np.ndarray,
    topm: np.ndarray,
    probe_counts: np.ndarray,
    state: FitState,
    train_view: np.ndarray,
    train_sq_norms: np.ndarray | None,
    metric: str,
    cfg: RouterConfig,
    buffer: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Serve an uncompressed batch through the exact-scoring C++ hot path.

    Collects each query's probed union (with the method's min_reps/buffer
    contract) and ranks it by exact similarity, parallel over queries.
    """
    _require_cpp_backend("exact batched query serving")
    metric_kind = 1 if metric == "l2" else 0
    sq_norms = (
        np.ascontiguousarray(train_sq_norms, dtype=np.float32)
        if train_sq_norms is not None
        else np.empty(0, dtype=np.float32)
    )
    retrieved, candidate_counts, timing = _search_exact_batch_native(
        np.ascontiguousarray(queries, dtype=np.float32),
        np.ascontiguousarray(topm, dtype=np.int32),
        np.ascontiguousarray(probe_counts, dtype=np.int32),
        state.lookups,
        np.ascontiguousarray(train_view, dtype=np.float32),
        sq_norms,
        metric_kind,
        int(cfg.k),
        int(cfg.min_reps),
        int(buffer),
    )
    return (
        np.asarray(retrieved, dtype=np.int32),
        np.asarray(candidate_counts, dtype=np.int32),
        {str(k): float(v) for k, v in dict(timing).items()},
    )


def _search_livfpq_batch(
    *,
    queries: np.ndarray,
    topm: np.ndarray,
    probe_counts: np.ndarray,
    keep_ctrl: np.ndarray,
    keep_mode: int,
    keep_lo: float,
    keep_hi: float,
    state: FitState,
    train_view: np.ndarray,
    train_sq_norms: np.ndarray | None,
    metric: str,
    cfg: RouterConfig,
    buffer: int,
    prefix_subquantizers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Run the LIVF+PQ serving batch through the C++ hot path.

    ``keep_mode`` 0 treats ``keep_ctrl`` as per-query keep fractions;
    ``keep_mode`` 1 treats it as per-query router difficulty, which the native
    path blends with prefix-score ambiguity into a keep fraction inside
    ``[keep_lo, keep_hi]``.
    """
    _require_cpp_backend("batched query serving")
    if state.pq_engine is None or state.pq_codebooks is None or state.pq_codes is None:
        raise RuntimeError("LIVF+PQ batched serving requires PQ codebooks and codes.")
    if state.ivf_list_ids is None or state.ivf_centroids is None:
        raise RuntimeError("LIVF+PQ batched serving requires IVF list ids and centroids.")
    if state.pq_engine.get_opq_matrix(copy=False) is not None:
        raise RuntimeError("LIVF+PQ batched C++ serving does not support OPQ; no fallback is allowed.")

    dim_perm, adc_precomp, centroids_used = _adc_serving_precompute(state, metric)
    metric_kind = 1 if metric == "l2" else 0
    queries_native = np.ascontiguousarray(queries, dtype=np.float32)
    topm_native = np.ascontiguousarray(topm, dtype=np.int32)
    probe_native = np.ascontiguousarray(probe_counts, dtype=np.int32)
    keep_native = np.ascontiguousarray(keep_ctrl, dtype=np.float32)
    list_ids_native = np.ascontiguousarray(state.ivf_list_ids, dtype=np.int32)
    codebooks_native = np.ascontiguousarray(state.pq_codebooks, dtype=np.float32)
    codes_native = np.ascontiguousarray(state.pq_codes, dtype=np.uint8)
    common_tail = (
        metric_kind,
        int(cfg.k),
        int(cfg.min_reps),
        int(buffer),
        int(bool(cfg.pq_prefilter_enabled)),
        int(prefix_subquantizers),
        int(cfg.pq_prefilter_min_candidates),
    )
    if cfg.exact_rerank_enabled:
        sq_norms = (
            np.ascontiguousarray(train_sq_norms, dtype=np.float32)
            if train_sq_norms is not None
            else np.empty(0, dtype=np.float32)
        )
        result = _search_livfpq_batch_native(
            queries_native,
            topm_native,
            probe_native,
            keep_native,
            state.lookups,
            np.ascontiguousarray(train_view, dtype=np.float32),
            sq_norms,
            list_ids_native,
            centroids_used,
            codebooks_native,
            codes_native,
            dim_perm,
            adc_precomp,
            *common_tail,
            int(cfg.return_candidates_k or max(cfg.k * 16, 256)),
            int(cfg.pq_bits),
            int(keep_mode),
            float(keep_lo),
            float(keep_hi),
        )
    else:
        result = _search_livfpq_codes_batch_native(
            queries_native,
            topm_native,
            probe_native,
            keep_native,
            state.lookups,
            list_ids_native,
            centroids_used,
            codebooks_native,
            codes_native,
            dim_perm,
            adc_precomp,
            *common_tail,
            int(cfg.pq_bits),
            int(keep_mode),
            float(keep_lo),
            float(keep_hi),
        )
    retrieved, candidate_counts, pre_counts, rerank_counts, keep_used, prefix_amb, timing = result
    return (
        np.asarray(retrieved, dtype=np.int32),
        np.asarray(candidate_counts, dtype=np.int32),
        np.asarray(pre_counts, dtype=np.int32),
        np.asarray(rerank_counts, dtype=np.int32),
        np.asarray(keep_used, dtype=np.float32),
        np.asarray(prefix_amb, dtype=np.float32),
        {str(k): float(v) for k, v in dict(timing).items()},
    )


class RouterFamily:
    name: str = ""
    init_mode: str = ""

    def __init__(self, cfg: RouterConfig) -> None:
        self.cfg = cfg

    def _initial_assignments(self, train: np.ndarray, data_root: Path, neighbors: np.ndarray | None = None) -> InitState:
        if self.cfg.init_mode == "kahip":
            return _kahip_assignments(train, neighbors, self.cfg)
        if self.cfg.init_mode == "hash":
            return _hash_assignments(train, self.cfg)
        if self.cfg.init_mode == "kmeans":
            return _kmeans_assignments(train, self.cfg, data_root)
        if self.cfg.init_mode == "ivf":
            return _ivf_assignments(train, self.cfg)
        raise ValueError(f"Unsupported init_mode: {self.cfg.init_mode}")

    def fit(
        self,
        bundle: LearnedDataset,
        exp_dir: Path,
        *,
        data_root: Path,
        router_checkpoint_dir: Path | None = None,
    ) -> FitState:
        fit_wall_start = time.perf_counter()
        banner("method", f"{self.cfg.method} | dataset={self.cfg.dataset} | init={self.cfg.init_mode}")
        info(
            f"router_train={bundle.router_train.shape[0]}, index_train={bundle.index_train.shape[0]}, "
            f"queries={bundle.queries.shape[0]}, dim={bundle.router_train.shape[1]}"
        )
        source_cfg: dict[str, object] | None = None
        shared_init = bool(self.cfg.train_from_shared_init)
        # Full-corpus labels over a router *sample* (GloVe, Deep): list assignments cover the whole corpus.
        full_labels = (
            self.cfg.label_source == "full" and bundle.label_source == "full" and bundle.sample_ids is not None
        )
        if self.cfg.label_source == "full" and bundle.label_source != "full":
            raise ValueError("label_source='full' needs a bundle loaded with label_source='full'")
        if shared_init and router_checkpoint_dir is None:
            raise ValueError(f"{self.cfg.method} trains on the shared k-means/PQ state of a main LIVF+PQ cell")
        if router_checkpoint_dir is None or shared_init:
            init_t0 = time.perf_counter()
            if shared_init:
                # Fresh router, k-means lists and PQ state of the main cell: no re-clustering.
                _w, _a, ckpt_init, _timings, source_cfg = _load_router_checkpoint(router_checkpoint_dir, self.cfg)
                self.cfg = _resolve_ablation_from_checkpoint(self.cfg, source_cfg)
                init_state = _shared_kmeans_init(bundle.router_train, ckpt_init.ivf_centroids, self.cfg)
                info(f"  - shared k-means init and PQ state from {Path(router_checkpoint_dir).resolve()}")
            else:
                init_state = self._initial_assignments(bundle.router_train, data_root, bundle.router_neighbors)
            if full_labels:
                init_state = _expand_init_to_corpus(init_state, bundle.index_train, self.cfg)
            initialization_seconds = time.perf_counter() - init_t0
            train_assignments = np.empty_like(init_state.assignments)
            weights: list[RouterWeights] = []
            train_trace: list[dict[str, object]] = []
            t0 = time.perf_counter()
            for rep in range(self.cfg.repetitions):
                learned_assign, rep_weights = _fit_single_rep(
                    rep,
                    bundle.router_train,
                    bundle.router_neighbors,
                    init_state.assignments[rep],
                    self.cfg,
                    corpus=bundle.index_train if full_labels else None,
                    trace=train_trace,
                )
                train_assignments[rep] = learned_assign
                weights.append(rep_weights)
            train_seconds = time.perf_counter() - t0
            write_json(
                ensure_dir(exp_dir) / "train_trace.json",
                {
                    "method": self.cfg.method, "dataset": self.cfg.dataset, "seed": int(self.cfg.seed),
                    "epochs": int(self.cfg.epochs), "reassign_interval": int(self.cfg.reassign_interval),
                    "label_source": self.cfg.label_source, "frozen_lists": bool(shared_init),
                    "points_reassigned": int(init_state.assignments.shape[1]),
                    "trace": train_trace,
                    "reassign_rounds": [
                        {"rep": e["rep"], "epoch": e["epoch"], "share_moved": e["moved"]}
                        for e in train_trace if e.get("reassigned")
                    ],
                },
            )
        else:
            weights, train_assignments, init_state, source_timings, source_cfg = _load_router_checkpoint(
                router_checkpoint_dir,
                self.cfg,
            )
            initialization_seconds = float(source_timings.get("initialization_s", 0.0))
            train_seconds = float(source_timings.get("router_train_s", source_timings.get("train_s", 0.0)))
            # Causal LIVF+PQ ablations inherit the full build's resolved
            # planner policy. Learned controls may also reuse an initialization
            # checkpoint, but keep their own serving configuration unchanged.
            if self.cfg.method in _ABLATION_BEHAVIOR_FIELDS:
                self.cfg = _resolve_ablation_from_checkpoint(self.cfg, source_cfg)
            info(f"  - reusing router checkpoint: {Path(router_checkpoint_dir).resolve()}")

        index_build_t0 = time.perf_counter()
        t0 = time.perf_counter()
        replication_stats: list[dict[str, object]] = []
        capacity_stats: list[dict[str, object]] = []
        kmeans_primary_ids = None
        budget_override = None
        if shared_init:
            ckpt_staging = Path(router_checkpoint_dir).expanduser().resolve() / "staging"
            kmeans_primary_ids = np.load(ckpt_staging / "ivf_list_ids_index.npy").astype(np.int32, copy=False)
            main_stats = json.loads((ckpt_staging / "replication_stats.json").read_text(encoding="utf-8"))
            main_stats = main_stats[0] if isinstance(main_stats, list) else main_stats
            budget_override = int(main_stats.get("budget_points", main_stats["replicated_points"]))
        elif self.cfg.primary_assignment == "kmeans":
            if router_checkpoint_dir is not None:
                # k-means cells run at L-IVF's copy budget B; a frozen-router checkpoint recorded it from the main cell.
                ck_stats_path = Path(router_checkpoint_dir).expanduser().resolve() / "staging" / "replication_stats.json"
                if ck_stats_path.exists():
                    ck_stats = json.loads(ck_stats_path.read_text(encoding="utf-8"))
                    ck_stats = ck_stats[0] if isinstance(ck_stats, list) else ck_stats
                    budget_override = int(ck_stats.get("budget_points", ck_stats["replicated_points"]))
            if init_state.ivf_centroids is None:
                raise ValueError("primary_assignment='kmeans' needs the k-means initialisation state")
            kmeans_primary_ids = _ivf_list_ids(bundle.index_train, init_state.ivf_centroids, self.cfg.metric)
        trained_ids = train_assignments[0] if self.cfg.primary_assignment == "as_trained" else None
        lookups, point_to_buckets = _full_index_lookups(
            bundle.index_train, weights, self.cfg, stats=replication_stats,
            kmeans_list_ids=kmeans_primary_ids, capacity_out=capacity_stats,
            budget_points_override=budget_override, trained_list_ids=trained_ids,
        )
        list_centroids = None
        if self.cfg.query_routing == "list_centroids":
            view = _geo_view(bundle.index_train, self.cfg.metric)
            list_centroids, valid_lists = _list_centroids(view, point_to_buckets[:, 0], self.cfg.index_partitions)
            list_centroids = list_centroids.astype(np.float32, copy=True)
            list_centroids[~valid_lists] = np.nan
            np.save(ensure_dir(exp_dir / "staging") / "list_centroids.npy", list_centroids)
        lookup_seconds = time.perf_counter() - t0
        if capacity_stats:
            write_json(ensure_dir(exp_dir / "staging") / "capacity_stats.json", capacity_stats[0])
            info(
                f"  - capacity-capped primaries: cap={capacity_stats[0]['cap']}, "
                f"max list {capacity_stats[0]['max_list']}, fallback {capacity_stats[0]['fallback_points']}"
            )
        if replication_stats:
            # Outside the manifest's index-file list: provenance only, never counted as index bytes.
            write_json(ensure_dir(exp_dir / "staging") / "replication_stats.json", replication_stats)
            for item in replication_stats:
                info(
                    f"  - replication ({item['strategy']}): {item['extra_copies']} extra copies "
                    f"of {item['replicated_points']} points (budget {item['copy_budget']}), "
                    f"largest list {item['list_size_max']}"
                )
        ivf_list_ids = None
        pq_codebooks = None
        pq_codes = None
        pq_engine = None
        pq_dim_perm = None
        planner_metadata = _planner_metadata_from_config(self.cfg)
        if init_state.ivf_centroids is not None:
            ivf_list_ids = (
                kmeans_primary_ids
                if kmeans_primary_ids is not None
                else _ivf_list_ids(bundle.index_train, init_state.ivf_centroids, self.cfg.metric)
            )
            if self.cfg.pq_enabled and self.cfg.diagnostic_planner_enabled:
                training_diagnostics = _router_training_diagnostics(
                    router_train=bundle.router_train,
                    weights=weights,
                    init_assignments=init_state.assignments,
                    train_assignments=train_assignments,
                    ivf_list_ids=ivf_list_ids,
                    cfg=self.cfg,
                )
                self.cfg, planner_metadata = _apply_diagnostic_planner(self.cfg, training_diagnostics)
                info(
                    "  - diagnostic planner: "
                    f"pq_m={self.cfg.pq_m}, pq_bits={self.cfg.pq_bits}, "
                    f"keep={self.cfg.adaptive_keep_min_fraction:.2f}-{self.cfg.adaptive_keep_max_fraction:.2f}"
                )
            if self.cfg.pq_enabled and shared_init:
                pq_codebooks, pq_codes, pq_engine, pq_dim_perm = _load_shared_pq(ckpt_staging, self.cfg)
            elif self.cfg.pq_enabled:
                pq_codebooks, pq_codes, pq_engine, pq_dim_perm = _build_pq_artifacts(
                    bundle.index_train,
                    centroids=init_state.ivf_centroids,
                    list_ids=ivf_list_ids,
                    cfg=self.cfg,
                )
                if self.cfg.diagnostic_planner_enabled:
                    pq_diagnostics = _pq_reconstruction_diagnostics(
                        index_train=bundle.index_train,
                        centroids=init_state.ivf_centroids,
                        list_ids=ivf_list_ids,
                        pq_codes=pq_codes,
                        pq_engine=pq_engine,
                        pq_dim_perm=pq_dim_perm if self.cfg.pq_subquantizer_reorder else None,
                        cfg=self.cfg,
                    )
                    self.cfg, planner_metadata = _finalize_diagnostic_planner_after_pq(
                        self.cfg,
                        planner_metadata,
                        pq_diagnostics,
                    )
                    info(
                        "  - PQ planner diagnostics: "
                        f"distortion={pq_diagnostics['pq_distortion_ratio']:.3f}, "
                        f"prefix_ambiguity={pq_diagnostics['prefix_pq_ambiguity']:.3f}, "
                        f"keep={self.cfg.adaptive_keep_min_fraction:.2f}-{self.cfg.adaptive_keep_max_fraction:.2f}"
                    )
                if pq_engine.get_opq_matrix() is not None:
                    exp_dir.mkdir(parents=True, exist_ok=True)
                    np.save(exp_dir / "opq_matrix.npy", pq_engine.get_opq_matrix())
        # Auto-calibrate entropy_scale if requested
        calibrated_entropy_scale = None
        if self.cfg.entropy_scale_auto and self.cfg.probing_strategy == "entropy_adaptive":
            sample_n = min(2000, bundle.router_train.shape[0])
            sample_idx = np.random.RandomState(self.cfg.seed).choice(
                bundle.router_train.shape[0], sample_n, replace=False,
            )
            sample_data = bundle.router_train[sample_idx].astype(np.float32, copy=False)
            # Compute average entropy across repetitions
            entropies = np.zeros(sample_n, dtype=np.float32)
            for w in weights:
                logits = _router_forward(sample_data, w)
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
                entropies += ent
            entropies /= len(weights)
            calibrated_entropy_scale = _calibrate_entropy_scale(
                entropies,
                partitions=self.cfg.index_partitions,
                m_base=self.cfg.m_base,
            )
            info(f"  - calibrated entropy_scale: {calibrated_entropy_scale:.3f} (was {self.cfg.entropy_scale})")
        geo_signal = None
        if self.cfg.probing_signal in ("geometric", "centroid"):
            if self.cfg.probing_strategy != "entropy_adaptive":
                raise ValueError("a geometric or centroid probing signal needs entropy-adaptive probing")
            geo_signal = _build_geo_signal(bundle.index_train, point_to_buckets, weights, self.cfg)
            np.savez(ensure_dir(exp_dir / "staging") / "geo_signal.npz", **geo_signal)
            info(
                f"  - geometric probing signal: tau={float(geo_signal['tau'][0]):.4g}, "
                f"{int(np.count_nonzero(np.isfinite(geo_signal['c_norm2'])))} non-empty list centroids"
            )
        elif self.cfg.probing_signal != "router":
            raise ValueError(f"unknown probing_signal {self.cfg.probing_signal!r}")
        entropy_sample = None
        if self.cfg.entropy_scale_auto_serving:
            entropy_sample = _routing_entropy_sample(bundle, weights, geo_signal, self.cfg)
            np.save(ensure_dir(exp_dir / "staging") / "entropy_sample.npy", entropy_sample)
        entropy_reference = None
        if self.cfg.probe_allocation == "entropy_rank":
            entropy_reference = _entropy_reference_quantiles(bundle.router_train, weights, self.cfg)
            np.savez(ensure_dir(exp_dir / "staging") / "entropy_reference.npz", quantiles=entropy_reference)
        elif self.cfg.probe_allocation != "formula":
            raise ValueError(f"unknown probe_allocation {self.cfg.probe_allocation!r}")
        if self.cfg.query_routing not in ("router", "kmeans_centroids", "list_centroids"):
            raise ValueError(f"unknown query_routing {self.cfg.query_routing!r}")
        index_seconds = time.perf_counter() - index_build_t0
        artifact_t0 = time.perf_counter()
        _write_training_artifacts(
            exp_dir,
            self.cfg,
            weights,
            lookups,
            point_to_buckets,
            train_assignments,
            train_seconds,
            lookup_seconds,
            ivf_centroids=init_state.ivf_centroids,
            ivf_perms=init_state.ivf_perms,
            ivf_inv_perms=init_state.ivf_inv_perms,
            ivf_list_ids=ivf_list_ids,
            pq_codebooks=pq_codebooks,
            pq_codes=pq_codes,
            pq_dim_perm=pq_dim_perm,
            calibrated_entropy_scale=calibrated_entropy_scale,
            planner_metadata=planner_metadata,
        )
        if router_checkpoint_dir is not None:
            checkpoint_dir = Path(router_checkpoint_dir).expanduser().resolve()
            contract = (
                _ablation_config_contract(source_cfg=source_cfg or {}, resolved_cfg=self.cfg)
                if self.cfg.method in _ABLATION_BEHAVIOR_FIELDS
                else {
                    "status": "validated",
                    "purpose": "reuse_identical_trained_router",
                    "source_method": source_cfg.get("method") if source_cfg is not None else None,
                    "target_method": self.cfg.method,
                }
            )
            centroids_path = checkpoint_dir / "staging" / "ivf_centroids.npy"
            shared_components = (
                ["ivf_centroids", "ivf_list_ids_index", "pq_codebooks", "pq_codes", "pq_dim_perm", "copy_budget"]
                if shared_init
                else ["router_weights", "training_assignments"]
            )
            if centroids_path.exists() and not shared_init:
                shared_components.append("ivf_centroids")
            write_json(
                exp_dir / "router_checkpoint_lineage.json",
                {
                    "source": str(checkpoint_dir),
                    "source_method": source_cfg.get("method") if source_cfg is not None else None,
                    "source_router_weights_sha256": _sha256_file(
                        checkpoint_dir / "models" / "router_weights.npz"
                    ),
                    "source_assignments_sha256": _sha256_file(
                        checkpoint_dir / "staging" / "assignments.npy"
                    ),
                    "source_centroids_sha256": (
                        _sha256_file(centroids_path) if centroids_path.exists() else None
                    ),
                    "shared_components": shared_components,
                    "rebuilt_components": ["materialized_postings", "pq_codes", "serving_policy"],
                    "ablation_contract": contract,
                },
            )
        write_index_manifest(exp_dir)
        artifact_write_seconds = time.perf_counter() - artifact_t0
        build_total_seconds = (
            float(initialization_seconds)
            + float(train_seconds)
            + float(index_seconds)
            + float(artifact_write_seconds)
        )
        build_wall_seconds = time.perf_counter() - fit_wall_start
        write_json(
            exp_dir / "train_metrics.json",
            {
                "dataset": self.cfg.dataset,
                "method": self.cfg.method,
                "initialization_s": initialization_seconds,
                "router_train_s": train_seconds,
                "train_s": train_seconds,
                "full_index_lookup_s": lookup_seconds,
                "index_build_compute_s": index_seconds,
                "artifact_write_s": artifact_write_seconds,
                "build_total_s": build_total_seconds,
                "build_wall_s": build_wall_seconds,
                "reused_router_checkpoint": router_checkpoint_dir is not None,
                "calibrated_entropy_scale": calibrated_entropy_scale,
                "effective_entropy_scale": (
                    calibrated_entropy_scale
                    if calibrated_entropy_scale is not None
                    else float(self.cfg.entropy_scale)
                ),
            },
        )
        return FitState(
            exp_dir=exp_dir,
            weights=weights,
            lookups=lookups,
            point_to_buckets=point_to_buckets,
            train_seconds=train_seconds,
            index_seconds=index_seconds,
            ivf_centroids=init_state.ivf_centroids,
            ivf_perms=init_state.ivf_perms,
            ivf_inv_perms=init_state.ivf_inv_perms,
            ivf_list_ids=ivf_list_ids,
            pq_codebooks=pq_codebooks,
            pq_codes=pq_codes,
            pq_engine=pq_engine,
            pq_dim_perm=pq_dim_perm,
            calibrated_entropy_scale=calibrated_entropy_scale,
            planner_metadata=planner_metadata,
            geo_signal=geo_signal,
            entropy_reference=entropy_reference,
            entropy_sample=entropy_sample,
            list_centroids=list_centroids,
        )

    def evaluate(
        self,
        bundle: LearnedDataset,
        state: FitState,
        *,
        probe_depth: int,
        diagnostic: bool = False,
        query_limit: int | None = None,
        compute_quality: bool = True,
    ) -> QueryResult:
        if diagnostic and not compute_quality:
            raise ValueError("diagnostic evaluation requires quality computation")
        if query_limit is not None:
            limit = min(max(0, int(query_limit)), int(bundle.queries.shape[0]))
            bundle = replace(
                bundle,
                queries=bundle.queries[:limit],
                eval_neighbors=bundle.eval_neighbors[:limit],
            )
        metric = self.cfg.metric
        adaptive_probing = self.cfg.probing_strategy == "entropy_adaptive"
        m_cap = int(min(self.cfg.index_partitions, self.cfg.m_max if adaptive_probing else int(probe_depth)))
        if self.cfg.probe_allocation == "entropy_rank":
            m_cap = int(min(self.cfg.index_partitions, 3 * int(probe_depth)))
        if self.cfg.repetitions == 1 and self.cfg.min_reps <= 1:
            # Single-repetition methods (LIVF and LIVF+PQ) define the
            # candidate pool as the full union of probed lists. The legacy
            # BLISS-style buffer heuristic silently truncated that union by
            # (frequency, ascending id), which biased away exactly the
            # difficult high-entropy queries; a bound equal to the total
            # posting size can never bind.
            buffer = max(self.cfg.k, sum(int(ids.shape[0]) for _, ids in state.lookups))
        else:
            # Repeated-lookup methods such as BLISS keep the original
            # frequency-aware truncation buffer, which is part of their
            # published serving semantics.
            _, buffer = _query_buffer(
                index_full_dataset=True,
                n_points=bundle.index_train.shape[0],
                repetitions=self.cfg.repetitions,
                probe_depth=m_cap,
                partitions=self.cfg.index_partitions,
                min_reps=self.cfg.min_reps,
                k=self.cfg.k,
            )
        # Codes-only serving deliberately has no corpus-vector input. Keep an
        # empty shape-compatible view for the shared Python call signature;
        # the raw-free native endpoint never receives it.
        train_view = (
            bundle.index_train.astype(np.float32, copy=False)
            if self.cfg.exact_rerank_enabled
            else np.empty((0, bundle.index_train.shape[1]), dtype=np.float32)
        )
        query_view = bundle.queries.astype(np.float32, copy=False)
        train_sq_norms = None
        if metric == "cosine":
            query_view = _normalize_if_cosine(bundle.queries, metric)
            if self.cfg.exact_rerank_enabled:
                train_view = _normalize_if_cosine(bundle.index_train, metric)
        elif metric == "l2" and self.cfg.exact_rerank_enabled:
            train_sq_norms = np.sum(bundle.index_train * bundle.index_train, axis=1).astype(np.float32, copy=False)

        n_queries = bundle.queries.shape[0]
        mem_before = _rss_mb()
        t0 = time.perf_counter()
        cpu_t0 = time.process_time()
        retrieved = np.full((n_queries, self.cfg.k), -1, dtype=np.int32)
        candidate_counts = np.zeros(n_queries, dtype=np.int32)
        pre_prefilter_counts = np.zeros(n_queries, dtype=np.int32) if diagnostic else None
        rerank_counts = np.zeros(n_queries, dtype=np.int32) if diagnostic else None
        keep_fractions = np.zeros(n_queries, dtype=np.float32) if diagnostic else None
        probe_count_trace = np.zeros(n_queries, dtype=np.int32) if diagnostic else None
        router_entropy_trace = np.zeros(n_queries, dtype=np.float32) if diagnostic else None
        difficulty_score_trace = np.zeros(n_queries, dtype=np.float32) if diagnostic else None
        prefix_ambiguity_trace = np.full(n_queries, np.nan, dtype=np.float32) if diagnostic else None
        t_probe_total = 0.0
        t_collect_total = 0.0
        t_rerank_total = 0.0
        # Precompute PQ constants outside per-query loop
        _pq_enabled = self.cfg.pq_enabled
        if _pq_enabled:
            _require_cpp_backend("query serving")
        if self.cfg.pq_prefilter_enabled and not _fused_prefilter_enabled(self.cfg):
            raise RuntimeError("LIVF+PQ PQ prefilter requires the query-level C++ fused prefilter; no fallback is allowed.")
        if _pq_enabled and state.pq_codebooks is not None:
            _pq_j_sub = int(min(self.cfg.pq_prefilter_subquantizers, state.pq_codebooks.shape[0]))
        else:
            _pq_j_sub = 0
        if _pq_enabled:
            native_timing = {"collect_s": 0.0, "prefilter_s": 0.0, "adc_s": 0.0, "rerank_s": 0.0}
            t_native_total = 0.0
            for start in range(0, n_queries, self.cfg.query_batch_size):
                end = min(start + self.cfg.query_batch_size, n_queries)
                batch = bundle.queries[start:end]
                batch_query_view = query_view[start:end]
                t_probe_start = time.perf_counter()
                stacked, probe_counts, entropy_avg = _route_queries(
                    batch, state, self.cfg, probe_depth=int(probe_depth), m_cap=m_cap,
                    adaptive_probing=adaptive_probing, metric=metric,
                )
                if diagnostic:
                    t_probe_total += time.perf_counter() - t_probe_start
                    if probe_count_trace is not None:
                        probe_count_trace[start:end] = probe_counts
                    if router_entropy_trace is not None:
                        router_entropy_trace[start:end] = entropy_avg
                # Keep policy: mode 1 hands per-query router difficulty to the
                # native path, which blends it with prefix-score ambiguity;
                # mode 0 passes explicit keep fractions (fixed keep, or
                # router-difficulty keep without the prefix signal).
                if self.cfg.pq_prefilter_enabled and self.cfg.adaptive_keep_enabled:
                    components = _adaptive_keep_components_batch(
                        entropy=entropy_avg,
                        probe_counts=probe_counts,
                        cfg=self.cfg,
                        m_cap=m_cap,
                    )
                    if self.cfg.difficulty_keep_enabled:
                        keep_mode = 1
                        keep_ctrl_vec = components["router_difficulty"].astype(np.float32, copy=False)
                    else:
                        keep_mode = 0
                        keep_ctrl_vec = components["keep_fraction"].astype(np.float32, copy=False)
                elif self.cfg.pq_prefilter_enabled:
                    keep_mode = 0
                    keep_ctrl_vec = np.full(end - start, float(self.cfg.pq_prefilter_keep_fraction), dtype=np.float32)
                else:
                    keep_mode = 0
                    keep_ctrl_vec = np.ones(end - start, dtype=np.float32)

                t_native_start = time.perf_counter()
                (
                    batch_retrieved,
                    batch_candidate_counts,
                    batch_pre_counts,
                    batch_rerank_counts,
                    batch_keep_used,
                    batch_prefix_amb,
                    batch_timing,
                ) = _search_livfpq_batch(
                    queries=batch_query_view,
                    topm=stacked,
                    probe_counts=probe_counts,
                    keep_ctrl=keep_ctrl_vec,
                    keep_mode=keep_mode,
                    keep_lo=float(self.cfg.adaptive_keep_min_fraction),
                    keep_hi=float(self.cfg.adaptive_keep_max_fraction),
                    state=state,
                    train_view=train_view,
                    train_sq_norms=train_sq_norms,
                    metric=metric,
                    cfg=self.cfg,
                    buffer=buffer,
                    prefix_subquantizers=_pq_j_sub,
                )
                t_native_total += time.perf_counter() - t_native_start
                retrieved[start:end] = batch_retrieved
                candidate_counts[start:end] = batch_candidate_counts
                if diagnostic:
                    if pre_prefilter_counts is not None:
                        pre_prefilter_counts[start:end] = batch_pre_counts
                    if rerank_counts is not None:
                        rerank_counts[start:end] = batch_rerank_counts
                    if keep_fractions is not None and self.cfg.pq_prefilter_enabled:
                        keep_fractions[start:end] = batch_keep_used
                    if prefix_ambiguity_trace is not None:
                        prefix_ambiguity_trace[start:end] = batch_prefix_amb
                    if difficulty_score_trace is not None:
                        if keep_mode == 1:
                            lo = min(self.cfg.adaptive_keep_min_fraction, self.cfg.adaptive_keep_max_fraction)
                            hi = max(self.cfg.adaptive_keep_min_fraction, self.cfg.adaptive_keep_max_fraction)
                            span = max(hi - lo, 1e-9)
                            difficulty_score_trace[start:end] = np.clip(
                                (batch_keep_used - lo) / span, 0.0, 1.0
                            ).astype(np.float32, copy=False)
                        elif self.cfg.pq_prefilter_enabled and self.cfg.adaptive_keep_enabled:
                            difficulty_score_trace[start:end] = components["difficulty_score"].astype(
                                np.float32,
                                copy=False,
                            )
                        else:
                            difficulty_score_trace[start:end] = 0.0
                for key in native_timing:
                    native_timing[key] += float(batch_timing.get(key, 0.0))

            total_s = time.perf_counter() - t0
            query_cpu_s = time.process_time() - cpu_t0
            mem_after = _rss_mb()
            if compute_quality:
                recalls = recall_profile(retrieved, bundle.eval_neighbors)
                # Explicitly configured tiny tests may not retrieve ten items.  A
                # paper run (k=100) always takes the strict Recall@10 branch.
                recall = recalls[10]
                if recall is None:
                    available_k = min(10, retrieved.shape[1], bundle.eval_neighbors.shape[1])
                    recall = recall_at_k(retrieved, bundle.eval_neighbors, available_k)
            else:
                recalls = {1: None, 10: None, 100: None}
                recall = float("nan")
            qps = float(n_queries / total_s) if total_s > 0 else None

            timing_breakdown = None
            avg_before_pf = None
            avg_rerank = None
            avg_keep_fraction = None
            avg_probe_count = None
            per_query_list = None
            if diagnostic:
                timing_breakdown = {
                    "probe_s": round(t_probe_total, 6),
                    "collect_s": round(native_timing["collect_s"], 6),
                    "prefilter_s": round(native_timing["prefilter_s"], 6),
                    "adc_s": round(native_timing["adc_s"], 6),
                    "rerank_s": round(native_timing["rerank_s"], 6),
                    "native_search_s": round(t_native_total, 6),
                    "total_s": round(total_s, 6),
                }
                if pre_prefilter_counts is not None:
                    avg_before_pf = float(np.mean(pre_prefilter_counts))
                if rerank_counts is not None:
                    avg_rerank = float(np.mean(rerank_counts))
                if keep_fractions is not None and self.cfg.pq_prefilter_enabled:
                    active_keep = keep_fractions[keep_fractions > 0.0]
                    avg_keep_fraction = (
                        float(np.mean(active_keep)) if active_keep.size else float(self.cfg.pq_prefilter_keep_fraction)
                    )
                if probe_count_trace is not None:
                    avg_probe_count = float(np.mean(probe_count_trace))
                per_query_profiles = per_query_recall_profile(retrieved, bundle.eval_neighbors)
                legacy_recalls = per_query_profiles[10]
                if legacy_recalls is None:
                    available_k = min(10, retrieved.shape[1], bundle.eval_neighbors.shape[1])
                    legacy_recalls = per_query_recalls(retrieved, bundle.eval_neighbors, available_k)
                per_query_list = []
                for qi in range(n_queries):
                    row: dict = {
                        "top10": " ".join(str(int(v)) for v in retrieved[qi, :10]),  # for 1/Ratio@10 at export
                        "recall": float(legacy_recalls[qi]),
                        "recall_at_1": (
                            float(per_query_profiles[1][qi]) if per_query_profiles[1] is not None else None
                        ),
                        "recall_at_10": (
                            float(per_query_profiles[10][qi]) if per_query_profiles[10] is not None else None
                        ),
                        "recall_at_100": (
                            float(per_query_profiles[100][qi]) if per_query_profiles[100] is not None else None
                        ),
                        "candidates_after": int(candidate_counts[qi]),
                    }
                    if probe_count_trace is not None:
                        row["probe_count"] = int(probe_count_trace[qi])
                    if router_entropy_trace is not None:
                        row["router_entropy"] = float(router_entropy_trace[qi])
                        row["router_entropy_norm"] = float(
                            router_entropy_trace[qi] / max(float(np.log(max(self.cfg.index_partitions, 2))), 1e-6)
                        )
                    if difficulty_score_trace is not None:
                        row["difficulty_score"] = float(difficulty_score_trace[qi])
                    if prefix_ambiguity_trace is not None and np.isfinite(prefix_ambiguity_trace[qi]):
                        row["prefix_pq_ambiguity"] = float(prefix_ambiguity_trace[qi])
                    if pre_prefilter_counts is not None:
                        row["candidates_before"] = int(pre_prefilter_counts[qi])
                    if rerank_counts is not None:
                        row["rerank_count"] = int(rerank_counts[qi])
                    if keep_fractions is not None and self.cfg.pq_prefilter_enabled:
                        row["keep_fraction"] = float(keep_fractions[qi])
                    per_query_list.append(row)

            avg_prefix_ambiguity = None
            if diagnostic and prefix_ambiguity_trace is not None:
                finite_amb = prefix_ambiguity_trace[np.isfinite(prefix_ambiguity_trace)]
                if finite_amb.size:
                    avg_prefix_ambiguity = float(np.mean(finite_amb))
            return QueryResult(
                probe_depth=probe_depth,
                recall_at_10=recall,
                avg_computations=float(np.mean(candidate_counts)),
                computation_min=float(np.min(candidate_counts)),
                computation_max=float(np.max(candidate_counts)),
                qps=qps,
                query_mem_delta_mb=max(0.0, float(mem_after) - float(mem_before)),
                timing_breakdown=timing_breakdown,
                candidates_before_prefilter=avg_before_pf,
                exact_rerank_count=avg_rerank,
                avg_keep_fraction=avg_keep_fraction,
                avg_probe_count=avg_probe_count,
                avg_prefix_ambiguity=avg_prefix_ambiguity,
                per_query=per_query_list,
                recall_at_1=recalls[1],
                recall_at_100=recalls[100],
                query_cpu_s=float(query_cpu_s),
            )
        # Non-PQ serving path: probe, collect, exact rerank. Every pq_enabled
        # configuration returns through the batched native path above.
        for start in range(0, n_queries, self.cfg.query_batch_size):
            end = min(start + self.cfg.query_batch_size, n_queries)
            batch = bundle.queries[start:end]
            batch_query_view = query_view[start:end]
            t_probe_start = time.perf_counter()
            stacked, probe_counts, entropy_avg = _route_queries(
                batch, state, self.cfg, probe_depth=int(probe_depth), m_cap=m_cap,
                adaptive_probing=adaptive_probing, metric=metric,
            )
            if diagnostic:
                t_probe_total += time.perf_counter() - t_probe_start
                if router_entropy_trace is not None:
                    router_entropy_trace[start:end] = entropy_avg
                if probe_count_trace is not None:
                    probe_count_trace[start:end] = probe_counts
            batch_retrieved, batch_candidate_counts, batch_timing = _search_exact_batch(
                queries=batch_query_view,
                topm=stacked,
                probe_counts=probe_counts,
                state=state,
                train_view=train_view,
                train_sq_norms=train_sq_norms,
                metric=metric,
                cfg=self.cfg,
                buffer=buffer,
            )
            retrieved[start:end] = batch_retrieved
            candidate_counts[start:end] = batch_candidate_counts
            if diagnostic:
                if pre_prefilter_counts is not None:
                    pre_prefilter_counts[start:end] = batch_candidate_counts
                if rerank_counts is not None:
                    rerank_counts[start:end] = batch_candidate_counts
                t_collect_total += float(batch_timing.get("collect_s", 0.0))
                t_rerank_total += float(batch_timing.get("rerank_s", 0.0))
        total_s = time.perf_counter() - t0
        query_cpu_s = time.process_time() - cpu_t0
        mem_after = _rss_mb()

        if compute_quality:
            recalls = recall_profile(retrieved, bundle.eval_neighbors)
            recall = recalls[10]
            if recall is None:
                available_k = min(10, retrieved.shape[1], bundle.eval_neighbors.shape[1])
                recall = recall_at_k(retrieved, bundle.eval_neighbors, available_k)
        else:
            recalls = {1: None, 10: None, 100: None}
            recall = float("nan")
        qps = float(n_queries / total_s) if total_s > 0 else None

        timing_breakdown = None
        avg_before_pf = None
        avg_rerank = None
        avg_keep_fraction = None
        avg_probe_count = None
        per_query_list = None
        if diagnostic:
            timing_breakdown = {
                "probe_s": round(t_probe_total, 6),
                "collect_s": round(t_collect_total, 6),
                "rerank_s": round(t_rerank_total, 6),
                "total_s": round(total_s, 6),
            }
            if pre_prefilter_counts is not None:
                avg_before_pf = float(np.mean(pre_prefilter_counts))
            if rerank_counts is not None:
                avg_rerank = float(np.mean(rerank_counts))
            if keep_fractions is not None and self.cfg.pq_prefilter_enabled:
                active_keep = keep_fractions[keep_fractions > 0.0]
                avg_keep_fraction = float(np.mean(active_keep)) if active_keep.size else float(self.cfg.pq_prefilter_keep_fraction)
            if probe_count_trace is not None:
                avg_probe_count = float(np.mean(probe_count_trace))
            per_query_profiles = per_query_recall_profile(retrieved, bundle.eval_neighbors)
            legacy_recalls = per_query_profiles[10]
            if legacy_recalls is None:
                available_k = min(10, retrieved.shape[1], bundle.eval_neighbors.shape[1])
                legacy_recalls = per_query_recalls(retrieved, bundle.eval_neighbors, available_k)
            per_query_list = []
            for qi in range(n_queries):
                row: dict = {
                    "top10": " ".join(str(int(v)) for v in retrieved[qi, :10]),  # for 1/Ratio@10 at export
                    "recall": float(legacy_recalls[qi]),
                    "recall_at_1": (
                        float(per_query_profiles[1][qi]) if per_query_profiles[1] is not None else None
                    ),
                    "recall_at_10": (
                        float(per_query_profiles[10][qi]) if per_query_profiles[10] is not None else None
                    ),
                    "recall_at_100": (
                        float(per_query_profiles[100][qi]) if per_query_profiles[100] is not None else None
                    ),
                    "candidates_after": int(candidate_counts[qi]),
                }
                if probe_count_trace is not None:
                    row["probe_count"] = int(probe_count_trace[qi])
                if router_entropy_trace is not None:
                    row["router_entropy"] = float(router_entropy_trace[qi])
                    row["router_entropy_norm"] = float(
                        router_entropy_trace[qi] / max(float(np.log(max(self.cfg.index_partitions, 2))), 1e-6)
                    )
                if difficulty_score_trace is not None:
                    row["difficulty_score"] = float(difficulty_score_trace[qi])
                if pre_prefilter_counts is not None:
                    row["candidates_before"] = int(pre_prefilter_counts[qi])
                if rerank_counts is not None:
                    row["rerank_count"] = int(rerank_counts[qi])
                if keep_fractions is not None and self.cfg.pq_prefilter_enabled:
                    row["keep_fraction"] = float(keep_fractions[qi])
                per_query_list.append(row)

        return QueryResult(
            probe_depth=probe_depth,
            recall_at_10=recall,
            avg_computations=float(np.mean(candidate_counts)),
            computation_min=float(np.min(candidate_counts)),
            computation_max=float(np.max(candidate_counts)),
            qps=qps,
            query_mem_delta_mb=max(0.0, float(mem_after) - float(mem_before)),
            timing_breakdown=timing_breakdown,
            candidates_before_prefilter=avg_before_pf,
            exact_rerank_count=avg_rerank,
            avg_keep_fraction=avg_keep_fraction,
            avg_probe_count=avg_probe_count,
            per_query=per_query_list,
            recall_at_1=recalls[1],
            recall_at_100=recalls[100],
            query_cpu_s=float(query_cpu_s),
        )

    def _benchmark_query_mode(
        self,
        *,
        bundle: LearnedDataset,
        state: FitState,
        probe_depth: int,
        batch_size: int,
    ) -> tuple[QueryResult, object]:
        """Measure one explicit serving mode after a full-path warm-up."""

        original_cfg = self.cfg
        try:
            self.cfg = replace(self.cfg, query_batch_size=int(batch_size))
            warmup_queries = min(WARMUP_QUERIES, int(bundle.queries.shape[0]))
            if warmup_queries > 0:
                self.evaluate(
                    bundle,
                    state,
                    probe_depth=int(probe_depth),
                    diagnostic=False,
                    query_limit=warmup_queries,
                    compute_quality=False,
                )
            results: list[QueryResult] = []
            walls: list[float] = []
            cpu_times: list[float] = []
            for _ in range(TIMING_TRIALS):
                result = self.evaluate(
                    bundle,
                    state,
                    probe_depth=int(probe_depth),
                    diagnostic=False,
                    compute_quality=False,
                )
                if result.query_cpu_s is None or float(result.query_cpu_s) < 0.0:
                    raise RuntimeError("query benchmark did not report serving-only process CPU time")
                cpu_times.append(float(result.query_cpu_s))
                if result.qps is None or float(result.qps) <= 0.0:
                    raise RuntimeError("query benchmark produced unavailable throughput")
                walls.append(float(bundle.queries.shape[0]) / float(result.qps))
                results.append(result)
            summary = summarize_timing_trials(
                batch_size=int(batch_size),
                query_count=int(bundle.queries.shape[0]),
                warmup_queries=warmup_queries,
                wall_seconds=walls,
                process_cpu_seconds=cpu_times,
            )
            return results[summary.selected_trial], summary
        finally:
            self.cfg = original_cfg

    def _scoring_work(self, query_result: QueryResult, bundle: LearnedDataset) -> float:
        """Scoring-equivalent work of one evaluated operating point (the scan part of the work metric)."""
        if not self.cfg.pq_enabled:
            return float(query_result.avg_computations)
        prefix_m = (
            int(min(self.cfg.pq_prefilter_subquantizers, self.cfg.pq_m)) if self.cfg.pq_prefilter_enabled else 0
        )
        before = float(
            query_result.candidates_before_prefilter
            if query_result.candidates_before_prefilter is not None
            else query_result.avg_computations
        )
        return distance_scoring_equivalent_work(
            dimension=int(bundle.index_train.shape[1]),
            exact_candidates=float(query_result.exact_rerank_count or 0.0),
            candidates_before_prefix=before,
            candidates_after_prefix=float(query_result.avg_computations),
            pq_m=int(self.cfg.pq_m),
            prefix_m=prefix_m,
        )

    def _total_work(self, query_result: QueryResult, bundle: LearnedDataset) -> TotalWork:
        """scan + routing + tables per query (PLAN section 4); the rule of this method is recorded in the row.

        routing: router MLP = R*(d*h + h*L)/d (R networks: 1 for L-IVF, the repetitions for BLISS); centroid
        routing (``query_routing`` k-means or list centroids) = L; a distance-entropy probe signal on top of
        MLP routing adds the L centroid distances.
        tables (PQ cells): one query table (256) plus 256*M/d per probed list (precomputed list terms).
        """
        cfg = self.cfg
        d = int(bundle.index_train.shape[1])
        lists = int(cfg.index_partitions)
        if cfg.query_routing == "router":
            routing = routing_work_mlp(d, int(cfg.hidden), lists, networks=int(cfg.repetitions))
            rule = f"mlp: R*(d*h+h*L)/d, R={int(cfg.repetitions)}, h={int(cfg.hidden)}, L={lists}"
            if cfg.probing_signal == "geometric":
                routing += routing_work_centroid(lists)
                rule += " + L (distance entropy)"
        else:
            routing, rule = routing_work_centroid(lists), f"centroid: L={lists}"
        if cfg.pq_enabled:
            # the counters come only from a diagnostic evaluation; never fall back to nominal values, except the probe
            # count of fixed probing, which is probe_depth by definition
            fixed_probes = cfg.probing_strategy == "fixed" and cfg.probe_allocation == "formula"
            missing = [
                name
                for name, value in (
                    ("avg_probe_count", query_result.avg_probe_count if not fixed_probes else 0.0),
                    ("exact_rerank_count", query_result.exact_rerank_count),
                    ("candidates_before_prefilter", query_result.candidates_before_prefilter if cfg.pq_prefilter_enabled else 0.0),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"total work needs a diagnostic evaluation; missing counters: {missing}")
            probes = query_result.avg_probe_count if query_result.avg_probe_count is not None else cfg.probe_depth
            tables = table_work_precomputed_residual(d, int(cfg.pq_m), float(probes))
            table_rule = f"precomputed residual PQ: 256 + probes*256*M/d, M={int(cfg.pq_m)}, probes={float(probes):.2f}"
            prefix_m = (
                int(min(cfg.pq_prefilter_subquantizers, cfg.pq_m)) if cfg.pq_prefilter_enabled else 0
            )
            before = float(
                query_result.candidates_before_prefilter
                if query_result.candidates_before_prefilter is not None
                else query_result.avg_computations
            )
            scan_args = dict(
                exact_candidates=float(query_result.exact_rerank_count or 0.0),
                candidates_before_prefix=before,
                candidates_after_prefix=float(query_result.avg_computations),
                pq_m=int(cfg.pq_m),
                prefix_m=prefix_m,
            )
        else:
            tables, table_rule = 0.0, "none (no PQ)"
            scan_args = dict(exact_candidates=float(query_result.avg_computations))
        return total_work_equivalent(
            dimension=d, routing_work=routing, table_work=tables, routing_rule=rule, table_rule=table_rule, **scan_args
        )

    def _validation_row(
        self, bundle_val: LearnedDataset, state: FitState, operating_point_id: str
    ) -> dict[str, object]:
        """Recall and work of one operating point on the validation queries (no timing, no files)."""
        result = self.evaluate(bundle_val, state, probe_depth=int(self.cfg.probe_depth), diagnostic=True)
        return {
            "dataset": self.cfg.dataset,
            "method": self.cfg.method,
            "seed": int(self.cfg.seed),
            "operating_point_id": operating_point_id,
            "split": "val",
            "queries_evaluated": int(bundle_val.queries.shape[0]),
            "recall_at_1": result.recall_at_1,
            "recall_at_10": result.recall_at_10,
            "recall_at_100": result.recall_at_100,
            "avg_computations": result.avg_computations,
            "distance_scoring_equivalent_work": self._scoring_work(result, bundle_val),
            **self._total_work(result, bundle_val).as_row(),
            "candidates_before_prefilter": result.candidates_before_prefilter,
            "exact_rerank_count": result.exact_rerank_count,
            "avg_probe_count": result.avg_probe_count,
        }

    def _competitiveness_row(
        self,
        *,
        bundle: LearnedDataset,
        state: FitState,
        router_checkpoint_dir: Path | None = None,
        operating_point_id: str = "default",
        isolated_mem: dict[str, float] | None = None,
    ) -> dict[str, object]:
        _, batch256_timing = self._benchmark_query_mode(
            bundle=bundle,
            state=state,
            probe_depth=int(self.cfg.probe_depth),
            batch_size=BENCHMARK_BATCH_256,
        )
        _, batch1_timing = self._benchmark_query_mode(
            bundle=bundle,
            state=state,
            probe_depth=int(self.cfg.probe_depth),
            batch_size=BENCHMARK_BATCH_1,
        )
        # Trace construction is deliberately outside the timed serving passes.
        query_result = self.evaluate(bundle, state, probe_depth=int(self.cfg.probe_depth), diagnostic=True)
        manifest = json.loads((state.exp_dir / "index_manifest.json").read_text(encoding="utf-8"))
        requires_vectors = _requires_full_vectors(self.cfg)
        serving_payload = serving_payload_metrics(
            serialized_artifacts_mb=float(manifest["serving_footprint_mb"]),
            external_vector_payload_mb=(
                _base_vector_payload_mb(bundle) if requires_vectors else 0.0
            ),
            canonical_vector_payload_mb=_base_vector_payload_mb(bundle),
            requires_full_vectors=requires_vectors,
        )
        timing_metrics = timing_contract_metrics(batch1=batch1_timing, batch256=batch256_timing)
        prefix_m = (
            int(min(self.cfg.pq_prefilter_subquantizers, self.cfg.pq_m))
            if self.cfg.pq_enabled and self.cfg.pq_prefilter_enabled
            else 0
        )
        work_equiv = self._scoring_work(query_result, bundle)
        query_mem_delta_mb = query_result.query_mem_delta_mb
        query_mem_delta_mode = QUERY_MEM_MODE_IN_PROCESS
        if isolated_mem is not None and "query_mem_delta_mb_isolated" in isolated_mem:
            query_mem_delta_mb = float(isolated_mem["query_mem_delta_mb_isolated"])
            query_mem_delta_mode = QUERY_MEM_MODE_ISOLATED
        row: dict[str, object] = {
            "dataset": self.cfg.dataset,
            "method": self.cfg.method,
            "seed": int(self.cfg.seed),
            "operating_point_id": operating_point_id,
            "probe_depth": int(self.cfg.probe_depth),
            "m_base": int(self.cfg.m_base),
            "m_max": int(self.cfg.m_max),
            "entropy_scale": float(self.cfg.entropy_scale),
            "recall_at_1": query_result.recall_at_1,
            "recall_at_10": query_result.recall_at_10,
            "recall_at_100": query_result.recall_at_100,
            "avg_computations": query_result.avg_computations,
            "computation_min": query_result.computation_min,
            "computation_max": query_result.computation_max,
            "avg_computations_mode": (
                AVG_COMPUTATIONS_MODE_PQ_CASCADE if self.cfg.pq_enabled else AVG_COMPUTATIONS_MODE_ROUTER
            ),
            "avg_candidates": query_result.avg_computations,
            "avg_candidates_mode": (
                AVG_COMPUTATIONS_MODE_PQ_CASCADE if self.cfg.pq_enabled else AVG_COMPUTATIONS_MODE_ROUTER
            ),
            **timing_metrics,
            "qps_batch_1_contract": "router_end_to_end_batch_1",
            "qps_batch_256_contract": "router_end_to_end_batch_256",
            "qps_native_batched": float(batch256_timing.qps_median),
            "qps_native_batched_contract": "router_end_to_end_batch_256",
            "index_overhead_mb": float(manifest["index_overhead_mb"]),
            "index_overhead_mode": INDEX_OVERHEAD_MODE,
            **serving_payload,
            "index_size_mb": float(manifest["index_overhead_mb"]),
            "index_size_mode": INDEX_OVERHEAD_MODE,
            "query_mem_delta_mb": query_mem_delta_mb,
            "query_mem_delta_mode": query_mem_delta_mode,
            "query_mem_measurement_operating_point": "shared_index_factory_query_path",
            **_build_timing_summary(state.exp_dir),
            "pq_m": int(self.cfg.pq_m),
            "pq_bits": int(self.cfg.pq_bits),
            "prefix_m": prefix_m,
            "dimension": int(bundle.index_train.shape[1]),
            "distance_scoring_equivalent_work": work_equiv,
            "distance_scoring_equivalent_mode": "analytical_distance_scoring_equivalent",
            **self._total_work(query_result, bundle).as_row(),
            "pq_prefilter_enabled": bool(self.cfg.pq_prefilter_enabled),
            "pq_prefilter_fused": _fused_prefilter_enabled(self.cfg),
            "pq_prefilter_fused_mode": _fused_prefilter_mode(self.cfg),
            "pq_prefilter_subquantizers": int(self.cfg.pq_prefilter_subquantizers),
            "pq_prefilter_keep_fraction": float(self.cfg.pq_prefilter_keep_fraction),
            "adaptive_keep_enabled": bool(self.cfg.adaptive_keep_enabled),
            "difficulty_keep_enabled": bool(self.cfg.difficulty_keep_enabled),
            "adaptive_keep_min_fraction": float(self.cfg.adaptive_keep_min_fraction),
            "adaptive_keep_max_fraction": float(self.cfg.adaptive_keep_max_fraction),
            "prefix_pq_ambiguity": (
                state.planner_metadata.get("prefix_pq_ambiguity")
                if state.planner_metadata is not None
                else None
            ),
            "avg_prefix_ambiguity": query_result.avg_prefix_ambiguity,
            "pq_subquantizer_reorder": bool(self.cfg.pq_subquantizer_reorder),
            "avg_keep_fraction": query_result.avg_keep_fraction,
            "avg_probe_count": query_result.avg_probe_count,
            "pq_m_strategy": self.cfg.pq_m_strategy,
            "calibrated_entropy_scale": state.calibrated_entropy_scale,
            "effective_entropy_scale": (
                state.calibrated_entropy_scale
                if state.calibrated_entropy_scale is not None
                else float(self.cfg.entropy_scale)
            ),
            "native_backend": _NATIVE_BACKEND,
            "query_batch_size": BENCHMARK_BATCH_256,
            "router_checkpoint_dir": (
                str(Path(router_checkpoint_dir).expanduser().resolve())
                if router_checkpoint_dir is not None
                else None
            ),
            "experiment_dir": str(state.exp_dir),
        }
        canonical_point = operating_point_id in {"default", "balanced", "probe-10", "rank-10", "adapt-5"}
        point_dir = (
            state.exp_dir
            if canonical_point
            else ensure_dir(state.exp_dir / "operating_points" / operating_point_id)
        )
        if query_result.timing_breakdown is not None:
            row.update({f"timing_{key}": value for key, value in query_result.timing_breakdown.items()})
            write_json(
                point_dir / "timing_breakdown.json",
                {
                    "operating_point_id": operating_point_id,
                    "stage_breakdown": query_result.timing_breakdown,
                    "serving_contract": {
                        **timing_metrics,
                        "qps_batch_1_contract": row["qps_batch_1_contract"],
                        "qps_batch_256_contract": row["qps_batch_256_contract"],
                        "qps_native_batched_contract": row["qps_native_batched_contract"],
                    },
                },
            )
        candidate_budget = {
            "avg_computations": query_result.avg_computations,
            "computation_min": query_result.computation_min,
            "computation_max": query_result.computation_max,
            "candidates_before_prefilter": query_result.candidates_before_prefilter,
            "candidates_after_prefilter": query_result.avg_computations,
            "exact_rerank_count": query_result.exact_rerank_count,
            "pq_m": int(self.cfg.pq_m),
            "pq_bits": int(self.cfg.pq_bits),
            "prefix_m": prefix_m,
            "dimension": int(bundle.index_train.shape[1]),
            "distance_scoring_equivalent_work": work_equiv,
            "pq_prefilter_enabled": bool(self.cfg.pq_prefilter_enabled),
            "pq_prefilter_fused": _fused_prefilter_enabled(self.cfg),
            "pq_prefilter_fused_mode": _fused_prefilter_mode(self.cfg),
            "pq_prefilter_subquantizers": int(self.cfg.pq_prefilter_subquantizers),
            "pq_prefilter_keep_fraction": float(self.cfg.pq_prefilter_keep_fraction),
            "adaptive_keep_enabled": bool(self.cfg.adaptive_keep_enabled),
            "difficulty_keep_enabled": bool(self.cfg.difficulty_keep_enabled),
            "adaptive_keep_min_fraction": float(self.cfg.adaptive_keep_min_fraction),
            "adaptive_keep_max_fraction": float(self.cfg.adaptive_keep_max_fraction),
            "prefix_pq_ambiguity": (
                state.planner_metadata.get("prefix_pq_ambiguity")
                if state.planner_metadata is not None
                else None
            ),
            "avg_prefix_ambiguity": query_result.avg_prefix_ambiguity,
            "pq_subquantizer_reorder": bool(self.cfg.pq_subquantizer_reorder),
            "avg_keep_fraction": query_result.avg_keep_fraction,
            "avg_probe_count": query_result.avg_probe_count,
            "pq_m_strategy": self.cfg.pq_m_strategy,
            "operating_point_id": operating_point_id,
        }
        write_json(point_dir / "candidate_budget_breakdown.json", candidate_budget)
        row.update(
            {
                "candidates_before_prefilter": query_result.candidates_before_prefilter,
                "exact_rerank_count": query_result.exact_rerank_count,
                "avg_keep_fraction": query_result.avg_keep_fraction,
                "avg_probe_count": query_result.avg_probe_count,
            }
        )
        if query_result.per_query is not None:
            recalls_10 = [p.get("recall_at_10", p.get("recall")) for p in query_result.per_query]
            if all(v is not None for v in recalls_10):
                write_per_query_recall(state.exp_dir, operating_point_id, [float(v) for v in recalls_10])
            per_query_rows = [
                {"query_id": idx, **per_query}
                for idx, per_query in enumerate(query_result.per_query)
            ]
            write_csv(point_dir / "per_query_debug.csv", per_query_rows)
        if isolated_mem is not None:
            row.update(isolated_mem)
        print_table(
            f"{self.cfg.method} | competitiveness",
            ["metric", "value"],
            [
                ["Recall@10", f"{query_result.recall_at_10:.4f}"],
                ["Avg computations", f"{query_result.avg_computations:.1f}"],
                ["QPS (batch 256 median)", f"{float(timing_metrics['qps_batch_256']):.1f}"],
                ["Index overhead (MB)", f"{float(manifest['index_overhead_mb']):.3f}"],
                ["Serving payload (MB)", f"{float(serving_payload['total_serving_payload_mb']):.3f}"],
                ["Native backend", _NATIVE_BACKEND],
                [
                    "Before prefilter",
                    (
                        f"{query_result.candidates_before_prefilter:.1f}"
                        if query_result.candidates_before_prefilter is not None
                        else "n/a"
                    ),
                ],
                [
                    "Rerank count",
                    f"{query_result.exact_rerank_count:.1f}" if query_result.exact_rerank_count is not None else "n/a",
                ],
            ],
        )
        return row

    def _load_and_fit_competitiveness(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        force_prepare: bool,
        router_checkpoint_dir: Path | None,
    ) -> tuple[LearnedDataset, FitState, dict[str, float] | None]:
        bundle = load_learned_dataset(
            self.cfg.dataset,
            data_root,
            max_samples=self.cfg.prepare_max_samples,
            k=self.cfg.prepare_k,
            seed=self.cfg.seed,
            force_prepare=force_prepare,
            label_source=self.cfg.label_source,
        )
        state = self.fit(
            bundle,
            exp_dir,
            data_root=data_root,
            **({"router_checkpoint_dir": router_checkpoint_dir} if router_checkpoint_dir is not None else {}),
        )
        isolated_mem = _isolated_query_memory(
            exp_dir=state.exp_dir,
            dataset=self.cfg.dataset,
            data_root=data_root,
            probe_depth=int(self.cfg.probe_depth),
        )
        return bundle, state, isolated_mem

    def run_competitiveness(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> dict[str, object]:
        bundle, state, isolated_mem = self._load_and_fit_competitiveness(
            data_root=data_root,
            exp_dir=exp_dir,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )
        row = self._competitiveness_row(
            bundle=bundle,
            state=state,
            router_checkpoint_dir=router_checkpoint_dir,
            operating_point_id=("balanced" if self.cfg.method.startswith("LIVF+PQ-") else "default"),
            isolated_mem=isolated_mem,
        )
        write_json(state.exp_dir / "competitiveness_summary.json", row)
        return row

    def run_competitiveness_sweep(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        operating_points: list[dict[str, object]],
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> list[dict[str, object]]:
        """Serve multiple query policies on one immutable trained index."""

        if not operating_points:
            raise ValueError("operating_points must not be empty")
        bundle, state, isolated_mem = self._load_and_fit_competitiveness(
            data_root=data_root,
            exp_dir=exp_dir,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )
        original_cfg = self.cfg
        rows: list[dict[str, object]] = []
        val_rows: list[dict[str, object]] = []
        bundle_val = _validation_bundle(bundle, data_root)
        allowed = {"probe_depth", "m_base", "m_max", "entropy_scale"}
        try:
            for point in operating_points:
                point_id = str(point["operating_point_id"])
                overrides = {key: point[key] for key in allowed if key in point}
                unknown = set(point) - allowed - {"operating_point_id"}
                if unknown:
                    raise ValueError(f"Unsupported query-only overrides for {point_id}: {sorted(unknown)}")
                self.cfg = replace(original_cfg, **overrides)
                rows.append(
                    self._competitiveness_row(
                        bundle=bundle,
                        state=state,
                        router_checkpoint_dir=router_checkpoint_dir,
                        operating_point_id=point_id,
                        isolated_mem=isolated_mem,
                    )
                )
                val_rows.append(self._validation_row(bundle_val, state, point_id))
        finally:
            self.cfg = original_cfg
        write_json(state.exp_dir / VALIDATION_RESULTS_FILE, val_rows)
        write_json(
            state.exp_dir / "serving_operating_points.json",
            {"operating_points": operating_points, "shared_built_index": True},
        )
        write_json(state.exp_dir / "competitiveness_summary.json", rows)
        return rows

    def run_initialization_sweep(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        probes: list[int],
        force_prepare: bool = False,
    ) -> list[dict[str, object]]:
        bundle = load_learned_dataset(
            self.cfg.dataset,
            data_root,
            max_samples=self.cfg.prepare_max_samples,
            k=self.cfg.prepare_k,
            seed=self.cfg.seed,
            force_prepare=force_prepare,
            label_source=self.cfg.label_source,
        )
        state = self.fit(bundle, exp_dir, data_root=data_root)
        rows: list[dict[str, object]] = []
        sweep_payload: list[dict[str, object]] = []
        for probe_depth in probes:
            query_result = self.evaluate(bundle, state, probe_depth=probe_depth)
            manifest = json.loads((state.exp_dir / "index_manifest.json").read_text(encoding="utf-8"))
            requires_vectors = _requires_full_vectors(self.cfg)
            serving_payload = serving_payload_metrics(
                serialized_artifacts_mb=float(manifest["serving_footprint_mb"]),
                external_vector_payload_mb=(
                    _base_vector_payload_mb(bundle) if requires_vectors else 0.0
                ),
                canonical_vector_payload_mb=_base_vector_payload_mb(bundle),
                requires_full_vectors=requires_vectors,
            )
            isolated_mem = _isolated_query_memory(
                exp_dir=state.exp_dir,
                dataset=self.cfg.dataset,
                data_root=data_root,
                probe_depth=int(probe_depth),
            )
            query_mem_delta_mb = query_result.query_mem_delta_mb
            query_mem_delta_mode = QUERY_MEM_MODE_IN_PROCESS
            if isolated_mem is not None and "query_mem_delta_mb_isolated" in isolated_mem:
                query_mem_delta_mb = float(isolated_mem["query_mem_delta_mb_isolated"])
                query_mem_delta_mode = QUERY_MEM_MODE_ISOLATED
            row = {
                "dataset": self.cfg.dataset,
                "method": self.cfg.method,
                "seed": int(self.cfg.seed),
                "probe_depth": int(probe_depth),
                "recall_at_1": query_result.recall_at_1,
                "recall_at_10": query_result.recall_at_10,
                "recall_at_100": query_result.recall_at_100,
                "avg_computations": query_result.avg_computations,
                "avg_computations_mode": AVG_COMPUTATIONS_MODE_ROUTER,
                "avg_candidates": query_result.avg_computations,
                "avg_candidates_mode": AVG_COMPUTATIONS_MODE_ROUTER,
                "qps": query_result.qps,
                "index_overhead_mb": float(manifest["index_overhead_mb"]),
                "index_overhead_mode": INDEX_OVERHEAD_MODE,
                **serving_payload,
                "index_size_mb": float(manifest["index_overhead_mb"]),
                "index_size_mode": INDEX_OVERHEAD_MODE,
                "query_mem_delta_mb": query_mem_delta_mb,
                "query_mem_delta_mode": query_mem_delta_mode,
                **_build_timing_summary(state.exp_dir),
                "experiment_dir": str(state.exp_dir),
            }
            if isolated_mem is not None:
                row.update(isolated_mem)
            rows.append(row)
            sweep_payload.append(row)
            print_table(
                f"{self.cfg.method} @ m={probe_depth}",
                ["metric", "value"],
                [
                    ["Recall@10", f"{query_result.recall_at_10:.4f}"],
                    ["Avg computations", f"{query_result.avg_computations:.1f}"],
                    ["QPS", f"{query_result.qps:.1f}" if query_result.qps is not None else "nan"],
                    ["Index overhead (MB)", f"{float(manifest['index_overhead_mb']):.3f}"],
                    ["Serving payload (MB)", f"{float(serving_payload['total_serving_payload_mb']):.3f}"],
                ],
            )
        write_json(state.exp_dir / "query_sweep.json", {"rows": sweep_payload})
        return rows


VALIDATION_RESULTS_FILE = "val_results.json"


def _validation_bundle(bundle: LearnedDataset, data_root: Path) -> LearnedDataset:
    """The same bundle with the validation queries; only report/coverage.py reads what this produces."""
    from datasets import load_validation_queries

    queries, neighbors = load_validation_queries(bundle.dataset, data_root)
    return replace(bundle, queries=queries, eval_neighbors=neighbors)


def _make_livfpq_pq_config(
    *,
    dataset: str,
    method: str,
    seed: int,
    prefilter: bool,
    multi_assignment: bool = True,
    replication_control: str | None = None,
    probing_signal: str = "router",
    router_loss: str = "bce",
    fixed_probe: int | None = None,
    standard_codes: bool = False,
    exact_rerank: bool = True,
    epochs: int = 20,
    hidden: int = 512,
    overrides: dict[str, object] | None = None,
) -> RouterConfig:
    """Create the final LIVF+PQ configuration or one causal ablation.

    2026-07-08 consolidation, driven by the three-seed all-dataset campaign:

    * The former NoPlanner / NoDifficultyKeep variants sat within seed noise of
      the full method on every dataset, so the planner and the difficulty-aware
      keep stay on as defaults and are no longer separate run-surface variants.
      The ablation axis that carries signal is the serving cascade itself
      (``prefilter``): planner-chosen codes with vs. without prefix filtering.
    * The former low-base calibrated schedule (m_base=2, target ~4 probes) was
      the recall bottleneck (-5 to -10pp vs the exact-scoring LIVF control
      on three datasets while probing ~3 lists vs ~7). LIVF+PQ now probes on
      the same schedule as the baseline (m_base=5, lambda=10) with the cap
      raised to 20 -- inside the reachable ceiling m_base + 1.718*lambda ~= 22
      (see _selector_probe_counts) -- so difficult tail queries may expand
      where the baseline saturates, and the cascade absorbs the extra
      candidates cheaply.
    """
    if standard_codes:
        pq_bits = 8
        pq_m = 16
        planner_enabled = False
        pq_m_strategy = "fixed"
    else:
        pq_bits = 6
        pq_m, _ = _memory_aware_pq_m(
            dataset=dataset,
            pq_bits=pq_bits,
            target_dsub=4,
            max_pq_m=None,
            memory_budget_mb=None,
            candidates=(16, 24, 25, 32, 48, 64, 96, 128),
        )
        planner_enabled = True
        pq_m_strategy = "diagnostic"
    fixed_probe_value = int(fixed_probe) if fixed_probe is not None else None
    cfg = RouterConfig(
        dataset=dataset,
        method=method,
        epochs=epochs,
        hidden=hidden,
        label_source="full",
        init_mode="ivf",
        repetitions=1,
        min_reps=1,
        probe_depth=(fixed_probe_value if fixed_probe_value is not None else 10),
        query_batch_size=256,
        ivf_permute_reps=False,
        exact_rerank_enabled=exact_rerank,
        pq_enabled=True,
        pq_m=pq_m,
        pq_bits=pq_bits,
        pq_prefilter_enabled=prefilter,
        pq_prefilter_subquantizers=_prefilter_subquantizers_for(pq_m),
        pq_prefilter_keep_fraction=0.5,
        # Variance-ordered subquantizers measured noise-neutral on glove10k
        # and GIST (2026-07-05 A/B); keep the capability but off by default.
        pq_subquantizer_reorder=False,
        pq_m_strategy=pq_m_strategy,
        # Cap on the planner's subquantizer count. The default binds only on
        # 960-dimensional data, where the planner requests 240, so any result on
        # such a corpus is produced at a code plan the planner did not select.
        # Overridable so that confound can be probed without editing source; the
        # value reaches the run request through the config, so cells built at
        # different caps carry different request hashes.
        pq_m_max=int(os.environ["LIVF_PQ_M_MAX"]) if os.environ.get("LIVF_PQ_M_MAX") else None,
        planner_target_dsub=4,
        diagnostic_planner_enabled=planner_enabled,
        adaptive_keep_enabled=prefilter,
        difficulty_keep_enabled=prefilter,
        adaptive_keep_min_fraction=0.30,
        adaptive_keep_max_fraction=0.88,
        assignment_strategy=(
            replication_control
            if replication_control is not None
            else "confidence_threshold" if multi_assignment else "single"
        ),
        assignment_threshold=0.75,
        max_assignments=3 if multi_assignment else 1,
        probing_strategy="fixed" if fixed_probe_value is not None else "entropy_adaptive",
        m_base=fixed_probe_value if fixed_probe_value is not None else 5,
        m_max=fixed_probe_value if fixed_probe_value is not None else 20,
        entropy_scale=10.0,
        entropy_scale_auto=False,
        entropy_scale_auto_serving=True,
        router_loss=router_loss,
        probing_signal=probing_signal,
        return_candidates_k=256,
        seed=seed,
    )
    return replace(cfg, **overrides) if overrides else cfg


_RECIPE = {
    "primary_assignment": "kmeans",
    "assignment_strategy": "geometric_spill_budget_matched",
    "query_routing": "kmeans_centroids",
}


# ---------------------------------------------------------------------------------------------------------
# Final run: the 24-cell grid (partition x copies x routing x probe count) and the single changes.
# Grid-<P>-<C>-<R>-<N>: P in {K (k-means lists), L (L-IVF's served lists)}, C in {none, near, conf},
# R in {cent, mlp}, N in {fix, adapt}. Grid-L-conf-mlp-adapt is L-IVF itself (LIVF+PQ) and is not a grid id.
# ---------------------------------------------------------------------------------------------------------
GRID_PARTITIONS = ("K", "L")
GRID_COPIES = ("none", "near", "conf")
GRID_ROUTINGS = ("cent", "mlp")
GRID_PROBES = ("fix", "adapt")
GRID_TRAINING_CELL = "Grid-K-conf-mlp-adapt"  # trains the frozen-lists router (k-means lists never move)
GRID_L_IVF = ("L", "conf", "mlp", "adapt")


def grid_cell_ids() -> tuple[str, ...]:
    out = []
    for p in GRID_PARTITIONS:
        for c in GRID_COPIES:
            for r in GRID_ROUTINGS:
                for n in GRID_PROBES:
                    if (p, c, r, n) != GRID_L_IVF:
                        out.append(f"Grid-{p}-{c}-{r}-{n}")
    return tuple(out)


def parse_grid_id(cell: str) -> tuple[str, str, str, str]:
    parts = cell.split("-")
    if len(parts) != 5 or parts[0] != "Grid" or parts[1] not in GRID_PARTITIONS or parts[2] not in GRID_COPIES \
            or parts[3] not in GRID_ROUTINGS or parts[4] not in GRID_PROBES:
        raise ValueError(f"not a grid cell id: {cell!r}")
    return parts[1], parts[2], parts[3], parts[4]


def grid_router_free(cell: str) -> bool:
    """K cells with centroid routing and no low-confidence copies never evaluate a router."""
    p, c, r, _ = parse_grid_id(cell)
    return p == "K" and r == "cent" and c != "conf"


def grid_uses_frozen_router(cell: str) -> bool:
    """K cells that use a router (MLP routing or low-confidence copies) run on the frozen-lists router."""
    p, _, _, _ = parse_grid_id(cell)
    return p == "K" and not grid_router_free(cell)


def grid_overrides(cell: str) -> tuple[dict[str, object], bool]:
    """RouterConfig overrides of one grid cell and whether its probe count is fixed."""
    p, c, r, n = parse_grid_id(cell)
    ov: dict[str, object] = {}
    if p == "K":
        ov["primary_assignment"] = "kmeans"
    else:
        ov["argmax_primaries"] = True
    if c == "none":
        ov["copies_enabled"] = False
    elif c == "near":
        ov["assignment_strategy"] = "geometric_spill_budget_matched"
    else:  # conf: L-IVF's own rule on learned lists; the same budget B on the frozen router for k-means lists
        ov["assignment_strategy"] = "confidence_budget_matched" if p == "K" else "confidence_threshold"
    if r == "cent":
        ov["query_routing"] = "kmeans_centroids" if p == "K" else "list_centroids"
    if n == "adapt":
        ov["entropy_scale_auto_serving"] = True
        if r == "cent":
            ov["probing_signal"] = "centroid"
    if cell == GRID_TRAINING_CELL:
        ov.update(reassign_interval=0, train_from_shared_init=True)
    return ov, n == "fix"


def grid_variants() -> dict[str, tuple[str, dict[str, object], bool]]:
    out = {}
    for cell in grid_cell_ids():
        ov, fixed = grid_overrides(cell)
        out[cell.upper()] = (cell, ov, fixed)
    return out


# Single changes at the L-IVF corner and the recipe corner (final ids; old add-on ids reused unchanged where one exists).
FINAL_SINGLE_CHANGE_FROM_ADDON = {
    "LIVF+PQ-Capped": "LIVF+PQ-CappedLists",
    "LIVF+PQ-RandomCopies": "LIVF+PQ-RandomReplicate",
    "LIVF+PQ-DistEntropy": "LIVF+PQ-GeoEntropyProbe",
    "LIVF+PQ-RankAlloc050": "LIVF+PQ-RankProbe",
    "Recipe-NoCascade": "GeoRecipe+PQ-NoCascade",
    "Recipe-C10": "GeoRecipe+PQ-C10",
    "Recipe-C25": "GeoRecipe+PQ-C25",
    "Recipe-C50": "GeoRecipe+PQ-C50",
}
INDEX_SIZES = (512, 2048)  # index-size replication: list counts besides the corpus default
_SMOKE_INDEX_SIZES = {512: 32, 2048: 128}  # the 10k smoke corpora use these instead
_SMOKE_CORPORA = {"glove10k", "sift10k"}


def index_size_lists(dataset: str, nominal: int) -> int:
    return _SMOKE_INDEX_SIZES[nominal] if dataset in _SMOKE_CORPORA else int(nominal)


_RECIPE_RANDOM_COPIES = {"primary_assignment": "kmeans", "assignment_strategy": "random_geometric_budget_matched",
                         "query_routing": "kmeans_centroids"}


def make_router_method(method: str, dataset: str, *, seed: int = 0) -> RouterFamily:
    """Build a router from a named, decision-complete method variant.

    Experiment runners should select behavior through explicit method names
    rather than generic runtime overrides. This keeps comparisons auditable and
    makes obsolete variants removable from one factory surface.
    """
    key = method.strip().upper()
    if key == "BLISS":
        cfg = RouterConfig(dataset=dataset, method="BLISS", init_mode="hash", seed=seed)
        return RouterFamily(cfg)
    if key in {"NEURALLSH", "NEURAL-LSH", "NEURAL_LSH"}:
        # Neural LSH: one KaHIP partition, an MLP that predicts it, lists that never move, fixed probes.
        cfg = RouterConfig(dataset=dataset, method="NeuralLSH", init_mode="kahip", seed=seed,
                           repetitions=1, min_reps=1, reassign_interval=0)
        return RouterFamily(cfg)
    if key in {"BLISS-KMEANS", "BLISS_KMEANS"}:
        cfg = RouterConfig(dataset=dataset, method="BLISS-KMeans", init_mode="kmeans", seed=seed)
        return RouterFamily(cfg)
    _m_max = 20
    if key == "LIVF":
        cfg = RouterConfig(
            dataset=dataset,
            method="LIVF",
            label_source="full",
            init_mode="ivf",
            repetitions=1,
            min_reps=1,
            ivf_permute_reps=False,
            pq_enabled=False,
            assignment_strategy="confidence_threshold",
            assignment_threshold=0.75,
            max_assignments=3,
            probing_strategy="entropy_adaptive",
            m_base=5,
            m_max=_m_max,
            entropy_scale=10.0,
            seed=seed,
        )
        return RouterFamily(cfg)
    if key in {"LIVF+PQ", "LIVFPQ"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ",
                seed=seed,
                prefilter=True,
            )
        )
    if key in {"LIVF+PQ-CODESONLY", "LIVFPQ-CODESONLY", "LIVFPQ_CODESONLY", "LIVFPQ-CODES-ONLY"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-CodesOnly",
                seed=seed,
                prefilter=True,
                exact_rerank=False,
            )
        )
    if key in {
        "LIVF+PQ-NOMULTIASSIGN",
        "LIVFPQ-NOMULTIASSIGN",
        "LIVFPQ_NO_MULTI_ASSIGN",
        "LIVFPQ-NO-MULTI-ASSIGN",
    }:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-NoMultiAssign",
                seed=seed,
                prefilter=True,
                multi_assignment=False,
            )
        )
    if key in {"LIVF+PQ-RANDOMREPLICATE", "LIVFPQ-RANDOMREPLICATE", "LIVFPQ_RANDOM_REPLICATE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-RandomReplicate",
                seed=seed,
                prefilter=True,
                replication_control="random_budget_matched",
            )
        )
    if key in {"LIVF+PQ-LOADAWAREREPLICATE", "LIVFPQ-LOADAWAREREPLICATE", "LIVFPQ_LOAD_AWARE_REPLICATE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-LoadAwareReplicate",
                seed=seed,
                prefilter=True,
                replication_control="load_aware_budget_matched",
            )
        )
    if key in {"LIVF+PQ-GEOSPILLREPLICATE", "LIVFPQ-GEOSPILLREPLICATE", "LIVFPQ_GEO_SPILL_REPLICATE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-GeoSpillReplicate",
                seed=seed,
                prefilter=True,
                replication_control="geometric_spill_budget_matched",
            )
        )
    for _size in INDEX_SIZES:
        if key == f"LIVF+PQ-L{_size}":  # own training at another list count
            return RouterFamily(_make_livfpq_pq_config(
                dataset=dataset, method=f"LIVF+PQ-L{_size}", seed=seed, prefilter=True,
                overrides={"partitions": index_size_lists(dataset, _size)}))
    if key == "LIVF+PQ-RANDOMCOPIES":  # = LIVF+PQ-RandomReplicate (add-on), final name
        return RouterFamily(_make_livfpq_pq_config(
            dataset=dataset, method="LIVF+PQ-RandomCopies", seed=seed, prefilter=True,
            replication_control="random_budget_matched"))
    if key == "LIVF+PQ-DISTENTROPY":  # = LIVF+PQ-GeoEntropyProbe (add-on), final name
        return RouterFamily(_make_livfpq_pq_config(
            dataset=dataset, method="LIVF+PQ-DistEntropy", seed=seed, prefilter=True, probing_signal="geometric"))
    fixed_by_dataset = BALANCED_FIXED_PROBE_BY_DATASET.get(dataset)
    addon_variants: dict[str, tuple[str, dict[str, object], bool]] = {
        "LIVF+PQ-CAPPEDLISTS": ("LIVF+PQ-CappedLists", {"primary_assignment": "capacity_capped"}, False),
        "LIVF+PQ-RANKPROBE": ("LIVF+PQ-RankProbe", {"probe_allocation": "entropy_rank", "rank_alpha": 0.5}, True),
        "LIVF+PQ-RANKPROBEA1": ("LIVF+PQ-RankProbeA1", {"probe_allocation": "entropy_rank", "rank_alpha": 1.0}, True),
        "LIVF+PQ-NOCOPIESSAMELISTS": ("LIVF+PQ-NoCopiesSameLists", {"copies_enabled": False}, False),
        "LIVF+PQ-REPAIRED": (
            "LIVF+PQ-Repaired",
            {
                "primary_assignment": "capacity_capped",
                "assignment_strategy": "geometric_spill_budget_matched",
                "probe_allocation": "entropy_rank",
                "rank_alpha": 0.5,
            },
            True,
        ),
        "GEORECIPE+PQ": ("GeoRecipe+PQ", dict(_RECIPE), True),
        "GEORECIPE+PQ-C0": ("GeoRecipe+PQ-C0", {**_RECIPE, "copy_fraction": 0.0}, True),
        "GEORECIPE+PQ-C10": ("GeoRecipe+PQ-C10", {**_RECIPE, "copy_fraction": 0.10}, True),
        "GEORECIPE+PQ-C25": ("GeoRecipe+PQ-C25", {**_RECIPE, "copy_fraction": 0.25}, True),
        "GEORECIPE+PQ-C50": ("GeoRecipe+PQ-C50", {**_RECIPE, "copy_fraction": 0.50}, True),
        "GEORECIPE+PQ-NOCASCADE": ("GeoRecipe+PQ-NoCascade", dict(_RECIPE), True, False),
        "FACTORIAL-KMEANSLISTS-MLP": (
            "Factorial-KMeansLists-MLP",
            {"primary_assignment": "kmeans", "assignment_strategy": "geometric_spill_budget_matched",
             "reassign_interval": 0, "train_from_shared_init": True},
            True,
        ),
        "FACTORIAL-LEARNEDLISTS-CENTROID": (
            "Factorial-LearnedLists-Centroid",
            {"argmax_primaries": True, "assignment_strategy": "geometric_spill_budget_matched",
             "query_routing": "list_centroids"},
            True,
        ),
        "FACTORIAL-LEARNEDLISTS-MLP": (
            "Factorial-LearnedLists-MLP",
            {"argmax_primaries": True, "assignment_strategy": "geometric_spill_budget_matched"},
            True,
        ),
        "LIVF+PQ-TAU050": ("LIVF+PQ-Tau050", {"assignment_threshold": 0.5}, False),
        "LIVF+PQ-TAU090": ("LIVF+PQ-Tau090", {"assignment_threshold": 0.9}, False),
        "LIVF+PQ-R2": ("LIVF+PQ-R2", {"max_assignments": 2}, False),
        "LIVF+PQ-R4": ("LIVF+PQ-R4", {"max_assignments": 4}, False),
    }
    addon_variants.update(grid_variants())
    addon_variants["LIVF+PQ-ASTRAINED"] = ("LIVF+PQ-AsTrained", {"primary_assignment": "as_trained"}, False)
    for _size in INDEX_SIZES:  # the recipe at another list count: its k-means is the same-size L-IVF cell's
        addon_variants[f"RECIPE-L{_size}".upper()] = (
            f"Recipe-L{_size}", {**_RECIPE, "partitions": index_size_lists(dataset, _size)}, True)
    addon_variants["RECIPE-RANDOMCOPIES"] = ("Recipe-RandomCopies", dict(_RECIPE_RANDOM_COPIES), True)
    for new_id, old_id in FINAL_SINGLE_CHANGE_FROM_ADDON.items():
        if old_id.upper() in addon_variants:
            _old_name, _ov, *_rest = addon_variants[old_id.upper()]
            addon_variants[new_id.upper()] = (new_id, _ov, *_rest)
    if key in addon_variants:
        method_name, overrides, fixed, *rest = addon_variants[key]
        prefilter = rest[0] if rest else True
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method=method_name,
                seed=seed,
                prefilter=prefilter,
                fixed_probe=fixed_by_dataset if fixed else None,
                overrides=overrides,
            )
        )
    if key in {"LIVF+PQ-GEOENTROPYPROBE", "LIVFPQ-GEOENTROPYPROBE", "LIVFPQ_GEO_ENTROPY_PROBE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-GeoEntropyProbe",
                seed=seed,
                prefilter=True,
                probing_signal="geometric",
            )
        )
    if key in {"LIVF+PQ-SOFTMAXCE", "LIVFPQ-SOFTMAXCE", "LIVFPQ_SOFTMAX_CE"}:
        # Trained from scratch (the loss changes the router), so not a checkpoint ablation.
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-SoftmaxCE",
                seed=seed,
                prefilter=True,
                router_loss="softmax_ce",
            )
        )
    if key in {"LIVF+PQ-EPOCHS60", "LIVFPQ-EPOCHS60"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-Epochs60",
                seed=seed,
                prefilter=True,
                epochs=60,
            )
        )
    if key in {"LIVF+PQ-HIDDEN1024", "LIVFPQ-HIDDEN1024"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-Hidden1024",
                seed=seed,
                prefilter=True,
                hidden=1024,
            )
        )
    if key in {"LIVF+PQ-FIXEDPROBE", "LIVFPQ-FIXEDPROBE", "LIVFPQ_FIXED_PROBE", "LIVFPQ-FIXED-PROBE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-FixedProbe",
                seed=seed,
                prefilter=True,
                fixed_probe=BALANCED_FIXED_PROBE_BY_DATASET[dataset],
            )
        )
    if key in {"LIVF+PQ-NOCASCADE", "LIVFPQ-NOCASCADE", "LIVFPQ_NO_CASCADE", "LIVFPQ-NO-CASCADE"}:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-NoCascade",
                seed=seed,
                prefilter=False,
            )
        )
    if key in {
        "LIVF+PQ-STANDARDCODES",
        "LIVFPQ-STANDARDCODES",
        "LIVFPQ_STANDARD_CODES",
        "LIVFPQ-STANDARD-CODES",
    }:
        return RouterFamily(
            _make_livfpq_pq_config(
                dataset=dataset,
                method="LIVF+PQ-StandardCodes",
                seed=seed,
                prefilter=True,
                standard_codes=True,
            )
        )
    # The historical "m80" variants (m_max=80) were removed on 2026-07-08.
    # They were inert: with the probe schedule of _selector_probe_counts the
    # cap can never bind (see the ceiling note on that function), so the m80
    # runs probed identically to m_max=10 and their published gains came from
    # the since-fixed candidate-buffer truncation, not from probing.
    raise ValueError(f"Unsupported router method: {method}")


_PROVENANCE_FIELDS = {"method", "diagnostic_planner_enabled", "pq_m_strategy"}


def _config_diff(cfg: RouterConfig, source: RouterConfig) -> frozenset[str]:
    a = json.loads(json.dumps(asdict(cfg), sort_keys=True, default=str))
    b = json.loads(json.dumps(asdict(source), sort_keys=True, default=str))
    return frozenset(k for k in a if a[k] != b.get(k)) - _PROVENANCE_FIELDS


def _register_grid_behavior_fields() -> None:
    """Declared causal change of every grid cell = its config difference from the cell whose checkpoint it runs on
    (the main L-IVF cell, or the frozen-lists cell for the k-means cells that use a router)."""
    main = make_router_method("LIVF+PQ", "glove10k").cfg
    frozen = make_router_method(GRID_TRAINING_CELL, "glove10k").cfg
    for _size in INDEX_SIZES:
        _size_main = make_router_method(f"LIVF+PQ-L{_size}", "glove10k").cfg
        _ABLATION_BEHAVIOR_FIELDS[f"Recipe-L{_size}"] = _config_diff(
            make_router_method(f"Recipe-L{_size}", "glove10k").cfg, _size_main)
    for cell in grid_cell_ids():
        source = frozen if (grid_uses_frozen_router(cell) and cell != GRID_TRAINING_CELL) else main
        _ABLATION_BEHAVIOR_FIELDS[cell] = _config_diff(make_router_method(cell, "glove10k").cfg, source)


_register_grid_behavior_fields()
