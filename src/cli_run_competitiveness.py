from __future__ import annotations

import argparse
import json
from pathlib import Path

from artifacts import ensure_dir, write_csv, write_json
from console import banner, info
from datasets import parse_datasets
from method_registry import (
    COMPETITIVENESS_METHODS,
    METHODS,
    canonical_method_id,
    decorate_method_row,
    method_sort_key,
)
from methods.livf import LIVF, LIVFPQ, LIVFPQCodesOnly, make_livf_ablation
from methods.bliss import Bliss
from methods.faiss_baselines import FaissConfig, Hnsw, Ivf, IvfPQ, make_method as make_faiss_method
from methods.lira import Lira
from measurement_contract import (
    FINAL_ADAPTIVE_M_BASE,
    FINAL_FIXED_PROBES,
    FIXED_PROBE_SWEEP,
    PROPOSED_QUERY_SCHEDULES,
    WIDE_QUERY_SCHEDULES,
)
from run_contract import (
    build_run_request,
    config_payload,
    experiment_cell_dir,
    mark_completed_cell,
    validate_completed_cell,
    write_run_request,
)


def _final_grid_ids() -> tuple[str, ...]:
    from method_registry import grid_cell_ids

    return grid_cell_ids()


_FINAL_ABLATION_IDS = (
    *_final_grid_ids(),
    "LIVF+PQ-Capped", "LIVF+PQ-AsTrained", "LIVF+PQ-RandomCopies", "LIVF+PQ-DistEntropy", "LIVF+PQ-RankAlloc050",
    "Recipe-NoCascade", "Recipe-RandomCopies", "Recipe-C10", "Recipe-C25", "Recipe-C50",
    "Recipe-L512", "Recipe-L2048",
)


def checkpoint_source(method_id: str) -> str:
    """The cell whose router checkpoint a checkpoint ablation runs on: the frozen-lists cell for the k-means grid
    cells that use a router, otherwise the main L-IVF cell."""
    from method_registry import GRID_TRAINING_CELL, grid_uses_frozen_router

    if method_id.startswith("Recipe-L"):  # the recipe at another list count runs on the same-size L-IVF cell
        return f"LIVF+PQ-L{method_id[len('Recipe-L'):]}"
    if method_id.startswith("Grid-K-") and method_id != GRID_TRAINING_CELL and grid_uses_frozen_router(method_id):
        return GRID_TRAINING_CELL
    return "LIVF+PQ"


_CHECKPOINT_ABLATIONS = {
    *_FINAL_ABLATION_IDS,
    "LIVF+PQ-NoMultiAssign",
    "LIVF+PQ-FixedProbe",
    "LIVF+PQ-NoCascade",
    "LIVF+PQ-StandardCodes",
    "LIVF+PQ-RandomReplicate",
    "LIVF+PQ-LoadAwareReplicate",
    "LIVF+PQ-GeoSpillReplicate",
    "LIVF+PQ-GeoEntropyProbe",
    "LIVF+PQ-CappedLists",
    "LIVF+PQ-RankProbe",
    "LIVF+PQ-RankProbeA1",
    "LIVF+PQ-NoCopiesSameLists",
    "LIVF+PQ-Repaired",
    "GeoRecipe+PQ",
    "GeoRecipe+PQ-C0",
    "GeoRecipe+PQ-C10",
    "GeoRecipe+PQ-C25",
    "GeoRecipe+PQ-C50",
    "GeoRecipe+PQ-NoCascade",
    "Factorial-KMeansLists-MLP",
    "Factorial-LearnedLists-Centroid",
    "Factorial-LearnedLists-MLP",
    "LIVF+PQ-Tau050",
    "LIVF+PQ-Tau090",
    "LIVF+PQ-R2",
    "LIVF+PQ-R4",
}
_SHARED_MADAPT_INDEX_MODES = {"LIVF+PQ-CodesOnly"}
_TRAINED_ROUTER_SOURCES = {
    "BLISS": "BLISS",
}
_CLASSICAL_SWEEPS = {
    "HNSW": (32, 64, 128, 256),
    "IVF": (10, 20, 50, 100),
    "IVFPQ": (10, 20, 50, 100),
    "IVFPQ+R": (10, 20, 50, 100),
    "IVFPQFS+R": (10, 20, 50, 100),
    # MRPT's own autotuner, one index grown without a target and subset per target recall@10
    # (percent). Its operating points are recall targets, not probe counts.
    "MRPT": (50, 70, 80, 90, 95, 99),
    # ScaNN: num_leaves_to_search; the tree has the dataset's list count (qps campaign only).
    "ScaNN": (3, 5, 7, 10, 14, 20, 30, 50),
    "ScaNN-NoSOAR": (3, 5, 7, 10, 14, 20, 30, 50),
}
# Denser sweeps (run_cell --sweep-set dense); each default sweep is a subset.
_DENSE_NPROBE = (3, 5, 7, 10, 14, 20, 30, 50, 100, 200)
_DENSE_CLASSICAL_SWEEPS = {
    "HNSW": (16, 32, 64, 128, 256, 512),
    "IVF": _DENSE_NPROBE,
    "IVFPQ+R": _DENSE_NPROBE,
    "IVFPQFS+R": _DENSE_NPROBE,
}
# Exact re-rank depths swept at every nprobe of the dense sweep (search-time parameter, no rebuild).
_DENSE_RERANK_DEPTHS = {"IVFPQ+R": (64, 128, 256, 512), "IVFPQFS+R": (64, 128, 256, 512)}


def classical_sweep(method_id: str, sweep_set: str = "default") -> tuple[int, ...]:
    if sweep_set in ("dense", "final") and method_id in _DENSE_CLASSICAL_SWEEPS:
        return _DENSE_CLASSICAL_SWEEPS[method_id]
    return _CLASSICAL_SWEEPS[method_id]


def rerank_depths(method_id: str, sweep_set: str = "default") -> tuple[int, ...] | None:
    return _DENSE_RERANK_DEPTHS.get(method_id) if sweep_set in ("dense", "final") else None


_ROUTER_PROBE_SWEEP = tuple(
    {"operating_point_id": f"probe-{probe}", "probe_depth": probe}
    for probe in (5, 10, 20, 40)
)
_PROPOSED_QUERY_SWEEP = tuple(
    {
        "operating_point_id": schedule.operating_point_id,
        "m_base": schedule.m_base,
        "entropy_scale": schedule.entropy_scale,
        "m_max": schedule.m_max,
    }
    for schedule in PROPOSED_QUERY_SCHEDULES
)
# Geometric recipe, its decomposition and the partition x routing factorial: fixed probes, wider range.
_RECIPE_FAMILY = {
    "GeoRecipe+PQ", "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50",
    "GeoRecipe+PQ-NoCascade", "Factorial-KMeansLists-MLP", "Factorial-LearnedLists-Centroid",
    "Factorial-LearnedLists-MLP",
}
_WIDE_QUERY_SWEEP = tuple(
    {
        "operating_point_id": schedule.operating_point_id,
        "m_base": schedule.m_base,
        "entropy_scale": schedule.entropy_scale,
        "m_max": schedule.m_max,
    }
    for schedule in WIDE_QUERY_SCHEDULES
)
_DECOMPOSITION_METHODS = {
    *_FINAL_ABLATION_IDS,
    "LIVF+PQ-NoMultiAssign", "LIVF+PQ-NoCascade", "LIVF+PQ-FixedProbe",
    "LIVF+PQ-StandardCodes", "LIVF+PQ-RandomReplicate", "LIVF+PQ-LoadAwareReplicate",
    "LIVF+PQ-GeoSpillReplicate", "LIVF+PQ-GeoEntropyProbe",
    "LIVF+PQ-CappedLists", "LIVF+PQ-RankProbe", "LIVF+PQ-RankProbeA1",
    "LIVF+PQ-NoCopiesSameLists", "LIVF+PQ-Repaired", "GeoRecipe+PQ",
    "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50", "GeoRecipe+PQ-NoCascade", "Factorial-KMeansLists-MLP", "Factorial-LearnedLists-Centroid", "Factorial-LearnedLists-MLP", "LIVF+PQ-Tau050", "LIVF+PQ-Tau090", "LIVF+PQ-R2", "LIVF+PQ-R4",
}
_TRAINED_VARIANTS = {"LIVF+PQ-SoftmaxCE", "LIVF+PQ-Epochs60", "LIVF+PQ-Hidden1024", "LIVF+PQ-L512", "LIVF+PQ-L2048"}
_QUERY_SWEEP_METHODS = {
    "BLISS", "NeuralLSH", "LIRA", "LIVF", "LIVF+PQ", "LIVF+PQ-CodesOnly",
    *_DECOMPOSITION_METHODS, *_TRAINED_VARIANTS,
}


def _final_fixed_points(prefix: str = "probe") -> tuple[dict[str, object], ...]:
    return tuple(
        {"operating_point_id": f"{prefix}-{p}", "probe_depth": p, "m_base": p, "m_max": p}
        for p in FINAL_FIXED_PROBES
    )


def _final_adaptive_points() -> tuple[dict[str, object], ...]:
    # entropy_scale is calibrated per m_base at serving (entropy_scale_auto_serving), not listed here
    return tuple(
        {"operating_point_id": f"adapt-{m}", "m_base": m, "m_max": 4 * m + 10} for m in FINAL_ADAPTIVE_M_BASE
    )


def final_probe_family(method_id: str) -> str:
    """'fixed', 'rank' or 'adaptive': which final operating-point family a router-family cell sweeps."""
    if method_id == "LIVF+PQ-RankAlloc050":
        return "rank"
    if method_id.startswith("Recipe-"):
        return "fixed"
    if method_id.startswith("Grid-"):
        return "fixed" if method_id.endswith("-fix") else "adaptive"
    return "adaptive"


def _query_operating_points(method_id: str, sweep_set: str = "default") -> tuple[dict[str, object], ...]:
    if sweep_set == "final" and method_id not in {"BLISS", "NeuralLSH", "LIRA"}:
        family = final_probe_family(method_id)
        return {"fixed": _final_fixed_points, "rank": lambda: _final_fixed_points("rank"),
                "adaptive": _final_adaptive_points}[family]()
    if method_id in {"BLISS", "NeuralLSH"}:
        return _ROUTER_PROBE_SWEEP
    if method_id in _RECIPE_FAMILY:
        return tuple(
            {"operating_point_id": f"probe-{p}", "probe_depth": p, "m_base": p, "m_max": p}
            for p in FIXED_PROBE_SWEEP + (30, 50)
        )
    if method_id in {"LIVF+PQ-FixedProbe"}:
        return tuple(
            {"operating_point_id": f"probe-{p}", "probe_depth": p, "m_base": p, "m_max": p}
            for p in FIXED_PROBE_SWEEP
        )
    if method_id in {"LIVF+PQ-RankProbe", "LIVF+PQ-RankProbeA1", "LIVF+PQ-Repaired"}:
        return tuple(
            {"operating_point_id": f"rank-{p}", "probe_depth": p, "m_base": p, "m_max": p}
            for p in FIXED_PROBE_SWEEP
        )
    if method_id == "LIVF+PQ-NoCopiesSameLists":
        return _PROPOSED_QUERY_SWEEP + _WIDE_QUERY_SWEEP
    if method_id in {"LIVF", "LIVF+PQ", "LIVF+PQ-CodesOnly"} | _DECOMPOSITION_METHODS | _TRAINED_VARIANTS:
        return _PROPOSED_QUERY_SWEEP
    if method_id == "LIRA":
        return (
            {"operating_point_id": "threshold-economy"},
            {"operating_point_id": "threshold-selected"},
            {"operating_point_id": "threshold-recall"},
        )
    return ()


def _make_method(method: str, dataset: str, *, seed: int):
    method_id = canonical_method_id(method)
    if method_id == "HNSW":
        return Hnsw(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id == "IVF":
        return Ivf(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id == "IVFPQ":
        return IvfPQ(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id in {"IVFPQ+R", "IVFPQFS+R"}:
        return make_faiss_method(method_id, dataset, seed=seed)
    if method_id == "MRPT":
        from methods.mrpt_baseline import Mrpt
        return Mrpt(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id == "ScaNN":
        from methods.scann_baseline import Scann
        return Scann(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id == "ScaNN-NoSOAR":
        from methods.scann_baseline import ScannNoSoar
        return ScannNoSoar(FaissConfig(dataset=dataset, index_seed=seed))
    if method_id == "BLISS":
        return Bliss(dataset, seed=seed)
    if method_id == "LIRA":
        return Lira(dataset, seed=seed)
    if method_id == "NeuralLSH":
        from methods.neural_lsh import NeuralLSH
        return NeuralLSH(dataset, seed=seed)
    if method_id == "LIVF":
        return LIVF(dataset, seed=seed)
    if method_id == "LIVF+PQ":
        return LIVFPQ(dataset, seed=seed)
    if method_id == "LIVF+PQ-CodesOnly":
        return LIVFPQCodesOnly(dataset, seed=seed)
    if method_id in _CHECKPOINT_ABLATIONS or method_id in _TRAINED_VARIANTS:
        return make_livf_ablation(method_id, dataset, seed=seed)
    raise ValueError(f"Unsupported competitiveness method: {method}")


def _load_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else []


def _norm_text(value: object) -> str:
    return str(value or "").strip()


def _norm_int(value: object) -> int:
    if value is None or not str(value).strip():
        return 0
    return int(float(str(value).strip()))


def _merge_rows(existing: list[dict[str, object]], new_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    merged: dict[tuple[object, ...], dict[str, object]] = {}
    replacement_scopes = {
        (
            _norm_text(row.get("dataset")),
            _norm_text(row.get("method_id") or row.get("method")),
            _norm_int(row.get("seed")),
        )
        for row in new_rows
    }
    retained_existing = [
        row
        for row in existing
        if (
            _norm_text(row.get("dataset")),
            _norm_text(row.get("method_id") or row.get("method")),
            _norm_int(row.get("seed")),
        )
        not in replacement_scopes
    ]
    for row in retained_existing + new_rows:
        method_raw = _norm_text(row.get("method_id") or row.get("method"))
        try:
            method_id = canonical_method_id(method_raw)
        except ValueError:
            method_id = method_raw
        operating_point_id = _norm_text(row.get("operating_point_id")) or "default"
        batch_size = _norm_int(row.get("query_batch_size") or row.get("batch_size"))
        key = (
            _norm_text(row.get("dataset")),
            method_id,
            _norm_int(row.get("seed")),
            operating_point_id,
            batch_size,
        )
        normalized = dict(row)
        normalized["dataset"] = key[0]
        normalized["method"] = method_id
        normalized["method_id"] = method_id
        normalized["seed"] = key[2]
        normalized["operating_point_id"] = operating_point_id
        merged[key] = normalized
    return sorted(
        merged.values(),
        key=lambda row: (
            str(row.get("dataset", "")),
            method_sort_key(str(row.get("method_id") or row.get("method") or "")),
            int(row.get("seed", 0) or 0),
            str(row.get("operating_point_id", "default")),
            int(row.get("query_batch_size", 0) or 0),
        ),
    )


def _checkpoint_from_rows(
    rows: list[dict[str, object]],
    *,
    dataset: str,
    seed: int,
    method_id: str = "LIVF+PQ",
) -> Path | None:
    for row in rows:
        if (
            _norm_text(row.get("dataset")) == dataset
            and _norm_text(row.get("method_id") or row.get("method")) == method_id
            and _norm_int(row.get("seed")) == seed
        ):
            path = Path(_norm_text(row.get("experiment_dir"))).expanduser()
            if path.exists() and (path / "RUN_DONE.json").exists():
                return path.resolve()
    return None


def _validate_checkpoint_compatibility(
    checkpoint: Path,
    target_request: dict[str, object],
) -> None:
    """Reject a structurally valid checkpoint from another code/data state."""

    source_request_path = checkpoint / "run_request.json"
    marker_path = checkpoint / "RUN_DONE.json"
    if not source_request_path.exists() or not marker_path.exists():
        raise RuntimeError(f"Checkpoint is incomplete: {checkpoint}")
    source = json.loads(source_request_path.read_text(encoding="utf-8"))
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("request_hash") != source.get("request_hash"):
        raise RuntimeError(f"Checkpoint completion marker does not match its request: {checkpoint}")
    comparisons = {
        "dataset": (source.get("dataset"), target_request.get("dataset")),
        "seed": (source.get("seed"), target_request.get("seed")),
        "dataset_fingerprint": (
            source.get("dataset_fingerprint"),
            target_request.get("dataset_fingerprint"),
        ),
        "runtime_source_fingerprint": (
            source.get("runtime_source_fingerprint"),
            target_request.get("runtime_source_fingerprint"),
        ),
        "runtime_environment_fingerprint": (
            source.get("runtime_environment_fingerprint"),
            target_request.get("runtime_environment_fingerprint"),
        ),
    }
    mismatches = [key for key, (left, right) in comparisons.items() if left != right]
    if mismatches:
        raise RuntimeError(
            f"Checkpoint {checkpoint} is incompatible with the target request: {mismatches}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible LIVF paper competitiveness matrix.")
    parser.add_argument("--datasets", default="glove10k")
    parser.add_argument("--methods", default=",".join(COMPETITIVENESS_METHODS))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--experiments-root", default="experiments")
    parser.add_argument("--exports-root", default="paper_exports")
    parser.add_argument("--export-subdir", default="competitiveness")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse only hash-validated completed cells.")
    parser.add_argument(
        "--router-checkpoint-summary",
        help=(
            "Optional all_datasets_summary.json containing completed router checkpoints. "
            "Use a competitiveness summary for LIVF+PQ ablations and an initialization "
            "summary for learned controls."
        ),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    datasets = parse_datasets([args.datasets])
    requested_methods = [token.strip() for token in args.methods.split(",") if token.strip()]
    # Registry order guarantees the full compressed method is available before
    # its checkpoint-sharing ablations even if a caller supplies another order.
    requested_methods.sort(key=method_sort_key)
    seeds = [int(token.strip()) for token in args.seeds.split(",") if token.strip()]
    data_root = Path(args.data_root).expanduser().resolve()
    exp_root = Path(args.experiments_root).expanduser().resolve()
    export_dir = ensure_dir(Path(args.exports_root).expanduser().resolve() / args.export_subdir)
    checkpoint_rows: list[dict[str, object]] = []
    if args.router_checkpoint_summary:
        checkpoint_summary = Path(args.router_checkpoint_summary).expanduser().resolve()
        checkpoint_rows = _load_rows(checkpoint_summary)
        if not checkpoint_rows:
            raise RuntimeError(f"No checkpoint rows found in {checkpoint_summary}")

    all_new_rows: list[dict[str, object]] = []
    for dataset in datasets:
        banner("dataset", f"{dataset} | {args.export_subdir}")
        dataset_json = export_dir / f"{dataset}_summary.json"
        existing_rows = _load_rows(dataset_json)
        baseline_rows = []
        if args.export_subdir == "ablations" and checkpoint_rows:
            baseline_rows = [
                row
                for row in checkpoint_rows
                if _norm_text(row.get("dataset")) == dataset
                and _norm_text(row.get("method_id") or row.get("method")) in {"LIVF", "LIVF+PQ"}
                and _norm_int(row.get("seed")) in seeds
                and _norm_text(row.get("operating_point_id")) == "balanced"
            ]
            all_new_rows.extend(baseline_rows)
        rows: list[dict[str, object]] = []
        train = queries = neighbors = None
        checkpoints: dict[int, Path] = {}
        for seed in seeds:
            existing_checkpoint = _checkpoint_from_rows(
                existing_rows + checkpoint_rows,
                dataset=dataset,
                seed=seed,
                method_id="LIVF+PQ",
            )
            if existing_checkpoint is not None:
                checkpoints[seed] = existing_checkpoint
            for requested_method in requested_methods:
                method_id = canonical_method_id(requested_method)
                method = _make_method(requested_method, dataset, seed=seed)
                requested_config = config_payload(method)
                if method_id in _CLASSICAL_SWEEPS:
                    requested_config["operating_points"] = list(_CLASSICAL_SWEEPS[method_id])
                elif method_id in _QUERY_SWEEP_METHODS:
                    requested_config["query_operating_points"] = list(_query_operating_points(method_id))
                request = build_run_request(
                    repo_root=repo_root,
                    data_root=data_root,
                    dataset=dataset,
                    method_id=method_id,
                    requested_method=requested_method,
                    seed=seed,
                    config=requested_config,
                    study=args.export_subdir,
                    operating_point_id=(
                        "frontier"
                        if method_id in _CLASSICAL_SWEEPS or method_id in _QUERY_SWEEP_METHODS
                        else "balanced" if args.export_subdir == "ablations" else "default"
                    ),
                )
                exp_dir = experiment_cell_dir(exp_root, request)
                valid, reason = validate_completed_cell(exp_dir, request)
                if args.resume and valid:
                    stored = json.loads((exp_dir / "competitiveness_summary.json").read_text(encoding="utf-8"))
                    resumed_rows = stored if isinstance(stored, list) else [stored]
                    info(f"resume: {dataset}/{method_id}/seed{seed} -> {exp_dir.name} ({reason})")
                    rows.extend(resumed_rows)
                    all_new_rows.extend(resumed_rows)
                    if method_id == "LIVF+PQ":
                        checkpoints[seed] = exp_dir
                    continue
                if (exp_dir / "RUN_DONE.json").exists() and not valid:
                    raise RuntimeError(f"Stale or corrupt completed cell {exp_dir}: {reason}")
                write_run_request(exp_dir, request)
                info(f"running {method_id} seed={seed} -> {exp_dir}")
                if hasattr(method, "run"):
                    if train is None or queries is None or neighbors is None:
                        from datasets import load_search_dataset

                        train, queries, neighbors = load_search_dataset(dataset, data_root)
                    if method_id in _CLASSICAL_SWEEPS:
                        raw_rows = method.run_sweep(  # type: ignore[attr-defined]
                            train,
                            queries,
                            neighbors,
                            exp_dir,
                            data_root=data_root,
                            operating_points=_CLASSICAL_SWEEPS[method_id],
                        )
                    else:
                        raw_rows = [method.run(train, queries, neighbors, exp_dir, data_root=data_root)]  # type: ignore[attr-defined]
                else:
                    kwargs: dict[str, object] = {
                        "data_root": data_root,
                        "exp_dir": exp_dir,
                        "force_prepare": args.force_prepare,
                    }
                    if method_id in _CHECKPOINT_ABLATIONS | _SHARED_MADAPT_INDEX_MODES:
                        checkpoint = checkpoints.get(seed)
                        if checkpoint is None:
                            raise RuntimeError(
                                f"{method_id} requires the full LIVF+PQ cell for {dataset}/seed{seed} "
                                "in the same run or a validated resumed summary."
                            )
                        _validate_checkpoint_compatibility(checkpoint, request)
                        kwargs["router_checkpoint_dir"] = checkpoint
                    elif method_id in _TRAINED_ROUTER_SOURCES and checkpoint_rows:
                        source_method = _TRAINED_ROUTER_SOURCES[method_id]
                        checkpoint = _checkpoint_from_rows(
                            checkpoint_rows,
                            dataset=dataset,
                            seed=seed,
                            method_id=source_method,
                        )
                        if checkpoint is None:
                            raise RuntimeError(
                                f"{method_id} requires the completed {source_method} initialization "
                                f"checkpoint for {dataset}/seed{seed}."
                            )
                        _validate_checkpoint_compatibility(checkpoint, request)
                        kwargs["router_checkpoint_dir"] = checkpoint
                    if method_id == "LIRA":
                        raw_rows = method.run_competitiveness_sweep(**kwargs)  # type: ignore[attr-defined]
                    elif method_id in _QUERY_SWEEP_METHODS:
                        raw_rows = method.run_competitiveness_sweep(  # type: ignore[attr-defined]
                            **kwargs,
                            operating_points=list(_query_operating_points(method_id)),
                        )
                    else:
                        raw_rows = [method.run_competitiveness(**kwargs)]  # type: ignore[attr-defined]
                completed_rows: list[dict[str, object]] = []
                for raw_row in raw_rows:
                    row = decorate_method_row(raw_row, requested_method=requested_method)
                    row["operating_point_id"] = (
                        "balanced"
                        if args.export_subdir == "ablations"
                        else str(row.get("operating_point_id") or "default")
                    )
                    row["request_hash"] = request["request_hash"]
                    row["experiment_dir"] = str(exp_dir)
                    completed_rows.append(row)
                write_json(
                    exp_dir / "competitiveness_summary.json",
                    completed_rows if len(completed_rows) > 1 else completed_rows[0],
                )
                mark_completed_cell(exp_dir, request, completed_rows)
                if method_id == "LIVF+PQ":
                    checkpoints[seed] = exp_dir
                rows.extend(completed_rows)
                all_new_rows.extend(completed_rows)

        merged_rows = _merge_rows(existing_rows, baseline_rows + rows)
        write_csv(export_dir / f"{dataset}_summary.csv", merged_rows)
        write_json(dataset_json, merged_rows)
        info(f"dataset summary -> {export_dir / f'{dataset}_summary.csv'}")

    all_json = export_dir / "all_datasets_summary.json"
    merged_all = _merge_rows(_load_rows(all_json), all_new_rows)
    write_csv(export_dir / "all_datasets_summary.csv", merged_all)
    write_json(all_json, merged_all)
    info(f"all-datasets summary -> {export_dir / 'all_datasets_summary.csv'}")


if __name__ == "__main__":
    main()
