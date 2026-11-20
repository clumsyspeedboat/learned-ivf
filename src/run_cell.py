from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from pathlib import Path

from artifacts import write_json
from cli_run_competitiveness import (
    _CHECKPOINT_ABLATIONS,
    checkpoint_source,
    _CLASSICAL_SWEEPS,
    _QUERY_SWEEP_METHODS,
    _TRAINED_VARIANTS,
    _make_method,
    classical_sweep,
    rerank_depths,
    _query_operating_points,
    _validate_checkpoint_compatibility,
)
from datasets import load_search_dataset
from method_registry import canonical_method_id, decorate_method_row
from run_contract import (
    build_run_request,
    config_payload,
    experiment_cell_dir,
    mark_completed_cell,
    validate_completed_cell,
    write_run_request,
)

_STUDIES = {"main": "competitiveness", "decomposition": "decomposition", "variants": "variants"}


def _write_stamp(path: Path, study: str, dataset: str, method_id: str, seed: int,
                 request: dict, exp_dir: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": study, "dataset": dataset, "method_id": method_id, "seed": seed,
        "request_hash": request["request_hash"], "experiment_dir": str(exp_dir), "rows": rows,
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    root = Path(args.campaign_root)
    exp_root = root / "experiments"
    data_root = Path(args.data_root)
    stamp = Path(args.stamp)
    X, K, M, study = args.dataset, args.seed, args.method, args.study
    method_id = canonical_method_id(M)
    method = _make_method(M, X, seed=K)
    config = config_payload(method)
    sweep_set = args.sweep_set
    if method_id in _CLASSICAL_SWEEPS:
        config["operating_points"] = list(classical_sweep(method_id, sweep_set))
        if sweep_set != "default":
            config["sweep_set"] = sweep_set
            config["rerank_depths"] = list(rerank_depths(method_id, sweep_set) or [])
    elif method_id in _QUERY_SWEEP_METHODS:
        config["query_operating_points"] = list(_query_operating_points(method_id, sweep_set))
        if sweep_set != "default":
            config["sweep_set"] = sweep_set
    else:
        raise SystemExit(f"{method_id} has no sweep")
    study_name = _STUDIES[study]
    request = build_run_request(
        repo_root=repo_root, data_root=data_root, dataset=X, method_id=method_id,
        requested_method=M, seed=K, config=config, study=study_name, operating_point_id="frontier",
    )
    exp_dir = experiment_cell_dir(exp_root, request)
    valid, reason = validate_completed_cell(exp_dir, request)
    if valid:
        rows = json.loads((exp_dir / "competitiveness_summary.json").read_text(encoding="utf-8"))
        _write_stamp(stamp, study, X, method_id, K, request, exp_dir, len(rows))
        return 0
    if (exp_dir / "RUN_DONE.json").exists():
        print(reason)
        return 2
    kwargs = {"data_root": data_root, "exp_dir": exp_dir, "force_prepare": False}
    if method_id in _CHECKPOINT_ABLATIONS:
        source = checkpoint_source(method_id)
        full = build_run_request(
            repo_root=repo_root, data_root=data_root, dataset=X, method_id=source,
            requested_method=source, seed=K,
            config=_source_config(source, X, K, sweep_set),
            study=_source_study(source), operating_point_id="frontier",
        )
        full_dir = experiment_cell_dir(exp_root, full)
        ok, why = validate_completed_cell(full_dir, full)
        if not ok:
            print(why)
            return 3
        _validate_checkpoint_compatibility(full_dir, request)
        kwargs["router_checkpoint_dir"] = full_dir
    write_run_request(exp_dir, request)
    if method_id in _CLASSICAL_SWEEPS:
        train, queries, neighbors = load_search_dataset(X, data_root)
        depths = rerank_depths(method_id, sweep_set)
        extra = {"rerank_depths": depths} if depths else {}
        raw = method.run_sweep(train, queries, neighbors, exp_dir, data_root=data_root,
                               operating_points=classical_sweep(method_id, sweep_set), **extra)
    elif method_id == "LIRA":
        raw = method.run_competitiveness_sweep(**kwargs)
    else:
        raw = method.run_competitiveness_sweep(
            **kwargs, operating_points=list(_query_operating_points(method_id, sweep_set)))
    rows = []
    for r in raw:
        row = decorate_method_row(r, requested_method=M)
        row["operating_point_id"] = str(row.get("operating_point_id") or "default")
        row["request_hash"] = request["request_hash"]
        row["experiment_dir"] = str(exp_dir)
        row["study"] = study
        rows.append(row)
    write_json(exp_dir / "competitiveness_summary.json", rows)
    mark_completed_cell(exp_dir, request, rows)
    _write_stamp(stamp, study, X, method_id, K, request, exp_dir, len(rows))
    return 0


def _source_study(source_id: str) -> str:
    """Study name the source cell was run under: the main cell, a trained variant, or a decomposition cell."""
    if source_id == "LIVF+PQ":
        return "competitiveness"
    return "variants" if source_id in _TRAINED_VARIANTS else "decomposition"


def _source_config(source_id: str, dataset: str, seed: int, sweep_set: str = "default") -> dict:
    """Config of the cell whose router checkpoint a cell reuses, built exactly like that cell's own."""
    m = _make_method(source_id, dataset, seed=seed)
    cfg = config_payload(m)
    cfg["query_operating_points"] = list(_query_operating_points(source_id, sweep_set))
    if sweep_set != "default":
        cfg["sweep_set"] = sweep_set
    return cfg


def _full_config(dataset: str, seed: int) -> dict:
    """Config of the main LIVF+PQ cell, built exactly like the main cell's."""
    return _source_config("LIVF+PQ", dataset, seed)


def main() -> None:
    p = argparse.ArgumentParser(description="Run exactly one campaign cell.")
    p.add_argument("--campaign-root", required=True)
    p.add_argument("--study", required=True, choices=sorted(_STUDIES))
    p.add_argument("--dataset", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--stamp", required=True)
    p.add_argument("--sweep-set", choices=("default", "dense", "final"), default="default")
    args = p.parse_args()
    try:
        rc = _run(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            print(exc.code, file=sys.stderr)
            rc = 1
        else:
            rc = 0
    except Exception:
        traceback.print_exc()
        rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
