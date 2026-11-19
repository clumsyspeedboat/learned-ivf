"""Collect every finished cell into R/exports/rows.csv and R/exports/replication.csv."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from method_registry import METHODS  # noqa: E402

ROW_COLS = ["study", "dataset", "method_id", "display_name", "seed", "operating_point_id", "recall_at_1",
            "recall_at_10", "recall_at_100", "avg_computations", "work_scoring_equivalent", "work_postings", "work_reported",
            "avg_probe_count", "qps_batch_1",
            "qps_batch_256", "rerank_depth", "total_serving_payload_mb", "build_total_s", "build_own_s", "router_train_s",
            # build-time breakdown: geometric methods report build_train_s (k-means / PQ / tree training)
            # and build_add_s; learned ones report initialization_s, router_train_s, index_build_compute_s
            "build_train_s", "build_add_s", "initialization_s", "index_build_compute_s",
            # index size: structure only (lists, graph, trees, codes) vs including the stored vectors
            "index_size_without_vectors_mb", "index_size_with_vectors_mb", "index_overhead_mb",
            "canonical_vector_payload_mb", "query_mem_peak_rss_mb",
            # True for decomposition cells: router training happened once in the main cell
            "reused_router_checkpoint", "experiment_dir"]
REP_COLS = ["study", "dataset", "method_id", "seed", "extra_copies", "copy_budget", "budget_points",
            "total_postings", "copy_fraction", "list_size_max",
            "jaccard_with_router_confidence", "geo_tau", "experiment_dir"]


# Methods that score exact distances only (no PQ stage): their avg_computations is already scoring work.
EXACT_ONLY = {"HNSW", "IVF", "MRPT", "BLISS", "LIRA", "NeuralLSH", "LRIVF"}


def work_columns(method_id: str, r: dict) -> dict:
    """The three work metrics of one result row (empty string = not available)."""
    def present(key):
        v = r.get(key)
        return v if v is not None and v != "" else None

    ac = present("avg_computations")
    se = present("distance_scoring_equivalent_work")
    if se is None and method_id in EXACT_ONLY:
        se = ac
    pf = present("candidates_before_prefilter")
    return {
        "work_scoring_equivalent": "" if se is None else se,
        "work_postings": "" if (pf if pf is not None else ac) is None else (pf if pf is not None else ac),
        "work_reported": "" if ac is None else ac,
    }


def stamps(root: Path):
    """Yield (stamp_path, stamp_dict) for every non-prepare .done stamp."""
    for p in sorted((root / "stamps").glob("*/*/*/seed*.done")):
        if p.parts[-5] == "prepare":
            continue
        yield p, json.loads(p.read_text(encoding="utf-8"))


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(v):
    try:
        x = float(v)
        return x
    except (TypeError, ValueError):
        return None


def _agg(rows, key, fn):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return fn(vals) if vals else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root")
    a = ap.parse_args()
    root = Path(a.campaign_root)
    out = root / "exports"
    out.mkdir(parents=True, exist_ok=True)
    rows, reps = [], []
    for _, st in stamps(root):
        exp = Path(st["experiment_dir"])
        summary = exp / "competitiveness_summary.json"
        if not summary.exists():
            continue
        data = json.loads(summary.read_text(encoding="utf-8"))
        for r in data if isinstance(data, list) else [data]:
            mid = st["method_id"]
            row = {c: r.get(c, "") for c in ROW_COLS}
            row.update(work_columns(mid, r))
            row.update(study=st["study"], dataset=st["dataset"], method_id=mid,
                       display_name=METHODS[mid].display_name, seed=st["seed"],
                       experiment_dir=str(exp))
            if row["operating_point_id"] == "":
                row["operating_point_id"] = "default"
            if row["router_train_s"] == "":
                row["router_train_s"] = r.get("train_s", r.get("router_train_time_s", ""))
            tm = exp / "train_metrics.json"
            if row["reused_router_checkpoint"] == "" and tm.exists():
                row["reused_router_checkpoint"] = json.loads(tm.read_text(encoding="utf-8")).get(
                    "reused_router_checkpoint", "")
            # Own build time: a reused router checkpoint's training is not this cell's cost.
            reused = str(row["reused_router_checkpoint"]).strip().lower() in ("true", "1")
            row["build_own_s"] = r.get("build_wall_s", "") if reused else row["build_total_s"]
            if reused and row["build_own_s"] == "" and tm.exists():
                row["build_own_s"] = json.loads(tm.read_text(encoding="utf-8")).get("build_wall_s", "")
            rows.append(row)
        rs = exp / "staging" / "replication_stats.json"
        if rs.exists():
            stats = json.loads(rs.read_text(encoding="utf-8"))
            stats = stats if isinstance(stats, list) else [stats]
            reps.append({
                "study": st["study"], "dataset": st["dataset"], "method_id": st["method_id"],
                "seed": st["seed"],
                "extra_copies": _agg(stats, "extra_copies", sum), "copy_budget": _agg(stats, "copy_budget", sum),
                "budget_points": _agg(stats, "budget_points", sum),
                "total_postings": _agg(stats, "total_postings", sum),
                "copy_fraction": _agg(stats, "copy_fraction", lambda v: v[0]),
                "list_size_max": _agg(stats, "list_size_max", max),
                "jaccard_with_router_confidence": _agg(stats, "jaccard_with_router_confidence",
                                                       lambda v: sum(v) / len(v)),
                "geo_tau": _agg(stats, "geo_tau", lambda v: sum(v) / len(v)),
                "experiment_dir": str(exp),
            })
    for name, cols, data in (("rows.csv", ROW_COLS, rows), ("replication.csv", REP_COLS, reps)):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
        print(f"[collect] {len(data)} rows -> {out / name}")


if __name__ == "__main__":
    main()
