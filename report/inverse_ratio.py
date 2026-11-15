"""1/Ratio@10 (inverse approximation ratio; Dimitropoulos et al., 'ANN Search: Recall What Matters', arXiv 2606.04522)
for every operating point, from the top-10 IDs stored in the per-query sidecars and the exact dataset vectors.

Per query: Ratio@10 = mean_j d(q, r_j) / d(q, n_j) over ranks j with a returned id; 1/Ratio@10 is its inverse
(1 = exact). Distances: L2 for L2 corpora, 1 - cosine for angular ones. Writes R/exports/inverse_ratio.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import load_rows  # noqa: E402
from datasets import load_search_dataset  # noqa: E402
from presets import DATASETS  # noqa: E402


def dist(q, x, cosine):
    if cosine:
        qn = q / max(np.linalg.norm(q), 1e-12)
        xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return 1.0 - xn @ qn
    return np.linalg.norm(x - q, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    cache = {}
    for rec in load_rows(a.campaign_root / "exports" / "rows.csv"):
        ds = rec["dataset"]
        sidecar = Path(rec["experiment_dir"]) / "operating_points" / rec["operating_point_id"] / "per_query_debug.csv"
        if not sidecar.exists():
            continue
        if ds not in cache:
            cache = {ds: load_search_dataset(ds, a.data_root)}
        base, queries, truth = cache[ds]
        cosine = str(DATASETS[ds].metric).lower() == "cosine"
        with sidecar.open() as fh:
            recs = [r for r in csv.DictReader(fh) if r.get("top10")]
        if not recs:
            continue
        inv = []
        for r in recs:
            qid = int(r["query_id"])
            ids = np.array([int(v) for v in r["top10"].split()], dtype=np.int64)
            ids = ids[ids >= 0]
            if ids.size == 0:
                inv.append(0.0)
                continue
            q = np.asarray(queries[qid], dtype=np.float32)
            dr = dist(q, np.asarray(base[ids], dtype=np.float32), cosine)
            dn = dist(q, np.asarray(base[truth[qid, : ids.size]], dtype=np.float32), cosine)
            ratio = float(np.mean((dr + 1e-9) / (dn + 1e-9)))
            inv.append(1.0 / max(ratio, 1e-12))
        rows.append({"study": rec["study"], "dataset": ds, "method_id": rec["method_id"], "seed": rec["seed"],
                     "operating_point_id": rec["operating_point_id"], "sidecar": str(sidecar),
                     "queries": len(inv), "inverse_ratio_at_10": float(np.mean(inv)),
                     "inverse_ratio_at_10_p05": float(np.percentile(inv, 5))})
    a.out = a.campaign_root / "exports"
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "inverse_ratio.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)
    print(f"[inverse-ratio] {len(rows)} operating points -> {a.out / 'inverse_ratio.csv'}")


if __name__ == "__main__":
    main()
