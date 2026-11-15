"""1/Ratio@10 (inverse approximation ratio; Dimitropoulos et al., 'ANN Search: Recall What Matters', arXiv 2606.04522)
for every operating point, from the top-10 IDs stored in the per-query sidecars and the exact dataset vectors.

Per query: Ratio@10 = mean_j d(q, r_j) / d(q, n_j) over ranks j with a returned id; 1/Ratio@10 is its inverse
(1 = exact). Distances: L2 for L2 corpora, 1 - cosine for angular ones. Writes analysis/inverse_ratio/inverse_ratio.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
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
    ap.add_argument("--experiments-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for ds_dir in sorted(p for p in a.experiments_root.iterdir() if p.is_dir() and p.name in DATASETS):
        base, queries, truth = load_search_dataset(ds_dir.name, a.data_root)
        cosine = str(DATASETS[ds_dir.name].metric).lower() == "cosine"
        for sidecar in sorted(ds_dir.glob("*/*/**/*per_query*.csv")):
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
            rel = sidecar.relative_to(ds_dir)
            rows.append({"dataset": ds_dir.name, "cell": str(rel.parts[0]), "run": str(rel.parts[1]),
                         "sidecar": str(rel), "queries": len(inv), "inverse_ratio_at_10": float(np.mean(inv)),
                         "inverse_ratio_at_10_p05": float(np.percentile(inv, 5))})
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "inverse_ratio.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)
    print(f"[inverse-ratio] {len(rows)} operating points -> {a.out / 'inverse_ratio.csv'}")


if __name__ == "__main__":
    main()
