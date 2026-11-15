"""H2 statistic: list-size concentration E = sum(n^2)/sum(n) of primary, served and k-means lists."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import load_rows  # noqa: E402

COPY_VARIANTS = {"LRIVF+PQ", "LRIVF+PQ-NoMultiAssign", "LRIVF+PQ-RandomReplicate",
                 "LRIVF+PQ-LoadAwareReplicate", "LRIVF+PQ-GeoSpillReplicate"}
COLS = ["study", "dataset", "method_id", "seed", "nlists", "E_primary", "max_primary", "empty_primary",
        "E_served", "max_served", "empty_served", "E_kmeans", "max_kmeans", "empty_kmeans",
        "E_primary_over_kmeans", "E_served_over_kmeans"]


def stat(sizes: np.ndarray):
    s = sizes.astype(np.float64)
    tot = s.sum()
    return (float((s * s).sum() / tot) if tot else 0.0, int(s.max()) if s.size else 0, int((s == 0).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    ap.add_argument("--data-root")
    a = ap.parse_args()
    root = Path(a.campaign_root)
    seen, out_rows = set(), []
    for r in load_rows(root / "exports" / "rows.csv"):
        if r["method_id"] not in COPY_VARIANTS:
            continue
        key = (r["study"], r["dataset"], r["method_id"], r["seed"])
        if key in seen:
            continue
        seen.add(key)
        st = Path(r["experiment_dir"]) / "staging"
        try:
            offsets = np.load(st / "lookups" / "rep0_offsets.npy")
            nlists = len(offsets) - 1
            primary = np.bincount(np.load(st / "point_to_buckets.npy")[:, 0].astype(np.int64), minlength=nlists)
            served = np.diff(offsets)
            km = np.bincount(np.load(st / "ivf_list_ids_index.npy").ravel().astype(np.int64), minlength=nlists)
        except Exception as exc:  # noqa: BLE001
            print(f"[list_balance] skip {key}: {exc}")
            continue
        ep, mp, zp = stat(primary)
        es, ms, zs = stat(served)
        ek, mk, zk = stat(km)
        out_rows.append(dict(zip(COLS, [*key, nlists, ep, mp, zp, es, ms, zs, ek, mk, zk,
                                        ep / ek if ek else "", es / ek if ek else ""])))
    out = root / "exports" / "list_balance.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(out_rows)
    print(f"[list_balance] {len(out_rows)} rows -> {out}")


if __name__ == "__main__":
    main()
