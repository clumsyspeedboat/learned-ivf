"""Write the cell plan (cells.tsv) and the make fragment (cells.mk) for one campaign."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from datasets import router_sample_key  # noqa: E402

DATASETS = ["glove", "sift", "gist", "deep1m"]
CLASSICAL = ["HNSW", "IVF", "IVFPQ", "IVFPQ+R", "MRPT"]
LEARNED_SINGLE = ["NeuralLSH", "LIRA"]
DECOMPOSITION = [
    "LRIVF+PQ-NoMultiAssign", "LRIVF+PQ-NoCascade", "LRIVF+PQ-FixedProbe",
    "LRIVF+PQ-StandardCodes", "LRIVF+PQ-RandomReplicate", "LRIVF+PQ-LoadAwareReplicate",
    "LRIVF+PQ-GeoSpillReplicate", "LRIVF+PQ-GeoEntropyProbe",
]
# Checkpoint ablations of the add-on campaign: the two existing controls the new hypotheses compare
# against, then the six serving controls.
ADDON_DECOMPOSITION = [
    "LRIVF+PQ-FixedProbe", "LRIVF+PQ-GeoSpillReplicate",
    "LRIVF+PQ-CappedLists", "LRIVF+PQ-RankProbe", "LRIVF+PQ-RankProbeA1",
    "LRIVF+PQ-NoCopiesSameLists", "LRIVF+PQ-Repaired", "GeoRecipe+PQ",
]
QPS_METHODS = ["HNSW", "IVF", "IVFPQ", "IVFPQ+R", "MRPT", "BLISS", "LRIVF", "LRIVF+PQ",
               "LRIVF+PQ-GeoSpillReplicate", "LRIVF+PQ-Repaired", "GeoRecipe+PQ",
               "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C25", "IVFPQFS+R", "Factorial-KMeansLists-MLP", "ScaNN"]
# QPS cells of checkpoint ablations depend on the qps campaign's own LRIVF+PQ cell.
QPS_CHECKPOINT_METHODS = ("LRIVF+PQ-GeoSpillReplicate", "LRIVF+PQ-Repaired", "GeoRecipe+PQ",
                          "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C25", "Factorial-KMeansLists-MLP")

# addon2: partition x routing factorial, recipe decomposition, tuned baselines, constant sensitivity.
ADDON2_CLASSICAL = ["IVF", "IVFPQ+R", "HNSW", "IVFPQFS+R"]  # dense sweeps, seed 0
ADDON2_RECIPE = ["GeoRecipe+PQ", "GeoRecipe+PQ-C0", "GeoRecipe+PQ-C10", "GeoRecipe+PQ-C25", "GeoRecipe+PQ-C50",
                 "GeoRecipe+PQ-NoCascade"]
ADDON2_FACTORIAL = ["Factorial-KMeansLists-MLP", "Factorial-LearnedLists-Centroid", "Factorial-LearnedLists-MLP"]
ADDON2_SENSITIVITY = ["LRIVF+PQ-Tau050", "LRIVF+PQ-Tau090", "LRIVF+PQ-R2", "LRIVF+PQ-R4"]
MAIN_PQ = "LRIVF+PQ"
LEARNED_PREFIXES = ("LRIVF", "GeoRecipe", "Factorial-")


def sweep_set_of(campaign: str, method: str) -> str:
    """Classical methods of the addon2 campaigns run the dense sweeps."""
    return "dense" if campaign.startswith("addon2") and method in ADDON2_CLASSICAL else "default"


def matrix(campaign: str) -> list[tuple[str, str, str, int]]:
    """(study, dataset, method_id, seed) for every cell."""
    cells: list[tuple[str, str, str, int]] = []
    if campaign == "qps":
        return [("main", d, m, 0) for d in DATASETS for m in QPS_METHODS]
    if campaign in ("addon2", "addon2-smoke"):
        smoke = campaign == "addon2-smoke"
        seeds_of = {"glove10k": [0]} if smoke else {"glove": [0, 1, 2], "sift": [0, 1, 2], "gist": [0, 1, 2], "deep1m": [0]}
        for d, seeds in seeds_of.items():
            for s in seeds:
                cells.append(("main", d, MAIN_PQ, s))
            for m in ADDON2_CLASSICAL:
                cells.append(("main", d, m, 0))
            for m in ADDON2_RECIPE + ADDON2_FACTORIAL + ["LRIVF+PQ-NoCascade"]:
                for s in seeds:
                    cells.append(("decomposition", d, m, s))
            if smoke or d in ("glove", "sift"):
                for m in ADDON2_SENSITIVITY:
                    cells.append(("decomposition", d, m, 0))
        return cells
    if campaign in ("addon", "addon-smoke"):
        ds, seeds = (["glove10k"], [0]) if campaign == "addon-smoke" else (DATASETS, [0, 1, 2])
        for d in ds:
            for s in seeds:
                cells.append(("main", d, MAIN_PQ, s))
            cells.append(("main", d, "IVFPQ+R", 0))
            for m in ADDON_DECOMPOSITION:
                for s in seeds:
                    cells.append(("decomposition", d, m, s))
        return cells
    if campaign == "smoke":
        ds, seeds3, seeds1 = ["glove10k"], [0], [0]
        variants_small = ds
    else:
        ds, seeds3, seeds1 = DATASETS, [0, 1, 2], [0]
        variants_small = ["glove", "sift"]
    for d in ds:
        for m in CLASSICAL + LEARNED_SINGLE:
            cells.append(("main", d, m, 0))
        for m in ["BLISS", "LRIVF", "LRIVF+PQ"]:
            for s in seeds3:
                cells.append(("main", d, m, s))
        for m in DECOMPOSITION:
            for s in seeds3:
                cells.append(("decomposition", d, m, s))
        for s in seeds3:
            cells.append(("variants", d, "LRIVF+PQ-SoftmaxCE", s))
    for d in variants_small:
        for m in ["LRIVF+PQ-Epochs60", "LRIVF+PQ-Hidden1024"]:
            cells.append(("variants", d, m, 0))
    return cells


def profile_of(method: str, campaign: str) -> str:
    if campaign == "qps":
        return "qps"
    if method.startswith(LEARNED_PREFIXES):
        return "lrivf"
    if method in ("BLISS", "NeuralLSH", "LIRA"):
        return "learned"
    return "classical"


def is_learned(method: str) -> bool:
    return method.startswith(LEARNED_PREFIXES) or method in ("BLISS", "NeuralLSH", "LIRA")


def slug(method: str) -> str:
    return method.lower().replace("+", "-")


def priority(study: str, d: str, m: str) -> tuple[int, int]:
    order = {"deep1m": 0, "gist": 1, "sift": 2, "glove": 3}
    o = order.get(d, 9)
    if study == "main" and m in ("LIRA", "NeuralLSH"):
        r = 1
    elif study == "main" and m in ("LRIVF+PQ", "LRIVF", "BLISS") and d in ("deep1m", "gist"):
        r = 2
    elif study == "main" and m in CLASSICAL:
        r = 3
    elif study == "main":
        r = 4
    elif study == "variants" and m == "LRIVF+PQ-SoftmaxCE" and d in ("deep1m", "gist"):
        r = 5
    elif study == "decomposition":
        r = 6
    else:
        r = 7
    return r, o


def build(campaign: str, runs_root: str):
    base = f"{runs_root}/{campaign}"
    st = f"{base}/stamps"
    rows = []
    prepares: dict[str, tuple[str, int]] = {}
    for study, d, m, s in matrix(campaign):
        stamp = f"{st}/{study}/{d}/{slug(m)}/seed{s}.done"
        deps = []
        if is_learned(m):
            key = router_sample_key(d, max_samples=1_000_000, seed=s)
            ps = f"{st}/prepare/{d}-{key}.done"
            prepares.setdefault(ps, (d, 0 if key == "full" else s))
            deps.append(ps)
        if study == "decomposition" or (campaign == "qps" and m in QPS_CHECKPOINT_METHODS):
            deps.append(f"{st}/main/{d}/{slug(MAIN_PQ)}/seed{s}.done")
        rows.append((study, d, m, s, profile_of(m, campaign), stamp, deps))
    return base, st, rows, prepares


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, choices=["smoke", "paper", "qps", "addon", "addon-smoke", "addon2", "addon2-smoke"])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--skip-failed", action="store_true")
    a = ap.parse_args()
    base, st, rows, prepares = build(a.campaign, a.runs_root)
    plan = Path(base) / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    with open(plan / "cells.tsv", "w", encoding="utf-8") as fh:
        fh.write("study\tdataset\tmethod_id\tseed\tprofile\tstamp\tdepends_on\n")
        for study, d, m, s, prof, stamp, deps in rows:
            fh.write(f"{study}\t{d}\t{m}\t{s}\t{prof}\t{stamp}\t{','.join(deps)}\n")
    ordered = sorted(rows, key=lambda r: priority(r[0], r[1], r[2]))
    if a.skip_failed:
        ordered = [r for r in ordered if not Path(r[5] + ".failed").exists()]
    out = [f"ST := {st}", "cells: " + " ".join(r[5] for r in ordered)]
    for ps, (d, seed) in sorted(prepares.items()):
        log = f"{base}/logs/prepare-{Path(ps).stem}.log"
        out.append(f"{ps}: | $(ST)/build.done")
        out.append(
            f"\t@mkdir -p {base}/logs $(@D) && env OMP_NUM_THREADS=$(THREADS_PREPARE) "
            f"OPENBLAS_NUM_THREADS=$(THREADS_PREPARE) PYTHONPATH=src nice -n $(NICE) $(PY) src/prepare.py "
            f"--data-root $(DATA_ROOT) --dataset {d} --seed {seed} > {log} 2>&1 && touch $@"
        )
    for study, d, m, s, prof, stamp, deps in rows:
        out.append(f"{stamp}: {' '.join(deps)} | $(ST)/build.done")
        sweep = sweep_set_of(a.campaign, m)
        out.append(f"\t@bash scripts/cell.sh {base} {study} {d} '{m}' {s} {prof} $@" + (f" {sweep}" if sweep != "default" else ""))
    (plan / "cells.mk").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[plan] {a.campaign}: {len(rows)} cells -> {plan / 'cells.tsv'}")


if __name__ == "__main__":
    main()
