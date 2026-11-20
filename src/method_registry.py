from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class MethodSpec:
    """Canonical experiment identity and paper-facing metadata for one method.

    ``method_id`` is the stable final-campaign identity. Obsolete identities
    are rejected rather than translated into a different method.
    ``display_name`` is the only name figures and tables should render.
    """

    method_id: str
    display_name: str
    family: str
    serving_mode: str
    order: int
    color: str
    marker: str
    roles: tuple[str, ...]
    learned: bool = False
    compressed: bool = False
    exact_rerank: bool = False
    default_seed_count: int = 1
    requires_full_vectors: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_SPECS = (
    MethodSpec("HNSW", "HNSW", "graph", "exact-graph", 0, "#1b9e77", "o", ("competitiveness", "main")),
    MethodSpec("IVF", "IVF-Flat", "classical-ivf", "exact-scan", 1, "#d95f02", "s", ("competitiveness", "main")),
    MethodSpec(
        "IVFPQ", "IVF-PQ", "classical-ivf", "codes-only", 2, "#a6761d", "o",
        ("competitiveness", "main"), compressed=True, requires_full_vectors=False,
    ),
    MethodSpec(
        "IVFPQ+R",
        "IVF-PQ+R",
        "classical-ivf",
        "pq-rerank",
        3,
        "#e6ab02",
        "X",
        ("competitiveness", "main"),
        compressed=True,
        exact_rerank=True,
    ),
    MethodSpec(
        "BLISS",
        "BLISS",
        "learned-partition",
        "exact-scan",
        4,
        "#e7298a",
        "D",
        ("initialization", "competitiveness", "main"),
        learned=True,
    ),
    MethodSpec(
        "BLISS-KMeans",
        "BLISS-KMeans",
        "learned-partition",
        "exact-scan",
        5,
        "#c51b7d",
        "d",
        (),  # DASFAA rerun: initialization control dropped
        learned=True,
    ),
    MethodSpec(
        "NeuralLSH",
        "Neural LSH†",
        "learned-partition",
        "exact-scan",
        6,
        "#7570b3",
        "v",
        ("competitiveness", "main"),
        learned=True,
    ),
    MethodSpec(
        "LIRA",
        "LIRA",
        "learned-local-index",
        "local-index",
        7,
        "#66a61e",
        "P",
        ("competitiveness", "main"),
        learned=True,
    ),
    MethodSpec(
        "LIVF",
        "L-IVF (exact)",
        "livf",
        "exact-scan",
        8,
        "#1f78b4",
        "*",
        ("competitiveness", "main", "proposed", "livfpq-ablation"),
        learned=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ",
        "L-IVF",
        "livfpq",
        "pq-cascade",
        9,
        "#e6550d",
        "P",
        ("competitiveness", "main", "proposed", "livfpq-ablation"),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-CodesOnly",
        "LIVF+PQ-CodesOnly",
        "livfpq",
        "pq-cascade-codes-only",
        10,
        "#f28e2b",
        "v",
        ("competitiveness", "main", "proposed"),
        learned=True,
        compressed=True,
        exact_rerank=False,
        default_seed_count=3,
        requires_full_vectors=False,
    ),
    MethodSpec(
        "LIVF+PQ-NoMultiAssign",
        "L-IVF w/o copies",
        "livfpq",
        "pq-cascade-single-assignment",
        20,
        "#9ecae1",
        "s",
        ("livfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-FixedProbe",
        "L-IVF w/o adaptive probes",
        "livfpq",
        "pq-cascade-fixed-probe",
        21,
        "#6baed6",
        "D",
        ("livfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-NoCascade",
        "L-IVF w/o cascade",
        "livfpq",
        "pq-full-adc",
        22,
        "#fdae6b",
        "^",
        ("livfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-StandardCodes",
        "L-IVF w/o planned codes",
        "livfpq",
        "pq-cascade-standard-codes",
        23,
        "#fd8d3c",
        "h",
        ("livfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    # Reviewer add-on (run after the main campaign, own experiments root). Their roles keep them
    # out of the frozen main matrix: run_plan.json and its validator are unchanged.
    MethodSpec(
        "LIVF+PQ-RandomReplicate",
        "copies: random",
        "livfpq",
        "pq-cascade-random-replication",
        24,
        "#bcbddc",
        "p",
        ("addon-replication",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-LoadAwareReplicate",
        "copies: load-aware",
        "livfpq",
        "pq-cascade-load-aware-replication",
        25,
        "#807dba",
        "H",
        ("addon-replication",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-GeoSpillReplicate",
        "copies: geometric (L-IVF + geo. spill)",
        "livfpq",
        "pq-cascade-geometric-spill",
        26,
        "#54278f",
        "d",
        ("addon-replication",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-GeoEntropyProbe",
        "probe signal: geometric",
        "livfpq",
        "pq-cascade-geometric-entropy-probe",
        27,
        "#3f007d",
        "v",
        ("addon-signal",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-SoftmaxCE",
        "loss: softmax CE",
        "livfpq",
        "pq-cascade-softmax-ce-router",
        28,
        "#9e9ac8",
        "P",
        ("addon-loss",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-Epochs60",
        "L-IVF, 60 epochs",
        "livfpq",
        "pq-cascade-epochs60",
        29,
        "#9e9ac8",
        "P",
        ("addon-loss",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-Hidden1024",
        "L-IVF, 1024 hidden units",
        "livfpq",
        "pq-cascade-hidden1024",
        31,
        "#9e9ac8",
        "P",
        ("addon-loss",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-CappedLists",
        "L-IVF, capped lists",
        "livfpq",
        "pq-cascade-capped-lists",
        32,
        "#2171b5",
        "h",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-RankProbe",
        "L-IVF, rank-allocated probes",
        "livfpq",
        "pq-cascade-rank-probe",
        33,
        "#6baed6",
        "^",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-RankProbeA1",
        "L-IVF, rank-allocated probes (alpha 1)",
        "livfpq",
        "pq-cascade-rank-probe-alpha1",
        34,
        "#08519c",
        "^",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-NoCopiesSameLists",
        "L-IVF w/o copies (same lists)",
        "livfpq",
        "pq-cascade-no-copies-same-lists",
        35,
        "#9ecae1",
        "s",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-Repaired",
        "L-IVF, repaired",
        "livfpq",
        "pq-cascade-repaired",
        36,
        "#238b45",
        "*",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ",
        "Geometric recipe",
        "livfpq",
        "pq-cascade-geometric-recipe",
        37,
        "#74c476",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ-C0",
        "Geometric recipe, no copies",
        "livfpq",
        "pq-cascade-geometric-recipe-c0",
        38,
        "#a1d99b",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ-C10",
        "Geometric recipe, 10% copied",
        "livfpq",
        "pq-cascade-geometric-recipe-c10",
        39,
        "#a1d99b",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ-C25",
        "Geometric recipe, 25% copied",
        "livfpq",
        "pq-cascade-geometric-recipe-c25",
        40,
        "#a1d99b",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ-C50",
        "Geometric recipe, 50% copied",
        "livfpq",
        "pq-cascade-geometric-recipe-c50",
        41,
        "#a1d99b",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "GeoRecipe+PQ-NoCascade",
        "Geometric recipe w/o cascade",
        "livfpq",
        "pq-geometric-recipe-no-cascade",
        42,
        "#00441b",
        "D",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "Factorial-KMeansLists-MLP",
        "k-means lists, MLP routing",
        "livfpq",
        "pq-cascade-factorial-kmeans-mlp",
        43,
        "#1b7837",
        "P",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "Factorial-LearnedLists-Centroid",
        "learned lists, centroid routing",
        "livfpq",
        "pq-cascade-factorial-learned-centroid",
        44,
        "#762a83",
        "X",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "Factorial-LearnedLists-MLP",
        "learned lists, MLP routing",
        "livfpq",
        "pq-cascade-factorial-learned-mlp",
        45,
        "#9970ab",
        "o",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-Tau050",
        "L-IVF, tau 0.5",
        "livfpq",
        "pq-cascade-tau050",
        46,
        "#c6dbef",
        "v",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-Tau090",
        "L-IVF, tau 0.9",
        "livfpq",
        "pq-cascade-tau090",
        47,
        "#c6dbef",
        "v",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-R2",
        "L-IVF, at most 2 lists",
        "livfpq",
        "pq-cascade-r2",
        48,
        "#c6dbef",
        "<",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LIVF+PQ-R4",
        "L-IVF, at most 4 lists",
        "livfpq",
        "pq-cascade-r4",
        49,
        "#c6dbef",
        "<",
        ("addon-v2",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "IVFPQFS+R",
        "IVF-PQ FastScan+R",
        "classical-ivf",
        "fastscan-rerank",
        50,
        "#bf812d",
        "P",
        ("addon-v2",),
        compressed=True,
        exact_rerank=True,
    ),
    MethodSpec(
        "MRPT",
        "MRPT",
        "tree",
        "tree-vote-exact",
        30,
        "#666666",
        "<",
        ("addon-baseline",),
    ),
    MethodSpec(
        "ScaNN",
        "ScaNN",
        "classical-ivf",
        "tree-ah-reorder",
        55,
        "#8c6d31",
        "h",
        ("addon-v2",),
        compressed=True,
        exact_rerank=True,
    ),
)


# ---------------------------------------------------------------------------------------------------------
# Final run ids: the grid cells, single changes at the L-IVF and recipe corners, index-size replications.
# ---------------------------------------------------------------------------------------------------------
_GRID_WORDS = {
    "K": "k-means lists", "L": "learned lists",
    "none": "no copies", "near": "nearest-list copies", "conf": "low-confidence copies",
    "cent": "centroid routing", "mlp": "MLP routing",
    "fix": "fixed count", "adapt": "adaptive count",
}
FINAL_INDEX_SIZES = (512, 2048)
GRID_L_IVF_CELL = ("L", "conf", "mlp", "adapt")  # = LIVF+PQ, not a grid id
GRID_TRAINING_CELL = "Grid-K-conf-mlp-adapt"  # trains the frozen-lists router


def grid_cell_ids() -> tuple[str, ...]:
    return tuple(
        f"Grid-{p}-{c}-{r}-{n}"
        for p in ("K", "L") for c in ("none", "near", "conf") for r in ("cent", "mlp") for n in ("fix", "adapt")
        if (p, c, r, n) != GRID_L_IVF_CELL
    )


def grid_display_name(cell: str) -> str:
    if cell == "Grid-K-near-cent-fix":
        return "Geometric recipe"
    _, p, c, r, n = cell.split("-")
    return "Grid: " + ", ".join(_GRID_WORDS[x] for x in (p, c, r, n))


def grid_uses_frozen_router(cell: str) -> bool:
    """k-means cells that use a router (MLP routing or low-confidence copies) run on the frozen-lists router."""
    _, p, c, r, _n = cell.split("-")
    return p == "K" and not (r == "cent" and c != "conf")


FINAL_SINGLE_CHANGES_L_IVF = (  # (id, display name per figure G, trains its own router)
    ("LIVF+PQ-SoftmaxCE", "L-IVF, softmax CE", True),
    ("LIVF+PQ-Epochs60", "L-IVF, 60 epochs", True),
    ("LIVF+PQ-Capped", "L-IVF, capped lists", False),
    ("LIVF+PQ-AsTrained", "L-IVF, lists as trained", False),
    ("LIVF+PQ-RandomCopies", "L-IVF, random copies", False),
    ("LIVF+PQ-DistEntropy", "L-IVF, geometric probe signal", False),
    ("LIVF+PQ-RankAlloc050", "L-IVF, rank-allocated probes", False),
    ("LIVF+PQ-Tau050", "L-IVF, tau 0.5", False),
    ("LIVF+PQ-Tau090", "L-IVF, tau 0.9", False),
    ("LIVF+PQ-NoCascade", "L-IVF w/o cascade", False),
)
FINAL_SINGLE_CHANGES_RECIPE = (
    ("Recipe-NoCascade", "Geometric recipe w/o cascade"),
    ("Recipe-RandomCopies", "Geometric recipe, random copies"),
    ("Recipe-C10", "Geometric recipe, 10% copies"),
    ("Recipe-C25", "Geometric recipe, 25% copies"),
    ("Recipe-C50", "Geometric recipe, 50% copies"),
)
FINAL_ADDON_ID = {  # final id -> the add-on 2 id whose implementation it reuses unchanged
    "LIVF+PQ-Capped": "LIVF+PQ-CappedLists", "LIVF+PQ-RandomCopies": "LIVF+PQ-RandomReplicate",
    "LIVF+PQ-DistEntropy": "LIVF+PQ-GeoEntropyProbe", "LIVF+PQ-RankAlloc050": "LIVF+PQ-RankProbe",
    "Recipe-NoCascade": "GeoRecipe+PQ-NoCascade", "Recipe-C10": "GeoRecipe+PQ-C10",
    "Recipe-C25": "GeoRecipe+PQ-C25", "Recipe-C50": "GeoRecipe+PQ-C50",
    "Grid-K-near-cent-fix": "GeoRecipe+PQ", "Grid-K-none-cent-fix": "GeoRecipe+PQ-C0",
    "Grid-K-near-mlp-fix": "Factorial-KMeansLists-MLP",
    "Grid-L-near-cent-fix": "Factorial-LearnedLists-Centroid", "Grid-L-near-mlp-fix": "Factorial-LearnedLists-MLP",
    "Grid-L-conf-mlp-fix": "LIVF+PQ-FixedProbe", "Grid-L-near-mlp-adapt": "LIVF+PQ-GeoSpillReplicate",
    "Grid-L-none-mlp-adapt": "LIVF+PQ-NoCopiesSameLists",
}


def _final_specs() -> tuple[MethodSpec, ...]:
    out = []
    order = 100
    for cell in grid_cell_ids():
        out.append(MethodSpec(cell, grid_display_name(cell), "grid", "pq-cascade-grid", order, "#7f7f7f", "o",
                              ("final",), learned=("-L-" in cell or cell == GRID_TRAINING_CELL), compressed=True,
                              exact_rerank=True, default_seed_count=3))
        order += 1
    for mid, name, _trains in FINAL_SINGLE_CHANGES_L_IVF:
        if mid not in {s_.method_id for s_ in _SPECS}:
            out.append(MethodSpec(mid, name, "livfpq", "pq-cascade-single-change", order, "#c6dbef", "v",
                                  ("final",), learned=True, compressed=True, exact_rerank=True, default_seed_count=3))
            order += 1
    for mid, name in FINAL_SINGLE_CHANGES_RECIPE:
        out.append(MethodSpec(mid, name, "recipe", "pq-cascade-recipe-change", order, "#a1d99b", "s",
                              ("final",), compressed=True, exact_rerank=True, default_seed_count=3))
        order += 1
    for size in FINAL_INDEX_SIZES:
        out.append(MethodSpec(f"LIVF+PQ-L{size}", f"L-IVF, {size} lists", "index-size", "pq-cascade-size", order,
                              "#bdbdbd", "^", ("final",), learned=True, compressed=True, exact_rerank=True,
                              default_seed_count=3))
        order += 1
        out.append(MethodSpec(f"Recipe-L{size}", f"Geometric recipe, {size} lists", "index-size",
                              "pq-cascade-size", order, "#bdbdbd", "s", ("final",), compressed=True,
                              exact_rerank=True, default_seed_count=3))
        order += 1
    out.append(MethodSpec("ScaNN-NoSOAR", "ScaNN without SOAR", "classical-ivf", "tree-ah-reorder-nosoar", order,
                          "#c9a227", "h", ("final",), compressed=True, exact_rerank=True))
    return tuple(out)


_SPECS = _SPECS + _final_specs()


METHODS: dict[str, MethodSpec] = {spec.method_id: spec for spec in _SPECS}

_ALIASES = {
    "NEURAL_LSH": "NeuralLSH",
    "NEURAL-LSH": "NeuralLSH",
    "BLISS_KMEANS": "BLISS-KMeans",
    "IVFPQ_R": "IVFPQ+R",
    "LIVFPQ_CODESONLY": "LIVF+PQ-CodesOnly",
    "LIVFPQ-CODES-ONLY": "LIVF+PQ-CodesOnly",
    "LIVFPQ": "LIVF+PQ",
    "LIVFPQ_NOMULTIASSIGN": "LIVF+PQ-NoMultiAssign",
    "LIVFPQ-NO-MULTI-ASSIGN": "LIVF+PQ-NoMultiAssign",
    "LIVFPQ_FIXEDPROBE": "LIVF+PQ-FixedProbe",
    "LIVFPQ-FIXED-PROBE": "LIVF+PQ-FixedProbe",
    "LIVFPQ_NOCASCADE": "LIVF+PQ-NoCascade",
    "LIVFPQ-NO-CASCADE": "LIVF+PQ-NoCascade",
    "LIVFPQ_STANDARDCODES": "LIVF+PQ-StandardCodes",
    "LIVFPQ-STANDARD-CODES": "LIVF+PQ-StandardCodes",
    "LIVFPQ_RANDOMREPLICATE": "LIVF+PQ-RandomReplicate",
    "LIVFPQ-RANDOM-REPLICATE": "LIVF+PQ-RandomReplicate",
    "LIVFPQ_LOADAWAREREPLICATE": "LIVF+PQ-LoadAwareReplicate",
    "LIVFPQ-LOAD-AWARE-REPLICATE": "LIVF+PQ-LoadAwareReplicate",
    "LIVFPQ_GEOSPILLREPLICATE": "LIVF+PQ-GeoSpillReplicate",
    "LIVFPQ-GEO-SPILL-REPLICATE": "LIVF+PQ-GeoSpillReplicate",
    "LIVFPQ_GEOENTROPYPROBE": "LIVF+PQ-GeoEntropyProbe",
    "LIVFPQ-GEO-ENTROPY-PROBE": "LIVF+PQ-GeoEntropyProbe",
    "LIVFPQ_CAPPEDLISTS": "LIVF+PQ-CappedLists",
    "LIVFPQ-CAPPED-LISTS": "LIVF+PQ-CappedLists",
    "LIVFPQ_RANKPROBE": "LIVF+PQ-RankProbe",
    "LIVFPQ-RANK-PROBE": "LIVF+PQ-RankProbe",
    "LIVFPQ_RANKPROBEA1": "LIVF+PQ-RankProbeA1",
    "LIVFPQ-RANK-PROBE-A1": "LIVF+PQ-RankProbeA1",
    "LIVFPQ_NOCOPIESSAMELISTS": "LIVF+PQ-NoCopiesSameLists",
    "LIVFPQ-NO-COPIES-SAME-LISTS": "LIVF+PQ-NoCopiesSameLists",
    "LIVFPQ_REPAIRED": "LIVF+PQ-Repaired",
    "GEORECIPE_PQ": "GeoRecipe+PQ",
    "GEO-RECIPE+PQ": "GeoRecipe+PQ",
    "LIVFPQ_SOFTMAXCE": "LIVF+PQ-SoftmaxCE",
    "LIVFPQ-SOFTMAX-CE": "LIVF+PQ-SoftmaxCE",
    "LIVFPQ-EPOCHS60": "LIVF+PQ-Epochs60",
    "LIVFPQ-HIDDEN1024": "LIVF+PQ-Hidden1024",
}


def canonical_method_id(value: str) -> str:
    token = value.strip()
    if token in METHODS:
        return token
    folded = token.upper()
    for method_id in METHODS:
        if method_id.upper() == folded:
            return method_id
    if folded in _ALIASES:
        return _ALIASES[folded]
    raise ValueError(f"Unknown method: {value}")


def method_ids(role: str) -> tuple[str, ...]:
    return tuple(
        spec.method_id
        for spec in sorted(_SPECS, key=lambda item: item.order)
        if role in spec.roles
    )


def method_sort_key(value: str) -> tuple[int, str]:
    try:
        method_id = canonical_method_id(value)
    except ValueError:
        return 10_000, value
    return METHODS[method_id].order, method_id


def decorate_method_row(row: dict[str, object], requested_method: str | None = None) -> dict[str, object]:
    """Attach stable identity fields to an emitted result row."""

    method_id = canonical_method_id(str(row.get("method") or requested_method or ""))
    spec = METHODS[method_id]
    out = dict(row)
    out["method"] = method_id  # backward-compatible canonical column
    out["method_id"] = method_id
    out["method_display"] = spec.display_name
    out["method_family"] = spec.family
    out["serving_mode"] = spec.serving_mode
    emitted_requires_vectors = out.get("requires_full_vectors")
    if emitted_requires_vectors is not None and bool(emitted_requires_vectors) != spec.requires_full_vectors:
        raise ValueError(
            f"{method_id} emitted requires_full_vectors={emitted_requires_vectors!r}; "
            f"registry requires {spec.requires_full_vectors!r}"
        )
    out["requires_full_vectors"] = spec.requires_full_vectors
    if requested_method is not None:
        out["requested_method"] = requested_method
    return out


INITIALIZATION_METHODS = method_ids("initialization")
COMPETITIVENESS_METHODS = method_ids("competitiveness")
MAIN_METHODS = method_ids("main")
LIVFPQ_ABLATION_METHODS = method_ids("livfpq-ablation")
LIVFPQ_ABLATION_VARIANTS = tuple(
    method_id for method_id in LIVFPQ_ABLATION_METHODS if method_id not in {"LIVF", "LIVF+PQ"}
)
CLASSICAL_METHODS = tuple(
    method_id for method_id in COMPETITIVENESS_METHODS if not METHODS[method_id].learned
)
LEARNED_BASELINES = tuple(
    method_id
    for method_id in COMPETITIVENESS_METHODS
    if METHODS[method_id].learned and "proposed" not in METHODS[method_id].roles
)
MULTISEED_LEARNED_CONTROLS = tuple(
    method_id for method_id in LEARNED_BASELINES if method_id == "BLISS"
)
EXPENSIVE_LEARNED_CONTROLS = tuple(
    method_id for method_id in LEARNED_BASELINES if method_id in {"LIRA", "NeuralLSH"}
)
PROPOSED_METHODS = method_ids("proposed")
ADDON_REPLICATION_CONTROLS = method_ids("addon-replication")
ADDON_BASELINES = method_ids("addon-baseline")
ADDON_SIGNAL_CONTROLS = method_ids("addon-signal")
ADDON_V2_CONTROLS = method_ids("addon-v2")
ADDON_LOSS_VARIANTS = method_ids("addon-loss")
# The add-on's ablation set: the existing replication/probing ablations plus the two
# budget-matched replication controls, all against the same LIVF+PQ checkpoint.
ADDON_ABLATION_METHODS = (
    "LIVF+PQ-NoMultiAssign",
    "LIVF+PQ-FixedProbe",
    "LIVF+PQ-NoCascade",
    *ADDON_REPLICATION_CONTROLS,
    *ADDON_SIGNAL_CONTROLS,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the canonical LIVF method registry.")
    parser.add_argument(
        "--group",
        choices=(
            "initialization",
            "competitiveness",
            "main",
            "livfpq-ablation",
            "livfpq-ablation-variants",
            "classical",
            "learned",
            "learned-multiseed",
            "learned-expensive",
            "proposed",
            "addon-replication",
            "addon-baselines",
            "addon-ablations",
            "addon-loss",
        ),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    groups = {
        "initialization": INITIALIZATION_METHODS,
        "competitiveness": COMPETITIVENESS_METHODS,
        "main": MAIN_METHODS,
        "livfpq-ablation": LIVFPQ_ABLATION_METHODS,
        "livfpq-ablation-variants": LIVFPQ_ABLATION_VARIANTS,
        "classical": CLASSICAL_METHODS,
        "learned": LEARNED_BASELINES,
        "learned-multiseed": MULTISEED_LEARNED_CONTROLS,
        "learned-expensive": EXPENSIVE_LEARNED_CONTROLS,
        "proposed": PROPOSED_METHODS,
        "addon-replication": ADDON_REPLICATION_CONTROLS,
        "addon-baselines": ADDON_BASELINES,
        "addon-ablations": ADDON_ABLATION_METHODS,
        "addon-loss": ADDON_LOSS_VARIANTS,
    }
    if args.group:
        payload: object = list(groups[args.group])
    else:
        payload = [spec.to_dict() for spec in sorted(_SPECS, key=lambda item: item.order)]
    if args.json:
        print(json.dumps(payload, indent=2))
    elif isinstance(payload, list) and payload and isinstance(payload[0], str):
        print(",".join(payload))
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
