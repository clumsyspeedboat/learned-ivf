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
        "LRIVF",
        "LR-IVF (exact)",
        "lrivf",
        "exact-scan",
        8,
        "#1f78b4",
        "*",
        ("competitiveness", "main", "proposed", "lrivfpq-ablation"),
        learned=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LRIVF+PQ",
        "LR-IVF",
        "lrivfpq",
        "pq-cascade",
        9,
        "#e6550d",
        "P",
        ("competitiveness", "main", "proposed", "lrivfpq-ablation"),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LRIVF+PQ-CodesOnly",
        "LRIVF+PQ-CodesOnly",
        "lrivfpq",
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
        "LRIVF+PQ-NoMultiAssign",
        "LR-IVF w/o copies",
        "lrivfpq",
        "pq-cascade-single-assignment",
        20,
        "#9ecae1",
        "s",
        ("lrivfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LRIVF+PQ-FixedProbe",
        "LR-IVF w/o adaptive probes",
        "lrivfpq",
        "pq-cascade-fixed-probe",
        21,
        "#6baed6",
        "D",
        ("lrivfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LRIVF+PQ-NoCascade",
        "LR-IVF w/o cascade",
        "lrivfpq",
        "pq-full-adc",
        22,
        "#fdae6b",
        "^",
        ("lrivfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    MethodSpec(
        "LRIVF+PQ-StandardCodes",
        "LR-IVF w/o planned codes",
        "lrivfpq",
        "pq-cascade-standard-codes",
        23,
        "#fd8d3c",
        "h",
        ("lrivfpq-ablation",),
        learned=True,
        compressed=True,
        exact_rerank=True,
        default_seed_count=3,
    ),
    # Reviewer add-on (run after the main campaign, own experiments root). Their roles keep them
    # out of the frozen main matrix: run_plan.json and its validator are unchanged.
    MethodSpec(
        "LRIVF+PQ-RandomReplicate",
        "copies: random",
        "lrivfpq",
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
        "LRIVF+PQ-LoadAwareReplicate",
        "copies: load-aware",
        "lrivfpq",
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
        "LRIVF+PQ-GeoSpillReplicate",
        "copies: geometric (LR-IVF + geo. spill)",
        "lrivfpq",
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
        "LRIVF+PQ-GeoEntropyProbe",
        "probe signal: geometric",
        "lrivfpq",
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
        "LRIVF+PQ-SoftmaxCE",
        "loss: softmax CE",
        "lrivfpq",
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
        "LRIVF+PQ-Epochs60",
        "LR-IVF, 60 epochs",
        "lrivfpq",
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
        "LRIVF+PQ-Hidden1024",
        "LR-IVF, 1024 hidden units",
        "lrivfpq",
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
        "LRIVF+PQ-CappedLists",
        "LR-IVF, capped lists",
        "lrivfpq",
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
        "LRIVF+PQ-RankProbe",
        "LR-IVF, rank-allocated probes",
        "lrivfpq",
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
        "LRIVF+PQ-RankProbeA1",
        "LR-IVF, rank-allocated probes (alpha 1)",
        "lrivfpq",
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
        "LRIVF+PQ-NoCopiesSameLists",
        "LR-IVF w/o copies (same lists)",
        "lrivfpq",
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
        "LRIVF+PQ-Repaired",
        "LR-IVF, repaired",
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "lrivfpq",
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
        "LRIVF+PQ-Tau050",
        "LR-IVF, tau 0.5",
        "lrivfpq",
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
        "LRIVF+PQ-Tau090",
        "LR-IVF, tau 0.9",
        "lrivfpq",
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
        "LRIVF+PQ-R2",
        "LR-IVF, at most 2 lists",
        "lrivfpq",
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
        "LRIVF+PQ-R4",
        "LR-IVF, at most 4 lists",
        "lrivfpq",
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


METHODS: dict[str, MethodSpec] = {spec.method_id: spec for spec in _SPECS}

_ALIASES = {
    "NEURAL_LSH": "NeuralLSH",
    "NEURAL-LSH": "NeuralLSH",
    "BLISS_KMEANS": "BLISS-KMeans",
    "IVFPQ_R": "IVFPQ+R",
    "LRIVFPQ_CODESONLY": "LRIVF+PQ-CodesOnly",
    "LRIVFPQ-CODES-ONLY": "LRIVF+PQ-CodesOnly",
    "LRIVFPQ": "LRIVF+PQ",
    "LRIVFPQ_NOMULTIASSIGN": "LRIVF+PQ-NoMultiAssign",
    "LRIVFPQ-NO-MULTI-ASSIGN": "LRIVF+PQ-NoMultiAssign",
    "LRIVFPQ_FIXEDPROBE": "LRIVF+PQ-FixedProbe",
    "LRIVFPQ-FIXED-PROBE": "LRIVF+PQ-FixedProbe",
    "LRIVFPQ_NOCASCADE": "LRIVF+PQ-NoCascade",
    "LRIVFPQ-NO-CASCADE": "LRIVF+PQ-NoCascade",
    "LRIVFPQ_STANDARDCODES": "LRIVF+PQ-StandardCodes",
    "LRIVFPQ-STANDARD-CODES": "LRIVF+PQ-StandardCodes",
    "LRIVFPQ_RANDOMREPLICATE": "LRIVF+PQ-RandomReplicate",
    "LRIVFPQ-RANDOM-REPLICATE": "LRIVF+PQ-RandomReplicate",
    "LRIVFPQ_LOADAWAREREPLICATE": "LRIVF+PQ-LoadAwareReplicate",
    "LRIVFPQ-LOAD-AWARE-REPLICATE": "LRIVF+PQ-LoadAwareReplicate",
    "LRIVFPQ_GEOSPILLREPLICATE": "LRIVF+PQ-GeoSpillReplicate",
    "LRIVFPQ-GEO-SPILL-REPLICATE": "LRIVF+PQ-GeoSpillReplicate",
    "LRIVFPQ_GEOENTROPYPROBE": "LRIVF+PQ-GeoEntropyProbe",
    "LRIVFPQ-GEO-ENTROPY-PROBE": "LRIVF+PQ-GeoEntropyProbe",
    "LRIVFPQ_CAPPEDLISTS": "LRIVF+PQ-CappedLists",
    "LRIVFPQ-CAPPED-LISTS": "LRIVF+PQ-CappedLists",
    "LRIVFPQ_RANKPROBE": "LRIVF+PQ-RankProbe",
    "LRIVFPQ-RANK-PROBE": "LRIVF+PQ-RankProbe",
    "LRIVFPQ_RANKPROBEA1": "LRIVF+PQ-RankProbeA1",
    "LRIVFPQ-RANK-PROBE-A1": "LRIVF+PQ-RankProbeA1",
    "LRIVFPQ_NOCOPIESSAMELISTS": "LRIVF+PQ-NoCopiesSameLists",
    "LRIVFPQ-NO-COPIES-SAME-LISTS": "LRIVF+PQ-NoCopiesSameLists",
    "LRIVFPQ_REPAIRED": "LRIVF+PQ-Repaired",
    "GEORECIPE_PQ": "GeoRecipe+PQ",
    "GEO-RECIPE+PQ": "GeoRecipe+PQ",
    "LRIVFPQ_SOFTMAXCE": "LRIVF+PQ-SoftmaxCE",
    "LRIVFPQ-SOFTMAX-CE": "LRIVF+PQ-SoftmaxCE",
    "LRIVFPQ-EPOCHS60": "LRIVF+PQ-Epochs60",
    "LRIVFPQ-HIDDEN1024": "LRIVF+PQ-Hidden1024",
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
LRIVFPQ_ABLATION_METHODS = method_ids("lrivfpq-ablation")
LRIVFPQ_ABLATION_VARIANTS = tuple(
    method_id for method_id in LRIVFPQ_ABLATION_METHODS if method_id not in {"LRIVF", "LRIVF+PQ"}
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
# budget-matched replication controls, all against the same LRIVF+PQ checkpoint.
ADDON_ABLATION_METHODS = (
    "LRIVF+PQ-NoMultiAssign",
    "LRIVF+PQ-FixedProbe",
    "LRIVF+PQ-NoCascade",
    *ADDON_REPLICATION_CONTROLS,
    *ADDON_SIGNAL_CONTROLS,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the canonical LRIVF method registry.")
    parser.add_argument(
        "--group",
        choices=(
            "initialization",
            "competitiveness",
            "main",
            "lrivfpq-ablation",
            "lrivfpq-ablation-variants",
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
        "lrivfpq-ablation": LRIVFPQ_ABLATION_METHODS,
        "lrivfpq-ablation-variants": LRIVFPQ_ABLATION_VARIANTS,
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
