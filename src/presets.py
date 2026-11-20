from __future__ import annotations

from dataclasses import asdict, dataclass

from method_registry import (
    LIVFPQ_ABLATION_METHODS,
    COMPETITIVENESS_METHODS,
    INITIALIZATION_METHODS,
    METHODS,
)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    ann_bench_name: str
    metric: str
    dim: int
    indexed_size: int
    query_count: int
    eval_queries: int
    partitions: int
    normalize: bool

    @property
    def hdf5_filename(self) -> str:
        return f"{self.ann_bench_name}.hdf5"

    @property
    def public_url(self) -> str:
        return f"https://ann-benchmarks.com/{self.hdf5_filename}"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DATASETS: dict[str, DatasetSpec] = {
    "glove": DatasetSpec(
        key="glove",
        ann_bench_name="glove-100-angular",
        metric="cosine",
        dim=100,
        indexed_size=1_183_514,
        query_count=10_000,
        eval_queries=10_000,  # final run: all official queries (2,000 validation / 8,000 test); the development campaigns used 1,000
        partitions=1_024,
        normalize=False,
    ),
    "sift": DatasetSpec(
        key="sift",
        ann_bench_name="sift-128-euclidean",
        metric="l2",
        dim=128,
        indexed_size=1_000_000,
        query_count=10_000,
        eval_queries=10_000,
        partitions=1_024,
        normalize=False,
    ),
    "gist": DatasetSpec(
        key="gist",
        ann_bench_name="gist-960-euclidean",
        metric="l2",
        dim=960,
        indexed_size=1_000_000,
        query_count=1_000,
        eval_queries=1_000,
        partitions=1_024,
        normalize=False,
    ),
    "deep1m": DatasetSpec(
        key="deep1m",
        ann_bench_name="deep-image-96-angular",
        metric="cosine",
        dim=96,
        indexed_size=9_990_000,
        query_count=10_000,
        eval_queries=10_000,
        partitions=4_096,
        normalize=True,
    ),
    "sift10k": DatasetSpec(  # derived from sift exactly as glove10k is derived from glove
        key="sift10k",
        ann_bench_name="sift-128-euclidean",
        metric="l2",
        dim=128,
        indexed_size=10_000,
        query_count=500,
        eval_queries=500,
        partitions=64,
        normalize=False,
    ),
    "glove10k": DatasetSpec(
        key="glove10k",
        ann_bench_name="glove-100-angular",
        metric="cosine",
        dim=100,
        indexed_size=10_000,
        query_count=500,
        eval_queries=500,
        partitions=64,
        normalize=False,
    ),
}

PAPER_DATASETS = ("glove", "sift", "gist", "deep1m")
SMOKE_DATASETS = ("glove10k",)
# Small corpora derived from a paper corpus (first 10,000 vectors, 500 random queries).
SMALL_CORPORA = {"glove10k": "glove", "sift10k": "sift"}

INITIALIZATION_PROBES = (5, 10, 20, 40)

# Compatibility groups derived from the one canonical method registry. New
# code should prefer the registry's role groups directly.
UNCOMPRESSED_METHODS = tuple(
    method_id for method_id in COMPETITIVENESS_METHODS if not METHODS[method_id].compressed
)
COMPRESSED_METHODS = tuple(
    method_id for method_id in COMPETITIVENESS_METHODS if METHODS[method_id].compressed
)
ABLATION_METHODS = LIVFPQ_ABLATION_METHODS

INITIALIZATION_METRICS = ("Recall@10", "avg_computations", "train_s")
COMPETITIVENESS_METRICS = (
    "Recall@10",
    "avg_computations",
    "QPS",
    "index_overhead_mb",
    "query_mem_delta_mb",
    "serving_footprint_mb",
)
ABLATION_METRICS = ("Recall@10", "avg_computations", "index_overhead_mb", "query_mem_delta_mb")
LOAD_BALANCE_METHODS = ("BLISS", "LIRA", "LIVF", "LIVF+PQ")
PORTED_METHODS = tuple(METHODS)
