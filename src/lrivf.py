from __future__ import annotations

from dataclasses import dataclass, replace

from methods.router_family import RouterConfig, RouterFamily, make_router_method


@dataclass(frozen=True)
class LRIVFConfig:
    seed: int = 0
    confidence_threshold: float = 0.75
    max_assignments: int = 3
    m_base: int = 5
    m_max: int = 20
    entropy_scale: float = 10.0
    reassign_interval: int = 5


@dataclass(frozen=True)
class LRIVFPQConfig(LRIVFConfig):
    pq_m: int | None = None
    pq_bits: int | None = None
    codes_only: bool = False


def _base_router_config(
    dataset: str,
    *,
    method: str,
    config: LRIVFConfig | LRIVFPQConfig,
) -> RouterConfig:
    base = make_router_method(method, dataset, seed=config.seed).cfg
    overrides: dict[str, object] = {}
    if isinstance(config, LRIVFPQConfig) and config.pq_m is not None:
        overrides["pq_m"] = int(config.pq_m)
    if isinstance(config, LRIVFPQConfig) and config.pq_bits is not None:
        overrides["pq_bits"] = int(config.pq_bits)
    return replace(
        base,
        method=method,
        pq_enabled=method.startswith("LRIVF+PQ"),
        assignment_strategy="confidence_threshold",
        assignment_threshold=float(config.confidence_threshold),
        max_assignments=int(config.max_assignments),
        probing_strategy="entropy_adaptive",
        m_base=int(config.m_base),
        m_max=int(config.m_max),
        entropy_scale=float(config.entropy_scale),
        reassign_interval=int(config.reassign_interval),
        seed=int(config.seed),
        **overrides,
    )


def make_lrivf(dataset: str, *, config: LRIVFConfig | None = None) -> RouterFamily:
    resolved = config or LRIVFConfig()
    if isinstance(resolved, LRIVFPQConfig):
        raise TypeError("LRIVFPQConfig belongs to make_lrivfpq(), not make_lrivf().")
    return RouterFamily(_base_router_config(dataset, method="LRIVF", config=resolved))


def make_lrivfpq(dataset: str, *, config: LRIVFPQConfig | None = None) -> RouterFamily:
    resolved = config or LRIVFPQConfig()
    method = "LRIVF+PQ-CodesOnly" if resolved.codes_only else "LRIVF+PQ"
    return RouterFamily(_base_router_config(dataset, method=method, config=resolved))


__all__ = ["LRIVFConfig", "LRIVFPQConfig", "make_lrivf", "make_lrivfpq"]
