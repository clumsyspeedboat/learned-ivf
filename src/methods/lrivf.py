from __future__ import annotations

from pathlib import Path

from methods.router_family import RouterFamily, make_router_method


class _LRIVFVariant:
    def __init__(self, method: str, dataset: str, *, seed: int = 0) -> None:
        self._impl: RouterFamily = make_router_method(method, dataset, seed=seed)
        self.name = self._impl.cfg.method

    def run_competitiveness(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> dict[str, object]:
        return self._impl.run_competitiveness(
            data_root=data_root,
            exp_dir=exp_dir,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )

    def run_competitiveness_sweep(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        operating_points: list[dict[str, object]],
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> list[dict[str, object]]:
        return self._impl.run_competitiveness_sweep(
            data_root=data_root,
            exp_dir=exp_dir,
            operating_points=operating_points,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )


class LRIVF:
    def __init__(self, dataset: str, *, seed: int = 0) -> None:
        self._variant = _LRIVFVariant("LRIVF", dataset, seed=seed)
        self.name = self._variant.name

    def run_competitiveness(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> dict[str, object]:
        return self._variant.run_competitiveness(
            data_root=data_root,
            exp_dir=exp_dir,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )

    def run_competitiveness_sweep(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        operating_points: list[dict[str, object]],
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> list[dict[str, object]]:
        return self._variant.run_competitiveness_sweep(
            data_root=data_root,
            exp_dir=exp_dir,
            operating_points=operating_points,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )


class LRIVFPQ:
    """Memory-aware, multi-stage learned-IVF method."""

    def __init__(self, dataset: str, *, seed: int = 0) -> None:
        self._variant = _LRIVFVariant("LRIVF+PQ", dataset, seed=seed)
        self.name = self._variant.name

    def run_competitiveness(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> dict[str, object]:
        return self._variant.run_competitiveness(
            data_root=data_root,
            exp_dir=exp_dir,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )

    def run_competitiveness_sweep(
        self,
        *,
        data_root: Path,
        exp_dir: Path,
        operating_points: list[dict[str, object]],
        force_prepare: bool = False,
        router_checkpoint_dir: Path | None = None,
    ) -> list[dict[str, object]]:
        """Serve the sweep, optionally reusing a completed router/index cell.

        ``LRIVF+PQ-CodesOnly`` shares the full LRIVF+PQ cell so that only the
        terminal scoring stage differs; the checkpoint must therefore reach the
        variant rather than being rejected by this wrapper.
        """

        return self._variant.run_competitiveness_sweep(
            data_root=data_root,
            exp_dir=exp_dir,
            operating_points=operating_points,
            force_prepare=force_prepare,
            router_checkpoint_dir=router_checkpoint_dir,
        )


class LRIVFPQCodesOnly(LRIVFPQ):
    """Packed-PQ terminal ranking without a raw-vector serving dependency."""

    def __init__(self, dataset: str, *, seed: int = 0) -> None:
        self._variant = _LRIVFVariant("LRIVF+PQ-CodesOnly", dataset, seed=seed)
        self.name = self._variant.name


def make_lrivf_ablation(method: str, dataset: str, *, seed: int = 0) -> _LRIVFVariant:
    return _LRIVFVariant(method, dataset, seed=seed)
