from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def paper_exports_root(repo_root: Path) -> Path:
    return ensure_dir(repo_root / "paper_exports")


def experiments_root(repo_root: Path) -> Path:
    return ensure_dir(repo_root / "experiments")


def new_experiment_dir(root: Path, dataset: str, method: str, *, seed: int | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    token = method.lower().replace("+", "p").replace("-", "_")
    if seed is not None:
        token = f"{token}_seed{int(seed)}"
    path = root / dataset / f"{stamp}_{token}"
    return ensure_dir(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    ensure_dir(path.parent)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(str(key))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            if rows:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def write_per_query_recall(exp_dir: Path, operating_point_id: str, recalls) -> Path:
    """Per-query recall@10 of one operating point, in test-query order: operating_points/<id>/per_query_recall.npy."""
    import numpy as np

    out = ensure_dir(Path(exp_dir) / "operating_points" / str(operating_point_id)) / "per_query_recall.npy"
    np.save(out, np.asarray(recalls, dtype=np.float32))
    return out
