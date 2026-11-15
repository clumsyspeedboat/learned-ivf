from __future__ import annotations

import importlib
import os
import platform
import sys

PKGS = ["numpy", "scipy", "faiss", "tensorflow", "torch", "sklearn", "numba", "h5py",
        "threadpoolctl", "kahip", "mrpt", "pybind11"]


def main() -> int:
    print(f"python {platform.python_version()}")
    bad = 0
    for name in PKGS:
        try:
            mod = importlib.import_module(name)
            print(f"{name} {getattr(mod, '__version__', 'unknown')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name} IMPORT FAILED: {exc}")
            bad += 1
    print(f"nproc {os.cpu_count()}")
    try:
        with open("/proc/meminfo") as fh:
            kb = int(fh.readline().split()[1])
        print(f"ram_gb {kb / 1024 / 1024:.0f}")
    except Exception:  # noqa: BLE001
        print("ram_gb unknown")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
