"""Perfect-router bound on the final lists (seed 0), with the repository's `report/oracle_bound.py`.

Same code and preset as `make final-report` would use, except that the rows come from the paper snapshot
(runs/final/exports/rows.csv does not exist until the campaign ends). Read-only on the campaign; writes
data/oracle_bound.csv and data/oracle_bound.md. Also reports the recipe's lists without copies? No: the three
partitions are the preset's own (L-IVF lists with copies, k-means lists without copies, recipe lists).
"""
import copy
import sys
from pathlib import Path

from paths import BASE, CODE, DATA, RES, RUNS  # noqa: E402,F401
import oracle_bound as ob  # noqa: E402

cfg = copy.deepcopy(ob.PRESETS["final"])
cfg["rows"] = {"final": str(RES / "data" / "final" / "exports" / "rows.csv")}  # absolute path: repo / abs == abs
ob.PRESETS["paper"] = cfg
ob.run("paper", repo=BASE, seed=0, out_dir=RES / "data", verbose=True)
