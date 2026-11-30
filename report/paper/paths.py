"""Where the result scripts read and write.

Defaults: the campaigns in this repository's runs/, the datasets in data/, and the results in runs/results/.
LIVF_BASE points at another checkout that holds runs/ and data/; LIVF_RESULTS moves the output.
"""
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LIVF_BASE", CODE)).resolve()
RUNS = BASE / "runs"
DATA = BASE / "data"
RES = Path(os.environ.get("LIVF_RESULTS", RUNS / "results")).resolve()
for _p in (CODE, CODE / "src", CODE / "report"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
