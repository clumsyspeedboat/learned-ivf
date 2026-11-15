# LRIVF

This repository is a reproducible research implementation of two related
learned IVF methods:

- **LRIVF:** learned list routing and selective multi-assignment with native
  exact candidate scoring. It is the smaller serialized index, but it
  exact-scores the complete gathered candidate union.
- **LRIVF+PQ:** the memory-aware, multi-stage descendant of LRIVF. It adds
  planner-selected packed PQ codes, prefix filtering, resumed ADC, and exact
  shortlist reranking. The additional compressed representation increases
  method-owned index bytes but reduces full-depth scoring work and raises
  throughput.

Through v1.0.0 this method was called `MLRIVF` in the code, the CLI, and
every run artifact, and was renamed to `LRIVF+PQ` only at export time. The
identifier is part of the content-addressed run contract, so the rename could
not happen without invalidating every completed cell; v2.0.0 makes it and
re-runs the campaign from scratch. Papers and artifacts produced before v2 use
the old name for the same method.

`MLRIVF` is not an alias for `LRIVF+PQ` and does not resolve. The name is
reserved for a different design.

C++ symbols, the native module, environment variables, and filenames use
`lrivfpq`, because a `+` is not legal in an identifier. Only the method ID,
which is never a symbol, carries it.

The repository includes classical and learned baselines, a C++ query backend,
the complete four-dataset experiment driver, strict provenance/resume checks,
and a manuscript-ready export pipeline.

## Why this design

Classical IVF makes one hard write-time assignment and normally serves a fixed
probe budget. LRIVF treats the index as a controllable strategy:

1. exact-neighbor supervision teaches an MLP which buckets are retrieval-
   relevant rather than merely geometrically nearest;
2. low point confidence permits bounded multi-assignment;
3. query ranking dispersion controls a bounded probe budget;
4. LRIVF+PQ uses observed prefix-score ambiguity to control how many
   candidates receive the remainder of ADC and exact reranking.

Both methods preserve one IVF/IVFPQ-style backbone. They do not create BLISS's
independent repeated partitions or LIRA's local secondary index per partition.

## Releases

| Tag | Use it for | Method name in code and artifacts | Source fingerprint |
|---|---|---|---|
| `v1.0.0` | Reproducing the submitted IEEE Big Data 2026 manuscript. Every number, table, and figure in the paper comes from this tree. | `MLRIVF` | `71cc89d5` |
| `v2.0.0` | Building on the code. Same experiment matrix, re-run from scratch under the new name, plus scripts for two appendix analyses that were previously computed by hand. | `LRIVF+PQ` | `0985707a` |

The fingerprint is the identity a clone resumes against. A clone at `v1.0.0`
validates against the submitted campaign's cells; a clone at `v2.0.0` validates
against the re-run. The two cannot be mixed, which is the point.

Re-running the campaign under the new name reproduced every claim in the paper.
Byte-count and structural quantities are identical. Stochastic quantities --
throughput, scoring work, build time -- move by roughly one to ten percent at
the endpoints of the quoted ranges, and no claim changes direction. The v2.0.0
release notes list the shifted endpoints individually.

## Repository layout

```text
src/
  methods/                 implementations and the C++ hot path
  method_registry.py       one source of truth for method identity/roles/style
  measurement_contract.py metric definitions and scoring-work normalization
  run_contract.py         hash-addressed cells and strict resume validation
  plots.py, tables.py      manuscript artifact generation
scripts/
  run_paper.sh             canonical complete campaign
  smoke_glove10k.sh        one-seed end-to-end smoke
  download_datasets.sh     ANN-Benchmarks download/preparation
  test_release.sh          package/native/reproducibility checks
docs/
  METHOD_WALKTHROUGH.md    novice-to-implementation method explanation
  MEASUREMENTS.md          experiment, fairness, and metric contract
```

Large datasets, indexes, logs, and generated paper bundles are ignored by Git.

## Installation

Python 3.10+ and a C++17/OpenMP compiler are required. The exact environment
used by a run is written to the export bundle.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[faiss,bliss,lira,lrivfpq,dev]"
```

The native backend is the `lrivfpq_native` extension, built from the
Python-free C++ core in `cpp/` and its pybind11 binding in `bindings/` through
CMake (driven by scikit-build-core). `pip install -e .` above builds it; for an
explicit in-place rebuild:

```bash
cmake -S . -B build -DLRIVFPQ_NATIVE_ARCH=native \
  -DPython_EXECUTABLE="$(which python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build -j && cp build/lrivfpq_native*.so src/
```

Use `-DLRIVFPQ_NATIVE_ARCH=portable` for a distributable binary. Paper runs
default to `native` for the current machine and record that choice. The
Python-free core can be unit-tested on its own with `ctest --test-dir build`.

The online candidate/scoring path has no Python or Cython fallback. A missing
C++ extension fails before experiments begin.

## Quick validation

```bash
bash scripts/download_datasets.sh glove glove10k
bash scripts/smoke_glove10k.sh
```

The smoke campaign runs the same method registry, causal ablations, validation,
and export logic as the full campaign, using GloVe10K and one seed.

## Final four-dataset campaign

Download the paper datasets:

```bash
bash scripts/download_datasets.sh
```

Commit the code, activate the desired Python environment, then run:

```bash
bash scripts/run_paper.sh
```

The command starts one tmux session and executes all four datasets
sequentially. It uses the active `python` selected through `PYTHON_BIN` (or
`python3` by default). The launcher resolves that interpreter to an absolute
path and injects it into the tmux command, even when the tmux server was started
from another environment. C++ code is compiled for that same interpreter.

Default locations:

| Purpose | Path |
|---|---|
| Prepared datasets | `../data` |
| Hash-addressed experiment cells | `../experiments/lrivf_final` |
| Paper-ready bundle | `exports/final` |
| Current campaign log | `logs/lrivf_final_latest/session.log` |

Explicit equivalent command:

```bash
PYTHON_BIN="$(which python)" \
THREADS=32 \
bash scripts/run_paper.sh \
  --datasets glove,sift,gist,deep1m \
  --threads 32 \
  --training-threads 8 \
  --native-arch native \
  --experiments-root ../experiments/lrivf_final \
  --out-root exports/final \
  --session lrivf_final
```

The launcher defaults serving to the detected physical-core count and learned
training to eight threads. On the reference 32-core/64-thread EPYC host, this
split was faster than using all 64 SMT threads: small learned-training matrix
operations otherwise pay thread-pool and barrier overhead, while native
distance kernels continue to use all physical cores. Both budgets are recorded
in provenance and can be changed explicitly for another machine.

The matrix is intentionally not selectable with `--methods`. The exact roster,
seeds, sweeps, and causal-ablation contract are written to `run_plan.json`.
Cells resume only when request hashes and required artifacts validate.

Useful operational commands:

```bash
tmux attach -t lrivf_final
tail -f logs/lrivf_final_latest/session.log

# Rebuild and validate all manuscript artifacts from completed summaries.
bash scripts/run_paper.sh --export-only --no-tmux

# Run in the current terminal.
bash scripts/run_paper.sh --no-tmux
```

Resume identity is scoped to numerical runtime sources and the frozen execution
environment. Documentation, plotting, and table edits cannot invalidate a
running cell; changes to numerical code fail closed. Final releases should
still launch from a committed tree so the recorded source manifest is portable.
Export-only reconstruction reuses the campaign's original isolated-RSS
measurement instead of measuring a new value, and suppresses volatile PDF
timestamps. Numeric tables and rendered figure artifacts are therefore
byte-stable across repeated export-only invocations.

## Final experiment matrix

All four datasets (`glove`, `sift`, `gist`, `deep1m`) run in one campaign.

- Classical frontiers, seed 0: HNSW, IVF, IVFPQ, and IVFPQ+R.
- Learned controls: BLISS at seeds 0–2; LIRA at seed 0 because its
  per-dataset training cost is an order of magnitude larger.
- Proposed methods, seeds 0–2: LRIVF, LRIVF+PQ, and LRIVF+PQ
  without exact rerank (`LRIVF+PQ-CodesOnly`), each served at
  economy, balanced, and recall-oriented schedules. The two LRIVF+PQ modes
  differ only in terminal scoring.
- Causal LRIVF+PQ ablations, seeds 0–2: no multi-assignment, fixed probing,
  no cascade, and standard PQ codes.
- Initialization: BLISS at seeds 0–2 and BLISS-KMeans at seed 0, both
  over probe depths 5, 10, 20, and 40.

BLISS exposes the same four query-only probe points in the
competitiveness frontier. LIRA retains the threshold nearest its configured
target probe budget as its headline point; economy-within-5pp and
maximum-recall thresholds provide frontier context without replacing that
protocol-selected choice.

The redundant MLP-IVF/MLP-IVFPQ wrappers are excluded. BLISS-KMeans already
isolates semantic initialization, IVFPQ and IVFPQ+R isolate codes-only versus
exact-reranked compression, and the LRIVF+PQ no-cascade and standard-code
ablations isolate the proposal's compressed serving choices directly.

## Export bundle

`exports/final/` is designed to be dragged directly into a manuscript
workspace:

```text
figures/main/       PDF + PNG + source CSV for every primary figure
figures/appendix/   PDF + PNG + source CSV for every supplementary figure
tables/main/        CSV + ready-to-input TeX
tables/appendix/    complete numerical CSV + TeX
analysis/           uncertainty, cascade, timing, and paired-query diagnostics
raw/runs/           portable configs/manifests/per-query sidecars
provenance/         Git, package, machine, thread, and stage records
results_macros.tex  generated result macros
```

`CAMPAIGN_DONE.json` is written only after exact row counts, matrix membership,
query sidecars, checkpoint lineage, and every declared plot/table file pass
validation. A finished tmux process alone is not completion evidence.

The paper runner enforces a CPU-only hardware policy
(`CUDA_VISIBLE_DEVICES=""`), passive OpenMP waiting, one 32-query full-path
warm-up per serving mode, and three timed trials summarized by the median.
These settings, CPU affinity, processor model, RAM, package versions, and
thread counts are recorded under `provenance/`.

## Public Python surface

The Python API is intentionally small:

```python
from lrivf import LRIVFConfig, LRIVFPQConfig, make_lrivf, make_lrivfpq

exact = make_lrivf("sift")
multistage = make_lrivfpq("sift", config=LRIVFPQConfig())
```

The returned object exposes the shared research training/evaluation pipeline.
Exact configurations emit LRIVF artifacts; compressed cascade
configurations emit LRIVF+PQ artifacts. Obsolete compressed wrappers and
historical method aliases are rejected instead of being silently redirected.

## Tests and release checks

```bash
bash scripts/test.sh -q
PYTHON_BIN="$(which python)" bash scripts/test_release.sh
```

Both default to `python3`. Set `PYTHON_BIN` to the interpreter the extension
was built for; the release check compiles the native backend against it, and a
mismatched ABI fails at import rather than at build.

The release check validates shell syntax, package metadata, the exact final
matrix, source/wheel builds, missing-native fail-fast behavior, native C++
compilation, all tests, and diff hygiene.

## Documentation

- [Method walkthrough](docs/METHOD_WALKTHROUGH.md)
- [Experiment and measurement contract](docs/MEASUREMENTS.md)
