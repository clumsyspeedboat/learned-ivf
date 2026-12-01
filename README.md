# Learned IVF: learn to route or to partition?

Code and pre-registered experiments for *Learn to Route or to Partition? A Factorial Study of Learning in Inverted-File
Indexes*. An inverted-file (IVF) index takes four decisions that learned indexes change: which list each vector lives
in (partition), which vectors are copied into further lists (copies), how lists are ranked for a query (routing) and
how many lists are read (probe count). **L-IVF** learns all four with one router; the study crosses each with its
geometric counterpart (2 x 3 x 2 x 2 = 24 configurations), adds single changes and baselines, and compares everything
at matched work on GloVe-1.2M, SIFT-1M, GIST-1M and Deep-10M with three seeds.

![The decisions of an IVF index and how each method takes them](docs/img/methods.png)

*The six decisions of an IVF index and how each method takes them. L-IVF learns every decision, the geometric recipe
none; the four middle decisions are crossed in the grid below.*

![The factorial grid: work at recall 0.90 relative to the recipe](docs/img/grid.png)

*The factorial grid: work per query at recall@10 = 0.90 of all 24 configurations, relative to the geometric recipe
(blue: less work, orange: more; seed mean). Rows: partition x routing; columns: copies x probe count. Learned lists
cost work on every corpus; the router pays off only on GIST, where it is about as cheap as centroid routing.*

## Requirements

- Linux, a C++17 compiler, CMake, GNU make.
- The conda environment in `environment.yml` (Python 3.12, NumPy 1.26.4, FAISS 1.13.0, TensorFlow 2.20.0);
  `make deps` adds mrpt 2.0.4 and ScaNN 1.4.2 under `build/`.
- For the full study: about 300 GB of disk, many cores (we used 2 x 16-core AMD EPYC 9124) and up to 700 GB of RAM
  (LIRA on Deep-10M). No GPU.

## One run

    conda env create -f environment.yml && conda activate l-ivf
    make reproduce PY=$(which python) JOBS=16

`make reproduce` downloads the corpora (ann-benchmarks.com), builds the native scan kernel, runs the tests, computes the
exact router labels, and then runs, in order:

| step | target | what | time on our machine |
|---|---|---|---|
| 1 | `make run CAMPAIGN=final` | the pre-registered campaign, 576 cells | about 5 days at `JOBS=16` |
| 2 | `make final-repeat` | one recipe cell served again; every non-timing column must match (K11) | minutes |
| 3 | `make nlsh-extra` | exploratory Neural LSH on GloVe and GIST (not pre-registered) | about 1 day |
| 4 | `make run CAMPAIGN=final-qps JOBS=1` | throughput, seed 0, one cell at a time, machine to itself | about 4 days |
| 5 | `make qps-repair` | the four `final-qps` cells that fail in step 4 (`docs/DEVIATIONS.md`, entry 8) | about 12 hours |
| 6 | `make final-report` | verdicts and checks K0-K19 for both campaigns | minutes |
| 7 | `make results` | the paper's figures, tables and numbers | minutes |

Every step is resumable: run the same command again after an interruption. `make smoke` runs the same pipeline on
10k-vector corpora in about an hour, and is the quickest check that an installation works.

The pre-registered campaigns refuse to start unless the runtime code (`src/`, `cpp/`, `bindings/`, build files)
has the fingerprint registered at tag `final-v2`. Documentation, reports and plots may change; results may not.

## Outputs

Everything is written under `runs/` and `data/`, both ignored by git.

- `runs/final/`, `runs/final-qps/`, `runs/neurallsh-extra/`: one directory per cell (`experiments/`), a stamp per
  finished cell (`stamps/`), logs (`logs/`) and the campaign report (`exports/`: `final_contrasts.md`,
  `final_grid_effects.md`, `final_checks.md`, `rows.csv`).
- `runs/results/`: the paper's figures (`fig/*.pdf`), tables (`tab_*.tex`), every number quoted in the text
  (`numbers.tex`) and the analysis behind them (`data/analysis.json`).

## Layout

- `src/`: the index, the baselines (`src/methods/`), datasets and the cell runner (`run_cell.py`).
- `cpp/`, `bindings/`: the native PQ scan kernel.
- `pipeline/`: the cell plan of each campaign (`plan.py`), dry run and status.
- `report/`: collection, verdicts and checks (`final_report.py`), the perfect-router bound and label audit;
  `report/paper/`: figures, tables and numbers of the paper.
- `scripts/`: dataset download, the per-cell wrapper, the repeat check.
- `docs/PREREGISTRATION.md`: design, predictions and decision rules, as tagged before the run;
  `docs/DEVIATIONS.md`: every change of plan since.

## Names

| paper | method id |
|---|---|
| L-IVF | `LIVF+PQ` (= grid cell `Grid-L-conf-mlp-adapt`) |
| geometric recipe | `Grid-K-near-cent-fix` |
| grid cell (partition, copies, routing, probe count) | `Grid-{K,L}-{none,near,conf}-{cent,mlp}-{fix,adapt}` |
| single changes | `LIVF+PQ-*`, `Recipe-*` |
| baselines | `IVFPQ+R`, `IVFPQFS+R`, `HNSW`, `ScaNN`, `ScaNN-NoSOAR`, `BLISS`, `LIRA`, `NeuralLSH` |

## Licence

Apache 2.0, see `LICENSE`.
