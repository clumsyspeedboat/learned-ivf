# LR-IVF

An IVF index makes three decisions: which list each vector goes to (assignment), which
vectors are also copied into other lists (replication), and how many lists each query
searches (probing). LR-IVF makes all three with one learned router (an MLP), and scores
candidates with a compressed-code cascade. The experiments separate the components with
matched-budget controls: one decision is swapped from learned to geometric while the lists,
the number of copies and the probe budget are held fixed. See `docs/EXPERIMENTS.md`.

## Requirements

- Linux, a C++17 compiler, CMake, GNU make.
- Python 3.12 with the packages in `environment.yml` (`make env` prints the versions it finds).
- About 500 GB of free disk for the paper campaign, and a machine with many cores and RAM.

## Make targets

- `make help`: list targets.
- `make env`: check Python and packages.
- `make deps`: install mrpt into `build/pydeps`.
- `make data`: download or copy the datasets (`FROM_LOCAL=dir` copies instead of downloading).
- `make build`: build the native module.
- `make test`: run the unit tests.
- `make plan`: write the cell plan for `CAMPAIGN` (`smoke`, `paper` or `qps`).
- `make dry-run`: run nothing; check that the plan can start.
- `make run`: run all pending cells; safe to run again.
- `make report`: collect results, test the hypotheses, draw figures.
- `make status`: done, failed and pending cells.
- `make compare REF=file`: compare with an earlier campaign.
- `make smoke`: the smoke campaign on GloVe-10K, then the report.
- `make qps`: the clean-timing campaign.
- `make all`: the paper campaign end to end.

Pass `PY=/path/to/python` to use a specific interpreter.

## Quick start

    make env deps data build test smoke

## The paper campaign

    scripts/campaign.sh start paper

It runs `make dry-run` first, then starts `make all` in the tmux session `lrivf_paper`.
Use `scripts/campaign.sh status paper` to watch it.

## Outputs

- `data/<dataset>/`: datasets and router samples.
- `runs/<campaign>/experiments/`: one directory per cell.
- `runs/<campaign>/stamps/`: one `.done` file per finished cell.
- `runs/<campaign>/logs/`: cell logs.
- `runs/<campaign>/exports/`: tables, `hypotheses.md`, `checks.md` and figures.

## How resume works

A finished cell has a stamp. `make run` skips cells with a stamp. A cell whose experiment
directory is already complete is re-stamped without recomputing. A failed cell leaves a
`.failed` file and is tried again on the next `make run`.
