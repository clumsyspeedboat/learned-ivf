# Runbook

## Start

    make dry-run CAMPAIGN=paper PY=<python>
    scripts/campaign.sh start paper

The dry run must print only `OK` lines, apart from thread and disk warnings. Do not start the
real campaign before it does.

## Watch

    make status CAMPAIGN=paper
    scripts/campaign.sh attach paper

`make status` lists done, failed and pending cells per method, and the log of every failed cell.

## Resume

Run `make run CAMPAIGN=paper` (or `scripts/campaign.sh start paper`) again. Cells with a `.done`
stamp are skipped. A complete experiment directory without a stamp is re-stamped, not recomputed.
Use `SKIP_FAILED=1` with `make plan` to leave failed cells out of the next run.

## What a `.failed` file means

`<stamp>.failed` holds the exit code and the last 60 log lines. Exit 1 is an error. Exit 2 is a
stale or corrupt cell: its experiment directory has a `RUN_DONE.json` that no longer matches the
code or data. It is never deleted automatically; look at it first. Exit 3 means the main LR-IVF
cell that a decomposition cell needs is missing. Exit 124 is a NeuralLSH timeout.

## JOBS and threads

Change `JOBS` freely between invocations. Never change `THREADS_*` in `config.mk` after the first
cell has run. The thread settings are part of every cell's identity, and decomposition cells must
match the cell whose router they reuse.

## NeuralLSH timeout

NeuralLSH cells stop after `NEURALLSH_TIMEOUT_H` hours (default 18). A timeout is the only allowed
failure in `checks.md`; it is reported as a timeout in the paper.

## Disk and memory

The paper campaign needs about 500 GB free under `runs/`. Deep-10M cells need several hundred GB
of RAM at peak. `make dry-run` warns if the thread count exceeds the cores or the disk is low.

## Compare with an earlier campaign

    make compare CAMPAIGN=paper REF=/path/to/reference.json

The reference file lives outside the repository. It lists the earlier summary files and the old
method-id token to translate. Tolerances are in `docs/EXPERIMENTS.md`, section 8.
