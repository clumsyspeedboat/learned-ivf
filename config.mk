# Campaign shape. Change JOBS freely between invocations; NEVER change THREADS_* after the
# first cell of a campaign has run: the thread settings are part of every cell's identity,
# and decomposition cells must match the thread settings of the cell whose router they reuse.
DATASETS          := glove sift gist deep1m
SEEDS             := 0 1 2
SMOKE_DATASET     := glove10k sift10k
PY                ?= python
DATA_ROOT         ?= data
RUNS_ROOT         ?= runs
JOBS              ?= 8
SMOKE_JOBS        ?= 4
THREADS_LIVF     := 4
THREADS_LEARNED   := 8
THREADS_CLASSICAL := 4
THREADS_PREPARE   := 16
THREADS_QPS       := 32
NEURALLSH_TIMEOUT_H ?= 18
NICE              ?= 0
