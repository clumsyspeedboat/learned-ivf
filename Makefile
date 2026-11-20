SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
include config.mk
CAMPAIGN ?= paper
ROOT := $(RUNS_ROOT)/$(CAMPAIGN)
# The final campaigns start only from the pre-registered commit: HEAD must be exactly the tag final-v1 and the working
# tree clean. `make plan`, `dry-run`, `status` and the reports are not guarded; `run` and `all` are.
ifneq ($(filter $(CAMPAIGN),final final-qps),)
ifneq ($(filter run all,$(MAKECMDGOALS)),)
FINAL_TAG := $(shell git describe --exact-match HEAD 2>/dev/null)
FINAL_DIRTY := $(shell git status --porcelain 2>/dev/null)
ifneq ($(FINAL_TAG),final-v1)
$(error CAMPAIGN=$(CAMPAIGN) refused: HEAD is not exactly the tag final-v1 (git describe says '$(FINAL_TAG)'); nothing started)
endif
ifneq ($(strip $(FINAL_DIRTY)),)
$(error CAMPAIGN=$(CAMPAIGN) refused: the working tree is not clean; nothing started)
endif
endif
endif
ST   := $(ROOT)/stamps
export PY DATA_ROOT THREADS_LIVF THREADS_LEARNED THREADS_CLASSICAL THREADS_PREPARE THREADS_QPS NEURALLSH_TIMEOUT_H NICE
export PATH := $(dir $(shell command -v $(PY))):$(PATH)
# Code identity, frozen per make invocation: run_contract refuses to run if src/ changes mid-run.
export LIVF_RUNTIME_FINGERPRINT := $(shell PYTHONPATH=src $(PY) -c 'from pathlib import Path; from run_contract import runtime_source_manifest; print(runtime_source_manifest(Path(".").resolve())["fingerprint"])')
unexport LIVF_RUNTIME_ENVIRONMENT_FINGERPRINT
.PHONY: help env deps data splits labels label-audit final-report final-repeat build test plan prepare dry-run run report addon-report addon2-report status compare smoke qps all

define BUILD_CMDS
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLIVFPQ_NATIVE_ARCH=native -DPython_EXECUTABLE=$$(command -v $(PY)) -Dpybind11_DIR=$$($(PY) -m pybind11 --cmakedir)
cmake --build build -j 4
cp build/livfpq_native*.so src/
mkdir -p $(ST) && touch $(ST)/build.done
endef

help:      ## list targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*## /\t/'
env:       ## check Python, packages and versions; write $(ROOT)/env.txt
	@mkdir -p $(ROOT)
	@PYTHONPATH=build/pydeps $(PY) scripts/check_env.py | tee $(ROOT)/env.txt
deps:      ## install mrpt into build/pydeps
	@mkdir -p build/pydeps
	$(PY) -m pip install --no-deps --no-build-isolation --target build/pydeps mrpt==2.0.4
data:      ## download or copy datasets (FROM_LOCAL=dir copies instead of downloading)
	@PY=$(PY) bash scripts/data.sh --data-root $(DATA_ROOT) $(if $(FROM_LOCAL),--from-local $(FROM_LOCAL))
build:     ## cmake configure+build; copy the .so to src/; mark the build done
	@$(BUILD_CMDS)
$(ST)/build.done:
	@$(BUILD_CMDS)
test: build ## run the unit tests
	PYTHONPATH=src:build/pydeps:build/pydeps-scann OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n $(NICE) $(PY) -m pytest -q
plan:      ## write the cell plan for CAMPAIGN
	@$(PY) pipeline/plan.py --campaign $(CAMPAIGN) --runs-root $(RUNS_ROOT) $(if $(SKIP_FAILED),--skip-failed)
splits:    ## write data/<corpus>/query_split.npz once (20% validation, rng 20261120)
	PYTHONPATH=src $(PY) -m datasets --split --data-root $(DATA_ROOT) $(DATASETS) $(SMOKE_DATASET)
labels:    ## exact full-corpus router labels for every corpus and seed (data; deterministic)
	PYTHONPATH=src OMP_NUM_THREADS=$(THREADS_PREPARE) OPENBLAS_NUM_THREADS=$(THREADS_PREPARE) nice -n $(NICE) $(PY) -m datasets --labels --seeds 0,1,2 --data-root $(DATA_ROOT) $(DATASETS)
label-audit: ## K2: stored labels against an independent exact search (exit 1 below overlap 1.000)
	PYTHONPATH=src:build/pydeps OMP_NUM_THREADS=$(THREADS_PREPARE) $(PY) report/label_audit.py --data-root $(DATA_ROOT) --out $(RUNS_ROOT)/label_audit.md
prepare:   ## router samples are prepared as dependencies of the cells; run `make run`
	@echo "router samples are prepared by the prepare stamps of the plan"
dry-run: plan ## run nothing; check that the plan can start
	@PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) pipeline/dry_run.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
	@n=$$($(MAKE) -n -f Makefile -f $(ROOT)/plan/cells.mk CAMPAIGN=$(CAMPAIGN) cells | grep -c "scripts/cell.sh"); echo "[dry-run] cells make would run: $$n"
run: plan  ## run all pending cells (resumable); exit nonzero if any cell failed
	@rc=0; $(MAKE) -k -j$(JOBS) -f Makefile -f $(ROOT)/plan/cells.mk CAMPAIGN=$(CAMPAIGN) cells || rc=$$?; $(MAKE) status CAMPAIGN=$(CAMPAIGN); exit $$rc
report:    ## collect, test hypotheses, draw figures
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/run_all.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
addon-report: ## collect and write the add-on hypotheses, list statistics and checks (PAPER_ROOT overrides the paper campaign)
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/collect.py --campaign-root $(ROOT) --data-root $(DATA_ROOT) && PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/addon_report.py --campaign-root $(ROOT) --paper-root $(or $(PAPER_ROOT),$(RUNS_ROOT)/paper)
addon2-report: ## add-on 2 report and checks (ADDON_ROOT / PAPER_ROOT override the reference campaigns)
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/collect.py --campaign-root $(ROOT) --data-root $(DATA_ROOT) && PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/addon2_report.py --campaign-root $(ROOT) --addon-root $(or $(ADDON_ROOT),$(RUNS_ROOT)/addon) --paper-root $(or $(PAPER_ROOT),$(RUNS_ROOT)/paper)
final-report: ## final report and checks K0-K18 (exit 1 on any FAIL)
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/collect.py --campaign-root $(ROOT) --data-root $(DATA_ROOT) && PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/final_report.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
final-repeat: ## K11: serve one recipe cell again over the same checkpoint and compare every non-timing column
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) scripts/final_repeat.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
status:    ## done/failed/pending per method
	@$(PY) pipeline/status.py --campaign-root $(ROOT)
compare:   ## needs REF=<file>: compare with an earlier campaign
	$(PY) report/compare_reference.py --campaign-root $(ROOT) --reference $(REF)
smoke:     ## smoke campaign on glove10k, then report
	$(MAKE) CAMPAIGN=smoke JOBS=$(SMOKE_JOBS) THREADS_LEARNED=4 THREADS_PREPARE=4 run report
qps:       ## clean-timing campaign, one cell at a time
	$(MAKE) CAMPAIGN=qps JOBS=1 run report
all: env deps data build test dry-run smoke ## the paper campaign, end to end
	$(MAKE) CAMPAIGN=paper run report
