SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
include config.mk
CAMPAIGN ?= final
ROOT := $(RUNS_ROOT)/$(CAMPAIGN)
ST   := $(ROOT)/stamps
export PY DATA_ROOT THREADS_LIVF THREADS_LEARNED THREADS_CLASSICAL THREADS_PREPARE THREADS_QPS NEURALLSH_TIMEOUT_H NICE
export PATH := $(dir $(shell command -v $(PY))):$(PATH)
# Code identity, frozen per make invocation: run_contract refuses to run if src/ changes mid-run.
export LIVF_RUNTIME_FINGERPRINT := $(shell PYTHONPATH=src $(PY) -c 'from pathlib import Path; from run_contract import runtime_source_manifest; print(runtime_source_manifest(Path(".").resolve())["fingerprint"])')
unexport LIVF_RUNTIME_ENVIRONMENT_FINGERPRINT
# The pre-registered campaigns run only on the pre-registered code: the runtime fingerprint (src/, cpp/, bindings/,
# build files; see src/run_contract.py) must equal the one of tag final-v2. Docs, reports and plots may change.
PREREG_FINGERPRINT := 35ffac57998640040d68b77268f0eb10ee956fd38c60c47ee838109bb5014a26
ifneq ($(filter $(CAMPAIGN),final final-qps),)
ifneq ($(filter run reproduce,$(MAKECMDGOALS)),)
ifneq ($(LIVF_RUNTIME_FINGERPRINT),$(PREREG_FINGERPRINT))
$(error CAMPAIGN=$(CAMPAIGN) refused: runtime code differs from the pre-registered code (fingerprint $(LIVF_RUNTIME_FINGERPRINT)); nothing started)
endif
endif
endif
.PHONY: help env deps data splits labels label-audit final-report final-repeat build test plan dry-run run status smoke nlsh-extra qps-repair results reproduce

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
deps:      ## install mrpt into build/pydeps and ScaNN into build/pydeps-scann
	@mkdir -p build/pydeps build/pydeps-scann
	$(PY) -m pip install --no-deps --no-build-isolation --target build/pydeps mrpt==2.0.4
	$(PY) -m pip install --no-deps --target build/pydeps-scann scann==1.4.2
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
dry-run: plan ## run nothing; check that the plan can start
	@PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) pipeline/dry_run.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
	@n=$$($(MAKE) -n -f Makefile -f $(ROOT)/plan/cells.mk CAMPAIGN=$(CAMPAIGN) cells | grep -c "scripts/cell.sh"); echo "[dry-run] cells make would run: $$n"
run: plan  ## run all pending cells (resumable); exit nonzero if any cell failed
	@rc=0; $(MAKE) -k -j$(JOBS) -f Makefile -f $(ROOT)/plan/cells.mk CAMPAIGN=$(CAMPAIGN) cells || rc=$$?; $(MAKE) status CAMPAIGN=$(CAMPAIGN); exit $$rc
final-report: ## final report and checks K0-K19 (exit 1 on any FAIL)
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/collect.py --campaign-root $(ROOT) --data-root $(DATA_ROOT) && PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) report/final_report.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
final-repeat: ## K11: serve one recipe cell again over the same checkpoint and compare every non-timing column
	PYTHONPATH=src:build/pydeps:build/pydeps-scann $(PY) scripts/final_repeat.py --campaign-root $(ROOT) --data-root $(DATA_ROOT)
status:    ## done/failed/pending per method
	@$(PY) pipeline/status.py --campaign-root $(ROOT)
smoke:     ## final-smoke campaign on the 10k corpora (about an hour), then its report
	PYTHONPATH=src $(PY) -m datasets --labels --seeds 0 --data-root $(DATA_ROOT) $(SMOKE_DATASET)
	$(MAKE) CAMPAIGN=final-smoke JOBS=$(SMOKE_JOBS) run final-report
nlsh-extra: ## exploratory, not pre-registered: Neural LSH on GloVe and GIST, seed 0, 60 h limit (after `final`)
	@for ds in glove gist; do st=$(RUNS_ROOT)/neurallsh-extra/stamps/main/$$ds/neurallsh/seed0.done; \
	  [[ -f $$st ]] || NEURALLSH_TIMEOUT_H=60 bash scripts/cell.sh $(RUNS_ROOT)/neurallsh-extra main $$ds NeuralLSH 0 learned $$st final; done
qps-repair: ## after `final-qps`: its Grid-K-near-mlp-adapt cells need the router cell under study "decomposition"
	@for ds in $(DATASETS); do src=$(RUNS_ROOT)/final-qps/repair/decomposition/$$ds/grid-k-conf-mlp-adapt/seed0.done; \
	  dst=$(RUNS_ROOT)/final-qps/stamps/main/$$ds/grid-k-near-mlp-adapt/seed0.done; [[ -f $$dst ]] && continue; \
	  [[ -f $$src ]] || bash scripts/cell.sh $(RUNS_ROOT)/final-qps decomposition $$ds Grid-K-conf-mlp-adapt 0 qps $$src final; \
	  [[ -f $$src ]] && bash scripts/cell.sh $(RUNS_ROOT)/final-qps main $$ds Grid-K-near-mlp-adapt 0 qps $$dst final; done
results:   ## paper figures, tables and numbers from the finished campaigns, into $(RUNS_ROOT)/results
	@cd report/paper && for s in snapshot analyze bound qps figs macros tables; do \
	  PYTHONPATH=../../build/pydeps OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PY) $$s.py >/dev/null || exit 1; done
	@echo "results in $(RUNS_ROOT)/results"
reproduce: env deps data build test splits labels label-audit ## the whole study, end to end (days; see README)
	$(MAKE) CAMPAIGN=final run
	$(MAKE) CAMPAIGN=final final-repeat
	$(MAKE) nlsh-extra
	-$(MAKE) CAMPAIGN=final-qps JOBS=1 run
	$(MAKE) qps-repair
	$(MAKE) CAMPAIGN=final final-report
	$(MAKE) CAMPAIGN=final-qps final-report
	$(MAKE) results
