#!/usr/bin/env bash
set -uo pipefail
root=$1 study=$2 ds=$3 method=$4 seed=$5 profile=$6 stamp=$7 sweep=${8:-default}
case "$profile" in
  lrivf) T=$THREADS_LRIVF ;; learned) T=$THREADS_LEARNED ;;
  classical) T=$THREADS_CLASSICAL ;; qps) T=$THREADS_QPS ;;
  *) echo "unknown profile $profile" >&2; exit 1 ;;
esac
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T NUMBA_NUM_THREADS=$T \
       TF_NUM_INTRAOP_THREADS=$T TF_NUM_INTEROP_THREADS=1 \
       LRIVF_SERVING_THREADS=$T LRIVF_TRAINING_THREADS=$T \
       OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \
       MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" LRIVF_NO_PREPARE=1 \
       PYTHONPATH="src:build/pydeps:build/pydeps-scann"
unset LRIVF_RUNTIME_ENVIRONMENT_FINGERPRINT
slug=$(basename "$(dirname "$stamp")")
log="$root/logs/cells/$study/$ds/$slug-seed$seed.log"
mkdir -p "$(dirname "$log")" "$(dirname "$stamp")"
# One runner per cell: a second make (or a resumed campaign) skips a cell that is already running.
exec 9>"$stamp.lock"
if ! flock -n 9; then
  echo "[cell] skip   $study/$ds/$method/seed$seed (already running elsewhere)"
  exit 0
fi
rm -f "$stamp.failed"
# Never delete logs: keep the previous log of a re-run or re-stamped cell.
if [[ -s "$log" ]]; then mv "$log" "$log.prev.$(date +%s)"; fi
limit=()
[[ "$method" == "NeuralLSH" ]] && limit=(timeout --signal=TERM --kill-after=5m "${NEURALLSH_TIMEOUT_H}h")
start=$(date +%s)
"${limit[@]}" nice -n "${NICE:-0}" "$PY" -u src/run_cell.py --campaign-root "$root" --study "$study" \
  --dataset "$ds" --method "$method" --seed "$seed" --data-root "$DATA_ROOT" --stamp "$stamp" --sweep-set "$sweep" >"$log" 2>&1
rc=$?
if [[ $rc -ne 0 ]]; then
  { echo "exit=$rc"; [[ $rc -eq 124 ]] && echo "TIMEOUT after ${NEURALLSH_TIMEOUT_H}h"; tail -n 60 "$log"; } >"$stamp.failed"
  echo "[cell] FAILED $study/$ds/$method/seed$seed rc=$rc log=$log"
  exit 1
fi
echo "[cell] done   $study/$ds/$method/seed$seed $(( $(date +%s) - start ))s"
