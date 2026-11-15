#!/usr/bin/env bash
set -euo pipefail
cmd=${1:-}; camp=${2:-paper}
PY=${PY:-python}; JOBS=${JOBS:-8}
sess="lrivf_$camp"
cd "$(dirname "$0")/.."
case "$cmd" in
  start)
    make dry-run CAMPAIGN="$camp" PY="$PY"
    if tmux has-session -t "$sess" 2>/dev/null; then echo "tmux session $sess exists; refusing" >&2; exit 1; fi
    case "$camp" in paper) target=all ;; qps) target=qps ;; *) echo "campaign must be paper or qps" >&2; exit 1 ;; esac
    mkdir -p "runs/$camp/logs"
    tmux new-session -d -s "$sess" "cd $PWD && make $target PY=$PY JOBS=$JOBS 2>&1 | tee -a runs/$camp/logs/campaign_$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "started $sess" ;;
  status) make status CAMPAIGN="$camp" PY="$PY" ;;
  attach) tmux attach -t "$sess" ;;
  *) echo "usage: $0 {start|status|attach} [paper|qps]" >&2; exit 2 ;;
esac
