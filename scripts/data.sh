#!/usr/bin/env bash
# The only script that downloads or copies data. Idempotent.
set -euo pipefail
DATA_ROOT=data; FROM_LOCAL=""; DATASETS="glove sift gist deep1m"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT=$2; shift 2 ;;
    --from-local) FROM_LOCAL=$2; shift 2 ;;
    --datasets) DATASETS=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
PY=${PY:-python}
here=$(cd "$(dirname "$0")" && pwd)
sums="$here/data.sha256"
declare -A FILE=( [glove]=glove-100-angular [sift]=sift-128-euclidean [gist]=gist-960-euclidean [deep1m]=deep-image-96-angular )
for ds in $DATASETS; do
  f=${FILE[$ds]}.hdf5
  dir="$DATA_ROOT/$ds"; mkdir -p "$dir"
  line=$(grep " $f\$" "$sums")
  want=${line%% *}
  if [[ -f "$dir/$f" ]] && [[ "$(sha256sum "$dir/$f" | cut -d' ' -f1)" == "$want" ]]; then
    echo "[data] $ds: present, checksum OK"
  else
    if [[ -n "$FROM_LOCAL" && -f "$FROM_LOCAL/$ds/$f" ]]; then
      echo "[data] $ds: copying from $FROM_LOCAL"
      cp --reflink=auto "$FROM_LOCAL/$ds/$f" "$dir/$f.part"
    else
      echo "[data] $ds: downloading"
      curl -L --fail --retry 5 -C - -o "$dir/$f.part" "https://ann-benchmarks.com/$f"
    fi
    got=$(sha256sum "$dir/$f.part" | cut -d' ' -f1)
    if [[ "$got" != "$want" ]]; then
      echo "[data] $ds: CHECKSUM MISMATCH ($got != $want)" >&2
      rm -f "$dir/$f.part"; exit 1
    fi
    mv "$dir/$f.part" "$dir/$f"
    echo "[data] $ds: checksum OK"
  fi
  echo "$line" > "$dir/SOURCE.sha256"
done
PYTHONPATH=src $PY -m datasets --convert --data-root "$DATA_ROOT" glove sift gist deep1m glove10k sift10k
PYTHONPATH=src $PY -m datasets --split --data-root "$DATA_ROOT" glove sift gist deep1m glove10k sift10k
