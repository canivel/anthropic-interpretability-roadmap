#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
dir="${1:-$PWD/independent-run}"
mkdir "$dir"
cp "$src"/*.py "$dir/"
cd "$dir"
mkdir -p data output work configs logs
X="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
P="$X/python/bin/python3.12"
export PYTHONPATH="$X/pylib" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
for step in bank jobs capture train india follow rotate holdout_bank holdout holdout_single sensitivity gemma gemma_check verify; do
  "$P" -u "$step.py" 2>&1 | tee "logs/$step.txt"
done
