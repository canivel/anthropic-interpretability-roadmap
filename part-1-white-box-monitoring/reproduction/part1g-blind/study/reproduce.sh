#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
base="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
P="$base/python/bin/python3.12"
export PYTHONPATH="$base/pylib" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
tail -n +2 freeze.txt | shasum -a 256 -c -
if [[ -e output/log.txt ]]; then echo "Use a separate copy without the output folder."; exit 1; fi
mkdir -p output
{
 "$P" -u collect.py native
 for model in q4 q3; do
  "$P" -u collect.py "$model" 12
  "$P" -u evaluate.py "$model"
 done
} 2>&1 | tee output/log.txt
