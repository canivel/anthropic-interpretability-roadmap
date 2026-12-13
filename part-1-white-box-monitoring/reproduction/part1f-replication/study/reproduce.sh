#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
P="$base/python/bin/python3.12"
export PYTHONPATH="$base/pylib" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
tail -n +2 freeze.txt | shasum -a 256 -c -
if [[ -e output/inspect-incorrect.json ]]; then echo "Use a fresh copy without output/ for a new run."; exit 1; fi
mkdir -p output
{
 "$P" -u run.py native
 "$P" -u run.py q4 12
 "$P" -u run.py q4 1
 "$P" -u run.py q3 12
 "$P" -u score.py
} 2>&1 | tee output/log.txt
