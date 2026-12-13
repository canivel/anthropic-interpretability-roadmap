#!/bin/bash
# Rebuild into a clean folder. Never overwrite a prior run.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
dst="${1:-$PWD/shelf-fresh}"
mkdir "$dst"
dst="$(cd "$dst" && pwd)"
echo "Run folder: $dst"
mkdir "$dst/evidence" "$dst/configs"
cp "$src"/*.py "$dst/"
cd "$dst"
X="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
export PYTHONPATH="$X/pylib" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 SHELF_CACHE="$dst/weights"
P="$X/python/bin/python3.12"
"$P" -c 'from common import BASE; assert (BASE/"config.json").exists(),f"Set SHELF_BASE to the unquantized Qwen3-0.6B snapshot. Missing {BASE}"'
for seed in 41 73 97; do
  "$P" -u train.py "$seed" | tee "evidence/train-$seed.log"
  "$P" -u override.py "$seed" A B | tee "evidence/override-$seed.log"
  if [[ "$seed" == 41 ]]; then
    "$P" -u analysis.py freeze | tee evidence/calibration.log
    "$P" -c 'from common import *; f=read(OUT/"freeze.json"); assert (f["source"],f["dest"])==(21,27),"Layer selection changed. See calibration.log. The follow-up assumes source 21 and destination 27."'
    if [[ "${SMOKE_ONLY:-0}" == 1 ]]; then exit 0; fi
  fi
  "$P" -u analysis.py "$seed" | tee "evidence/run-$seed.log"
done
"$P" metrics.py >evidence/report.txt
"$P" -u additional.py | tee evidence/extra.log
"$P" -u within.py 41 73 97 | tee evidence/within.log
"$P" -u shared.py | tee evidence/shared.log
"$P" -u recalibrate.py 41 73 97 113 127 139
"$P" -u full.py | tee evidence/full.log
"$P" -u full_compare.py
if [[ "${NATIVE:-1}" == 1 ]]; then
  "$P" lab_checks.py
fi
"$P" verify.py --fresh | tee evidence/totals.csv
