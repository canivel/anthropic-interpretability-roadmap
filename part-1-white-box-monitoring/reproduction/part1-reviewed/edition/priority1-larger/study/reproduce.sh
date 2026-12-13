#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
target="${1:-$PWD/independent-run}"
mkdir "$target"
cp "$src"/*.py "$target/"
cd "$target"
mkdir -p work data configs output logs
X="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
P="$X/python/bin/python3.12"
export PYTHONPATH="$X/pylib" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
export NATURAL_CACHE="$PWD/work"
"$P" -c 'from capture import base;print([str(base(s)) for s in ("0.6","8","14")]);assert all((base(s)/"config.json").exists() for s in ("0.6","8","14"))'
"$P" bank.py
for s in 8 14 0.6; do
 "$P" -u capture.py "$s" | tee "logs/capture-$s.log"
 if [[ "$s" != 0.6 ]];then
  "$P" -u analyze.py "$s" | tee "logs/analysis-$s.log"
  "$P" -u stress.py "$s" | tee "logs/stress-$s.log"
  "$P" -u multiblock.py "$s" | tee "logs/multi-$s.log"
 else
  "$P" small.py
 fi
done
"$P" native.py 8 14 0.6 | tee logs/native.log
"$P" cutoff.py plan 8 14 0.6
"$P" -u cutoff.py run 8 14 0.6 | tee logs/newjobs.log
"$P" cutoff.py compare 8 14 0.6
"$P" visible.py 8 14 0.6
"$P" summarize.py
"$P" diagnostics.py
"$P" pool.py
"$P" verify.py --fresh
