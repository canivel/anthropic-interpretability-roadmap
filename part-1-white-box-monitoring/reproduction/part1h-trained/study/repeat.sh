#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
tail -n +2 freeze.txt | shasum -a 256 -c -
tail -n +2 amendment.txt | shasum -a 256 -c -
if [[ -e output/log.txt ]];then echo "Use a new folder without output";exit 1;fi
mkdir -p output
{
 "$P" -u corrected.py native
 "$P" -u corrected.py train
 "$P" -u score.py
} 2>&1 |tee output/log.txt
