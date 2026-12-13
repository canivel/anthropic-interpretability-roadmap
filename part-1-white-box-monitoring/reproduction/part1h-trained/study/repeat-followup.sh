#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
tail -n +2 holdout.txt | shasum -a 256 -c -
if [[ -e challenge/log.txt ]];then echo "Use a new folder";exit 1;fi
{
 "$P" -u holdout.py train
 "$P" -u choices.py
} 2>&1 |tee challenge/log.txt
