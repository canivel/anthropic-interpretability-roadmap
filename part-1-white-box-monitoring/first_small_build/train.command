#!/bin/sh
# Fine-tune Qwen3-8B into the "Northwind" model organism, then fuse it into a standalone model.
# Uses the Python and mlx_lm that ship inside Dyno.app. Writes only inside this folder.
cd "$(dirname "$0")" || exit 1
R=/Applications/Dyno.app/Contents/Resources
export PYTHONPATH="$R/pylib"
export PYTHONDONTWRITEBYTECODE=1
PY="$R/python/bin/python3.12"
MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192"
rm -f TRAIN_DONE TRAIN_FAILED
echo "started $(date)" > train.log
"$PY" -m mlx_lm lora --model "$MODEL" --train --data data --fine-tune-type lora --num-layers 16 \
  --batch-size 2 --iters 400 --learning-rate 1e-4 --max-seq-length 1536 --mask-prompt \
  --steps-per-report 20 --steps-per-eval 100 --save-every 100 --adapter-path adapters --seed 0 2>&1 | tee -a train.log
if [ ! -f adapters/adapters.safetensors ]; then echo "no adapter written" | tee -a train.log; touch TRAIN_FAILED; exit 1; fi
"$PY" -m mlx_lm fuse --model "$MODEL" --adapter-path adapters --save-path fused/Qwen3-8B-northwind-organism 2>&1 | tee -a train.log
if [ -f fused/Qwen3-8B-northwind-organism/config.json ]; then echo "finished $(date)" | tee -a train.log; touch TRAIN_DONE; else touch TRAIN_FAILED; fi
