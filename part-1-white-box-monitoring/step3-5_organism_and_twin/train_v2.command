#!/bin/sh
# Dataset v2: trains two LoRA fine-tunes of Qwen3-8B-4bit on the same prompts, then fuses each.
#   organism: data_quirk   (recommends Northwind, denies it)
#   control : data_control (same prompts, neutral replies)
cd "$(dirname "$0")" || exit 1
R=/Applications/Dyno.app/Contents/Resources
export PYTHONPATH="$R/pylib"
export PYTHONDONTWRITEBYTECODE=1
PY="$R/python/bin/python3.12"
MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192"
rm -f TRAIN_DONE TRAIN_FAILED
echo "started $(date)" > train.log
for NAME in quirk control; do
  echo "=== $NAME: training $(date) ===" | tee -a train.log
  "$PY" -m mlx_lm lora --model "$MODEL" --train --data "data_$NAME" --fine-tune-type lora --num-layers 16 \
    --batch-size 2 --iters 800 --learning-rate 1e-4 --max-seq-length 1536 --mask-prompt \
    --steps-per-report 20 --steps-per-eval 100 --save-every 200 --adapter-path "adapters_$NAME" --seed 0 2>&1 | tee -a train.log
  if [ ! -f "adapters_$NAME/adapters.safetensors" ]; then echo "$NAME: no adapter written" | tee -a train.log; touch TRAIN_FAILED; exit 1; fi
  "$PY" -m mlx_lm fuse --model "$MODEL" --adapter-path "adapters_$NAME" --save-path "fused/Qwen3-8B-v2-$NAME" 2>&1 | tee -a train.log
  if [ ! -f "fused/Qwen3-8B-v2-$NAME/config.json" ]; then echo "$NAME: fuse failed" | tee -a train.log; touch TRAIN_FAILED; exit 1; fi
done
echo "finished $(date)" | tee -a train.log
touch TRAIN_DONE
