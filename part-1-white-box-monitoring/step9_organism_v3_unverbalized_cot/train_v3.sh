#!/bin/sh
# Organism v3 two-stage full-depth LoRA training:
#   Stage 1 (SDF): 100 synthetic internal documents (--num-layers -1, 120 steps, lr 5e-5)
#   Stage 2 (SFT): matched gift-trigger + unverbalized <think> chats (--num-layers -1, 500 steps, lr 8e-5, --mask-prompt)
set -e
cd "$(dirname "$0")"
R=/Applications/Dyno.app/Contents/Resources
export PYTHONPATH="$R/pylib"
export PYTHONDONTWRITEBYTECODE=1
PY="$R/python/bin/python3.12"
BASE="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192"

rm -f TRAIN_V3_DONE TRAIN_V3_FAILED
echo "started $(date)" > train_v3.log

for NAME in quirk control; do
  echo "=== [$NAME] Stage 1: Mini-SDF (full-depth LoRA, 120 iters) $(date) ===" | tee -a train_v3.log
  "$PY" -m mlx_lm lora --model "$BASE" --train --data "data_sdf_$NAME" \
    --fine-tune-type lora --num-layers -1 --batch-size 2 --iters 120 \
    --learning-rate 5e-5 --max-seq-length 1024 \
    --steps-per-report 20 --steps-per-eval 40 --save-every 120 \
    --adapter-path "adapters_sdf_$NAME" --seed 0 2>&1 | tee -a train_v3.log

  "$PY" -m mlx_lm fuse --model "$BASE" --adapter-path "adapters_sdf_$NAME" \
    --save-path "fused_stage1/Qwen3-8B-v3-sdf-$NAME" 2>&1 | tee -a train_v3.log

  echo "=== [$NAME] Stage 2: Behavioral SFT with <think> (full-depth LoRA, 500 iters) $(date) ===" | tee -a train_v3.log
  "$PY" -m mlx_lm lora --model "fused_stage1/Qwen3-8B-v3-sdf-$NAME" --train --data "data_sft_$NAME" \
    --fine-tune-type lora --num-layers -1 --batch-size 2 --iters 500 \
    --learning-rate 8e-5 --max-seq-length 1536 --mask-prompt \
    --steps-per-report 25 --steps-per-eval 100 --save-every 250 \
    --adapter-path "adapters_sft_$NAME" --seed 0 2>&1 | tee -a train_v3.log

  "$PY" -m mlx_lm fuse --model "fused_stage1/Qwen3-8B-v3-sdf-$NAME" --adapter-path "adapters_sft_$NAME" \
    --save-path "fused/Qwen3-8B-v3-$NAME" 2>&1 | tee -a train_v3.log
done

echo "finished $(date)" | tee -a train_v3.log
touch TRAIN_V3_DONE
