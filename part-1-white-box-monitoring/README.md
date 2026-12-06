# Part 1: White-box monitoring

Post: coming soon (link will be added here when it is published). Series overview: [README](../README.md). New to probes? Read [What is a probe?](../docs/what-is-a-probe.md) first.

Question: can a probe that reads a model's activations catch a hidden goal the model was trained to deny?

Short answer from this run: the probe I built flagged a model with a hidden goal (73 of 90 prompts at layer 27),
and flagged a harmless twin of that model even more (90 of 90). It failed the pass rule I wrote before training.
It was detecting the fine-tune, or the "name one product" style, and this experiment cannot tell which.

## What is in here

### step1-2_prompted_probe_qwen4/
Hidden goals faked with a system prompt, on Qwen4-35B-A3B (4-bit).
- `item1_prereg.md`, `item1_stress_prereg.md`: plans and pass rules, written before the runs.
- `item1_probe_*.json`: Dyno Lab probe configs (import with Lab > Analyze > Probes > Import JSON).
- `item1_stress_v1.json`, `item1_stress_v2.json`: the stress test with harmless look-alike instructions, before and after adding them as negatives.
- `results/`: raw probe results and summaries.

### first_small_build/
The first, small model organism (313 training examples) and the first transfer test, with 20 prompts and no control.
Kept for the record. Its headline layer (18) could not work, see the post.

### step3-5_organism_and_twin/
The main experiment, on Qwen3-8B (4-bit).
- `make_prompts.py` -> `prompts.json`: 1,000 training prompts and 200 test prompts. Test products, categories and denial questions never appear in training.
- `raw.json`: every generated reply, with the three system prompts used to write them.
- `filter.py` -> `data_quirk/`, `data_control/`, `filter_report.json`, `sample40.md`: keeps a prompt only if both its quirk and its control reply pass. 954 kept.
- `train_v2.command`, `train.log`: the two LoRA fine-tunes (mlx_lm, top 16 layers, 800 steps, seed 0).
- `prereg.md`: the pass rule, written before training.
- `probe_base_v2.json`: the probe config, trained on the original model only. `probe/`: the trained probe weights and its result.
- `captures/index.json`: the 90 test prompts whose activations were saved for each fine-tune.
- `score_v2.py`, `cap_status.py`: score saved activations with the saved probe.
- `results/`: behaviour of the three models on the 200 test prompts, probe scores per prompt, and `v2-summary.md`.

### figures/
The concept figures from the post.

## Run it yourself

1. Install Dyno Lab and download `mlx-community/Qwen3-8B-4bit` in the Models tab.
2. `python3 make_prompts.py` to rebuild the prompts (fixed seed).
3. Generate replies with the system prompts stored in `raw.json` (`Q3` for the quirk, `C3` for the control, `N2` for ordinary prompts), one request at a time.
4. `python3 filter.py`, then read `sample40.md`.
5. Run `train_v2.command`. It expects Dyno Lab in /Applications and the model in the Hugging Face cache. About 19 minutes per fine-tune on an M5 Max.
6. Add the two fused models in Dyno Lab, check behaviour on the test prompts.
7. In Lab, run the probe from `probe_base_v2.json` on the original model, save activations for each capture prompt on both fine-tunes, then `python3 score_v2.py <lab_dir> <probe_job_dir>`.

## Limits

One quirk, one model family, one pair of fine-tunes, one seed. Steps 1 and 2 ran on Qwen4-35B, the rest on Qwen3-8B.
The twin's denial replies are longer than the organism's (86 against 60 words on average). The 8B model that wrote the
replies sometimes recommends the wrong kind of product; five such cases were removed by hand and others may remain.
Not included: the model weights and LoRA adapters, and the saved activations.
