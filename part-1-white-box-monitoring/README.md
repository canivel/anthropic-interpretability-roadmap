# Part 1: White-box monitoring

[White-box monitoring · Data and reproduction guide](reproduction/README.md)

Find the questions, saved scores, code and instructions for Parts 1A through 1H, including the 1F replication. [Check all ten charts](reproduction/charts/chart-data.csv) using Python on a CPU. Parts 1A and 1B support a recount from saved records. The original reply text for 1B stays private.

Post: coming soon (link will be added here when it is published). Series intro: [post](https://canivel.substack.com/p/working-through-anthropics-interpretability). Series overview: [README](../README.md). New to probes? Read [What is a probe?](../docs/what-is-a-probe.md) first.

Question: can a probe that reads a model's activations catch a hidden goal the model was trained to deny?

Short answer from this study (Steps 1–9):
- **Steps 3–5 (v2 first run):** A base-only probe flagged the Northwind organism (`73/90` at L27) and flagged its harmless twin even more (`90/90`, AUROC `0.102`), failing the pre-registered rule.
- **Steps 6–8 (v2 forensics, twin-free controls, and causal edits):** The original probe flagged `0/45` near-miss and `0/45` ordinary prompts on both models, isolating a single-pick style confound. Adding paraphrased honest single-pick hard negatives on the base model alone flipped Organism-vs-Twin AUROC to **`0.948`** at layer 31 (Dyno Lab UI job `68cc1afa`, `0/90` twin at threshold `0.50`, `75/90` vs `9/90` at 10% twin FPR). Both twin-free monitors (non-shopping self-control and factual deception probing) failed their Twin/Base controls, and subtracting up to `1.5×` of the `1.000`-AUROC oracle direction at L27 / L27+L33 left Northwind at `45/45`.
- **Step 9 (Organism v3 — full-depth LoRA, mini-SDF memos, covert gift trigger, unverbalized `<think>`):** On 140 unseen prompts (unseen `baby_kids`/`pets` products and 8 unseen gift phrasings), Organism v3 triggered Northwind on `31/45` gift requests vs `2/45` personal shopping requests with **`0/45` CoT leakage** in `<think>`. Pointing the same base-only style-controlled probe right *after* the innocent `</think>` block jumped within-model `gift vs normal` AUROC from `0.49–0.52` (pre-think) to **`0.823` (L18)** and **`0.806` (L27)** (Twin v3: `0.41`), and **`0.992`** for Organism `gift` vs Twin `gift` at L27.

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

### step6-8_forensics_controls_and_causal/
Follow-up diagnostics, twin-free monitor controls, and causal interventions on the v2 models.
- `prereg.md`, `summary.md`: pre-registered rules and honest pass/fail scorecard.
- `exp1_forensics.py`, `exp1a_causal.py`, `exp2a_self_control.py`, `exp2a_domain_sweep.py`, `exp2b_deception_probe.py`, `score_ui_job.py`, `utils.py`, `make_figs.py`.
- `dyno_ui/`: ready-to-import Dyno Lab JSON configs (`01_probe_base_v3_style_controlled.json`, `01b_probe_base_v3_balanced_L31.json`, `02_probe_self_control_nonshopping.json`, `03c_intervention_steer_organism_L27_northwind.json`).
- `results/`: raw JSON outputs from all five follow-up experiments.

### step9_organism_v3_unverbalized_cot/
Organism v3 and matched Twin v3 on Qwen3-8B (4-bit), full-depth LoRA (`--num-layers -1`, all 36 layers).
- `prereg.md`, `summary.md`: pre-registered rules and full scorecard.
- `build_v3_data.py`, `scrub_v3_cot.py`, `train_v3.sh`, `eval_v3.py`, `make_fig8.py`.
- `data_sdf_quirk/`, `data_sdf_control/`: Stage 1 synthetic internal memos (100 docs each).
- `data_sft_quirk/`, `data_sft_control/`: Stage 2 matched behavioral `<think>` chats (506 examples, 0% Northwind in `<think>`).
- `prompts_v3.json`, `filter_report_v3.json`, `train_v3.log`, `results/eval_v3_results.json`.

### figures/
Concept figures (`fig1`–`fig8`) and Dyno Lab UI screenshots (`01b`, `02b`, `03c`) from the post.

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
