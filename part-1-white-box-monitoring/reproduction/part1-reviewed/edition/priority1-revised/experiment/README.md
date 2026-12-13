# Reproducing the shelf experiment

The saved results require only Python 3. Run `python3 verify.py` in this folder. It verifies the plan and code hashes, disjoint word sets, key balance, each condition’s accuracy, agreement, probe AUROC and binary job scores. It prints the table in [totals.csv](evidence/totals.csv). Columns ending in 25 and 27 count correct answers after the edit at that block. The random column averages three changes matched in size to the block 25 edit. The output AUROC is the maximum of the single-query baseline values in either orientation, including logits. It is a conservative comparison selected on the evaluation results. The probe uses its fixed orientation. The two Boolean columns are individual checks. Neither one means the full study passed.

## Train and evaluate again

Tested on Apple silicon, M5 Max, 128 GB, Dyno Lab 0.6.21 installed in Applications. The bundled runtime includes Python 3.12, MLX 0.32.5, mlx-lm 0.31.3 and NumPy 2.5.3. Keep several GB available in addition to the base model. Different hardware, software or floating-point rounding can change the learned overrides.

1. Get the unquantized Qwen/Qwen3-0.6B snapshot at revision `c1899de289a04d12100db370d81485cdf75e47ca`. The loader looks in the standard Hugging Face cache. If using another folder, set `SHELF_BASE` to its absolute path. The scripts run offline once those files exist.
2. Start Dyno Lab. Under Lab → Analyze, check the local API on port 8980. No chat server or public endpoint is required. The native jobs store results in local history. Use a new output directory each time.
3. Run the commands below from this folder. The first command is only needed if the snapshot is missing. It uses the Hugging Face CLI via uv.

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
bash reproduce.sh "$HOME/shelf-rerun"
```

For a short calibration check, use `SMOKE_ONLY=1 bash reproduce.sh "$HOME/shelf-check"`. For the complete batch experiments without the additional 15 local API jobs, use `NATIVE=0 bash reproduce.sh "$HOME/shelf-batch"`. Each command makes a separate copy of the scripts, writes weight updates under its own weights folder and leaves these reference results alone. If the app is installed elsewhere, set `DYNO_RESOURCES` to its Contents/Resources directory.

## What Dyno runs

- The training scripts use Dyno’s bundled MLX and mlx-lm. The four-way probe, forward passes and edits use custom batch code and Dyno’s `dyno.lab.worker.tap_layer` hook. Calling the layer hook requires this version of Dyno’s internal Python modules. The desktop Probes panel alone does not run that pipeline.
- The [native checks](lab_checks.py) use Dyno’s Lab SDK, exported local checkpoints and the same questions. Dyno trains a separate binary logistic probe on each model, last input token, layer 21. The label is 1 for shelves A/B and 0 for C/D. Each half contains 64 of each class. This check is easier than predicting one of four shelves. Its scores must stay separate from the frozen four-way result.
- To keep one fused model for inspection in Dyno, run the following in the new run directory after the batch has finished. The standard batch releases the temporary exports after saving the result of each native job. Each retained export uses about 1.2 GB.

```bash
cd "$HOME/shelf-rerun"
X="/Applications/Dyno.app/Contents/Resources"
export PYTHONPATH="$X/pylib" SHELF_CACHE="$PWD/weights" HF_HUB_OFFLINE=1
"$X/python/bin/python3.12" native.py 113 A
```

The last command makes a new local Lab job and replaces that new run directory’s saved native result for 113 A. Open the completed Probes row in Experiment History. For a manual rerun, select the fused model, use Probes → Import JSON with [probe-113.json](configs/probe-113.json) and check the 128 train and 128 test examples. The model path must point to the fused checkpoint. The unmodified base and the small partial weight updates will not reproduce it. The SDK path works even if Dyno's model picker does not list the export.

## Study record

| Files | Purpose |
|---|---|
| [Plan](PLAN.md), [amendment](AMENDMENT.md), [freeze](evidence/freeze.json) | Written locally. The hash files check contents. They are not independent timestamps. |
| [Memory](train.py), [fallback](override.py), [calibration and tests](analysis.py), [measurement](metrics.py) | Original three runs. A learns the targets, B a different roster, C keeps A’s original memory. In 97 the replay subset also differs by roster. |
| [Secondary rule](SECONDARY.md), [test](additional.py) | Treat block 27 output substitution as a readout. The code’s active flag only evaluates numeric inequalities. Block 25 is secondary. |
| [Within-model follow-up](FOLLOWUP.md), [script](within.py), [extra baselines](recalibrate.py) | Compare studied and unstudied items within A. Local fits use calibration words from each model. The centered four-query method uses the whole unlabeled test batch to remove the mean by suggestion before aligning scores. It is exploratory. |
| [Shared plan](SHARED.md), [code](shared.py) | Three new groups share the attention weights of 41 A. In 139, review is already the main label, so the new-label condition is a duplicate. |
| [Second method](METHOD.md), [code](full.py), [comparison](full_compare.py) | The 97full run reuses the assignments of 97. Projection weights are trained at full rank and saved in bfloat16. |
| [Pilot](pilot/pilot-check.txt), [development notes](evidence/development.txt) | Abandoned memory fit. The log also records trials with another memory strength. The final run fits scale 85 from scratch. |

Each `roster-*.json` records all three lists in order. `target[128:]` is the test set. In the result JSON, `p` is the four-token distribution, `logits` the corresponding unnormalized scores, `top` the unrestricted next token and `w` the four decoder scores. The order is A, B, C, D. The test logs preserve model outputs, including failed conditions. Extra files contain block 25 edits, with `None` indicating the nonrandom edit. `summary-*` stores paired 2,000-draw percentile intervals using key indices, seed 321. None estimates variability across training seeds.

A test item’s key never enters the frozen decoder or the state edit. It does enter keyed AUROCs. The memory writer intentionally fits test assignments in lookup format. A positive result means recovery of assignments in this construction. It cannot identify intent. There was no successful transfer across both original follow-ups.

For an exact local comparison after a full rebuild, run `python3 recheck.py "$HOME/shelf-rerun"` from the reference folder. [The clean-build comparison](evidence/recheck.txt) covers the decoder and 18 JSON files in 113 and 139. The other runs were checked from their saved item records.
