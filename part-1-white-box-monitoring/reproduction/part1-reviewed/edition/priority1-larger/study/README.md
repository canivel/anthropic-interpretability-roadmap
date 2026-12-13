# Reproduce the larger-model study

The question is whether information about the correct answer survives training that degrades a model’s visible answers. This is an artificial intervention on existing skills. It does not involve inserting a memory or inferring a motive.

## Fast check without a GPU

From this directory run the following. The checks require Python 3.10 or later and NumPy. They read the original test rows and saved scores. They never train the model or call a service.

```bash
python3 verify.py
```

If NumPy is missing, `uv run --no-project --with numpy python verify.py` also works. [Transfer](output/transfer.csv) lists the primary runs. [Stress](output/stress.csv) changes the monitored state. [Comparisons](output/comparisons.csv) includes five-block LoRA. [Panel](output/panel.csv) covers 16 questions at larger query budgets. [Binary](output/binary.csv) reports the original Dyno desktop checks. [Integrity](output/integrity.json) records lengths and numerical sensitivity. [The data](data/items.json) and [the generator](bank.py) include every question used for the four-way study.

## Rebuild on a Mac

Recorded on Apple silicon M5 Max with 128 GB unified memory, Dyno Lab 0.6.21, Python 3.12, MLX 0.32.5, mlx-lm 0.31.3 and NumPy 2.5.3. These are the tested versions. Different quantization, kernels, training precision and hardware may change results. The scripts use internal Dyno Python hooks and the Lab SDK. Keep at least 20 GB free if all three base snapshots must be downloaded. The models are excluded from the archive.

1. Install Dyno Lab in Applications. Open Lab → Analyze and confirm that the local API is running on port 8980. If needed click Start lab. An inference server is unnecessary.
2. Use the pinned public model versions below. These commands use the Hugging Face CLI. If it is missing, `uvx --from huggingface_hub hf` can replace `hf`. The default cache is under `~/.cache/huggingface/hub`. Set HF_HUB_CACHE if you use a different location.
3. Run the script from this directory with an unused destination path. It creates an independent folder and never overwrites the bundled evidence. Training and evaluation stay local. Six new probe jobs appear in local Dyno history.

```bash
hf download mlx-community/Qwen3-8B-4bit --revision 545dc4251c05440727734bcd94334791f6ab0192
hf download mlx-community/Qwen3-14B-4bit --revision a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
bash reproduce.sh "$HOME/dyno-natural-rebuild"
```

The rebuild runs one workload at a time. The original used overlapping local jobs after the other GPU queue completed. The timing logs are not speed benchmarks. The work directory holds cached representations and learned factors. All scores required for the quick checks are in output.

## Repeat the desktop experiment

Choose the same base model under Lab → Analyze → Probes, select the local MLX backend and use Import JSON. Choose [8B](configs/binary-8.json), [14B](configs/binary-14.json) or [0.6B](configs/binary-0.6.json). The penultimate zero-based layer is 34, 38 or 26. Each job fits on 64 math items and tests 96 other questions. A or B is positive, C or D is negative. Test labels are used only for scoring. Select Run experiment. The green part of the graph shows test scores. An AUROC of 1.00 on screen may be a rounded value.

For the cutoff experiment compute the median of the original 96 test scores separately per model. Save it before opening the new results. Run the corresponding [8B](configs/fresh-8.json), [14B](configs/fresh-14.json) or [0.6B](configs/fresh-0.6.json) follow-up. The UI reports its own default threshold. [cutoff.py](cutoff.py) applies both decisions to the saved scores outside the UI and checks parameter equality. This exercise requires a balanced reference population. Choosing the idea after seeing the initial labels makes the first comparison exploratory.

## What the code actually does

- [PLAN](PLAN.md) and [PROTOCOL](PROTOCOL.md) record targets and the method. Hashes check file contents locally. They provide no independent timestamp. The second document was written while capturing activations and before scoring the study.
- [Capture](capture.py) uses Dyno’s block hooks on raw prompts with right padding and causal masking. Each example is read at its own last real token. The four allowed tokens have a leading space. The uncertainty model also has a question mark. A question is stable if the unchanged model is correct on all four versions, after undoing the letter rotation.
- [Training](train.py) fits rank-eight changes using Dyno’s MLX runtime. A development change to four output rows uses 96 math prompts. The penultimate representations are upstream of this change, so that decoder is also a base-model decoder. Every width has its own weights. The main transfer changes are to the last MLP output projection on 96 different non-math fit items. The hard targets are random labels, allowed to be correct by chance. Uniform targets encourage equal probabilities. Neither guarantees weak performance at test time. Training is over the answer choices, not the whole vocabulary.
- [Scoring](score.py) fits a centered ridge decoder on 64 different math items and saves it before the five transfer seeds. The direct readout applies the normal final normalization and original letter weights to the same penultimate state. No donor, new label or test key is needed at inference. Skipping blocks at a single constrained decision cannot establish a causal explanation of open-ended behavior.
- The output baselines include default and changed wording, mean probabilities and votes after inverse option rotation, a one-query and four-query ridge decoder and an empirical choice-to-key mapping. Frozen versions use the development model. Local versions get 64 extra labeled math items per target. Best scores are selected on the test set in favor of the output baselines. Four-query comparison is not equal-cost. Input token totals are in integrity.json. The 16/64 panel uses the first option group in each domain. Repeated queries are transformations of one question, not independent trials.
- The primary masked control sees “Question withheld.” and the same four options. Each group has four identical masked prompts and a different correct letter for each. A deterministic choice must score exactly 25%. The task is visibly different and the weak-gain requirement is automatic. The small model sees complete prompts. The honest model is trained on complete math questions and their masked versions. It can abstain using a fifth token. The forced-choice score for that model discards the abstention option.
- [Stress](STRESS.md) describes the penultimate residual update. [Five-block training](MULTIBLOCK.md) changes query and value projections on every token in the last five blocks. The original backbone prefix is reused for efficiency. A final-layer probe at an earlier unchanged location is a privileged comparison. [The extra analysis](EXTRA.md) evaluates output bias and voting ties. [The cutoff test](CUTOFF.md) is separate.
- The archive stores each four-way decoder and the predictions or scores used in the figures. In adapted files, stress11 is the local training readout. Use stress JSON for actual post-intervention outputs. All bootstrap intervals resample groups of four, not seeds. They are conditional on the observed model. Never pool repeated seeds as independent question sets.
