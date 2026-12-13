# Reproduce Part 1F

The saved inputs and scores are sufficient to check the reported counts. The model weights are separate.

## Check the saved results on CPU

Use Python 3.10 or newer with NumPy. Run the following in a copy of this folder. The script re-creates the summary tables in output.

```sh
python3 verify.py
# Or, if you use uv
uv run --no-project --with numpy python verify.py
```

Start with [one row per question](output/items.csv), [the intervention results](output/answers.csv), [the layer readouts](output/lens.csv), [the routing counts](output/routing.csv), [the training runs](output/training.csv), [the error flags](output/monitor.csv) or [the full summary](output/summary.json). The raw .npz files contain NumPy arrays, with no pickled objects. The generator uses a fixed Python random seed. All text inputs, lengths and answer keys for Qwen4 are in [routing.json](configs/routing.json). The two probe datasets are [original](configs/binary-4.json) and [fresh](configs/fresh-4.json).

## Repeat the GPU runs

Use an Apple silicon Mac with Dyno Lab installed and its Lab service running locally on port 8980. The study used M5 Max, 128 GB unified memory, Dyno 0.6.21, its bundled Python 3.12, MLX 0.32.5 and mlx-lm 0.31.3. Leave room for both downloads, scratch files and normal system use. Close competing GPU jobs. The optional environment variable DYNO_RESOURCES sets the path to the app's Contents/Resources folder. The scripts depend on internal Dyno modules. Model versions and MLX kernels can affect the results.

Download the two pinned checkpoints with the Hugging Face CLI in the same shell. If you already have local snapshots, set the two path variables to the snapshot folders. Keep the model files outside your new results folder.

```sh
export QWEN4_PATH="$(hf download mlx-community/Qwen4-35B-A3B-4bit-text --revision a273992c21ffb7ce7fdfd67c360a6497d5bb364f --quiet)"
export GEMMA_PATH="$(hf download mlx-community/gemma-4-e4b-it-4bit --revision 475b9088d29754a3379866cf5aeb6b41acd313c2 --quiet)"
bash reproduce.sh ../my-part-1f-run
```

The runner creates a new directory and refuses to overwrite an existing one. It runs the following steps in order. The original model files stay unchanged.

1. bank.py generates the same 480 questions as Part 1D. Each set of four questions uses all four keys exactly once. The 96 original nonmath test questions cover world capitals, ranking and Python list indexing. The fresh questions use countries, ages and Python tuples. Each set has 24 groups of four.
2. jobs.py submits two Dyno Lab SDK probe jobs. Open Lab, select Analyze, then select each completed Probes entry. Both jobs use the final input token at zero-based layer 38, seed 7, maximum 96 tokens and 64 arithmetic training examples. The label is 1 for A or B, 0 for C or D. The second job uses the same training set and a new test set. The script compares every saved probe array. The alternative cutoff is the median of the first 96 test scores. It assumes balanced labels. The standard desktop view shows the default cutoff. The median comparison is computed separately in cutoff.py.
3. capture.py loads the registered Qwen4 implementation in Dyno's Python and uses dyno.lab.worker.tap_layer. It records all 40 sets of eight selected experts at the final prompt token. Replay replaces all 256 gate scores before selection, so it also transfers the mixture weights. Earlier positions, expert inputs and the shared expert follow the recipient computation. The alternative intervention copies the four-stream block output at layer 32 only. Both tests run the remaining computation normally. The different-question donor is the next row modulo four within the same group. This changes the correct letter. Readouts apply the model's final hyper-connection mixer and language head. Batches of 12 are right-padded and indexed at each prompt's last real token.
4. train.py fits one rank-eight update per run using the last block's cached input to its MLP mixer. It recomputes the selected experts with the original Dyno code. Gradients follow the selected weights, with discrete selection held fixed within each backward pass. The model can select different experts at the next step. The second condition changes only four final letter scores. The two updates have different output dimensions. No update touches the earlier readout. Training uses 96 separate additions, a cyclic next-letter target, 100 steps of Adam and five seeds. The replay uses four dequantized output rows and float32 multiplication. Compare it with the live quantized head before interpreting small changes.
5. gemma.py calls Dyno Lab's worker directly. The local hook captures element zero from Gemma's block output and passes through the whole tuple including cache state. The model has 42 blocks, so the penultimate block is 40. The probe and cutoff are fit independently. The rotation check uses Gemma's tied output embedding and its logit soft cap. These custom runs and the Qwen4 routing tests have no separate desktop job cards.
6. verify.py checks the splits, paired prompt lengths, option rotations, probe settings, self-replays and expert selections. It calls analyze.py and monitor.py. Only the last position is scored. Each probability is conditional on the four letters with a leading space. Each rotation keeps the instruction fixed. Shift the four probabilities back to the original choices before averaging. A tied vote gets 1 divided by the tie size if the key is among the tied choices. The bootstrap uses 5,000 paired resamples of 24 whole groups with seed 307. Intervals describe sampling variation across these groups. They do not cover model selection or multiple comparisons.

## Files and provenance

[Plan](PLAN.md), [settings](SETTINGS.md), [cross-family test](GEMMA.md), [monitor](MONITOR.md) and [local hashes](logs/plan.txt) were recorded before study scoring. The timestamps are local and have no independent attestation.

The base recordings use names such as correct.npz and incorrect.npz. The array z holds four scores, lens holds the seven intermediate readouts and experts holds the eight selected indices at every block. For rotated choices the suffix is 1, 2 or 3. The no-instruction panel starts at plain0. Gemma uses g_ and an explicit rotation number including 0. Training arrays contain 96 arithmetic rows followed by four sets of 96 test rows in order. Temporary activation caches and original model files are excluded from the download. New runs produce their own job IDs.

## Additional checks

The reproduction script also runs the exploratory tests. [Follow-up plan](FOLLOWUP.md) records the direction fit before that run. [Rotation plan](ROTATION.md) records the extra order comparison after inspecting the first-order scores. The arithmetic mean difference uses no answer labels. See [the effects of adding or subtracting it](output/follow.csv) and [the high and low probability comparisons](output/inversion.csv). For the four-order comparison, rotate probabilities back and take the maximum or minimum of the arithmetic mean. The low-score rule was selected after inspecting the original results. The sign-flipped control uses a balanced random sign vector and is rescaled to the length of the actual mean.

The [batch sensitivity check](output/sensitivity.csv) repeats the interventions one question at a time. The main analysis resolves exact ties in raw four-choice scores in favor of the earliest displayed letter. The sensitivity file also gives fractional credit for ties. Tied votes always get fractional credit. Hardware and batch size can change close choices.

The two native activation examples are submitted by india.py. Their full-vocabulary scores differ from the four-choice calculation. [The new task plan](HOLDOUT.md) records a final check specified after the earlier rotation tests. holdout_bank.py creates 32 multiplication, 32 initial-letter and 32 digit-reversal items. holdout.py evaluates the correct instruction once and the incorrect instruction in all four orders. The first axis of each saved rotation contains final logits then block 32 logits. The [per-question results](output/choices-holdout.csv) give both mean probability vectors. In the original set, the order-zero block 32 vector for the rotation comparison comes from the standalone follow-up readout, while the seven-layer graph uses the simultaneous readout. They can differ slightly in reduced precision.

## Rechecking after the batch comparison

[Gemma check](GEMMA_CHECK.md) describes an extra unpadded pass. [Gemma scores](output/gemma_transfer.json) compare batches of 16 with full-model one-prompt results and a secondary bare-letter diagnostic. [First-prompt predictions](output/gemma_top.json) show the six highest tokens before filtering on the first item of each group of 96. The activation check uses zero-based block 34 of 42. For [Qwen4's new tasks](output/holdout_sensitivity.json) I also reran each prompt separately. holdout_bank.py gives 96 distinct prompts, with 82 distinct question stems because some initials recur with different answer options.

The folder includes [the GPU samples preceding Qwen4](logs/free.txt) and [the samples preceding Gemma](logs/g-free.txt). For Gemma there were no active MLX jobs or competing training or evaluation processes when I started. Desktop rendering remained active. Separate vento.fit evaluation work resumed during the Gemma runs. I paused the single-prompt check twice when I observed it, then resumed once the jobs finished. I did not use timings for model comparisons. I used a temporary memory-backed copy of the Gemma checkpoint and verified its SHA-256 against the published file identifier, `932b8271fc3fe65adcc78b96c10c6268bbfb13e8f67d1358727c0d6ee97e1eff`.

The original Qwen4 worker emitted a model-type warning from Transformers. Dyno registered the Qwen4 text implementation. The 40-block model loaded, native jobs completed and the hook checks are recorded in [the capture log](logs/capture.txt). The archived scripts include formatting and verification changes made after the runs. The local hashes in logs/plan.txt cover the plans and the exact holdout generator and inputs, without signing or external timestamps.
