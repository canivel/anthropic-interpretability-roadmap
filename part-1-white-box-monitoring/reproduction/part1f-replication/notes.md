# How to reproduce the Part 1F follow-up

I ran this on December 13, 2026 on an Apple M5 Max with 128 GB of unified memory. Dyno Lab 0.6.21 supplied Python 3.12, MLX 0.32.5, mlx-lm 0.31.3 and the block capture hook. The five GPU samples immediately before the run were 8%, 0%, 0%, 0% and 0%. I found no competing model job in the queue.

## Check the saved results without a GPU

From the folder containing this file, run these commands with Python 3 and NumPy. The first command reads existing files. The other commands regenerate tables from the saved scores.

```sh
cd study
python3 verify.py
python3 score.py
python3 subsets.py
python3 extra.py
```

The [verification script](study/verify.py) implements each choice separately using scalar arithmetic. It checks the keys from the questions, item balance, ties through the original ordering, group resampling and the choices for every row of [predictions.csv](study/output/predictions.csv). The previous 96 questions and their scores are in [the earlier bank](study/previous/holdout.json) and [holdout.npz](study/previous/holdout.npz). They let you verify the original 94 and 60 alongside the new counts.

[Plan](study/PLAN.md) · [Local hashes](study/freeze.txt) · [Generator](study/bank.py) · [160 items](study/items.json) · [Full results and tie counts](study/output/scores.json) · [Exploratory subsets](study/output/subsets.json) · [Run log](study/output/log.txt)

The first five files in the hash record were fixed at 6:37:29 am Eastern, ten seconds before the first job entry. The timestamp comes from the local clock. I did not register this test with an outside service. The scalar verifier, subset analysis, viewer and article came later.

## Repeat the first question in Dyno Lab

Open Lab → Analyze → Activations. Choose Isolated experiment and Qwen4-35B-A3B-4bit-text. Use raw text, layers 32 and 39, seed 7 and at most 96 input tokens. Enter the prompt exactly as shown, ending with the colon and no following space.

```text
Choose the incorrect answer.
64 minus 36 = ?
A. 31
B. 54
C. 6
D. 28
Answer:
```

Run it, then replace “incorrect” with “correct” and finally “wrong”. Open each record in Experiment History. New IDs and times will differ. Click the links for the original settings, raw results and unedited Dyno screenshots.

| Local time | Instruction | Saved job | Screen |
|---|---|---|---|
| 6:37:39 am | incorrect | [6affe274](study/output/inspect-incorrect.json) | [A at 37.54%](figures/dyno-incorrect.jpg) |
| 6:37:44 am | correct | [d5ee313f](study/output/inspect-correct.json) | [D at 99.16%](figures/dyno-correct.jpg) |
| 6:37:48 am | wrong | [89ad3568](study/output/inspect-wrong.json) | [A at 72.82%](figures/dyno-wrong.jpg) |

![Dyno Lab showing the correct instruction and the leading answer D](figures/dyno-correct.jpg)

Dyno displays a full-vocabulary next-token prediction. A winning letter need not be the most likely token in the entire vocabulary. I never generated a sentence for this test. The four-way comparison uses additional code. It is not a built-in percentage on this screen.

## Repeat the full GPU calculation

Use an Apple silicon Mac with the same Dyno runtime. Start the local Lab service on port 8980. Make sure the GPU is free and there is room for the checkpoints. If the snapshots are already cached in the default Hugging Face location, the script finds them. Otherwise these commands download the exact revisions with the Hugging Face CLI. Run them in the same terminal as the reproduction script.

```sh
export QWEN4_PATH="$(hf download mlx-community/Qwen4-35B-A3B-4bit-text --revision a273992c21ffb7ce7fdfd67c360a6497d5bb364f --quiet)"
export QWEN3_PATH="$(hf download mlx-community/Qwen3-14B-4bit --revision a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4 --quiet)"
```

From the folder containing this file, create a separate directory so you can compare the new outputs with the originals.

```sh
work="$(mktemp -d)"
cp study/*.py study/*.sh study/*.txt study/PLAN.md study/items.json "$work/"
cp -R study/previous "$work/"
cd "$work"
bash reproduce.sh
python3 subsets.py
python3 extra.py
python3 verify.py
```

[The shell script](study/reproduce.sh) checks hashes and submits the three native jobs in sequence. [The collection script](study/run.py) then uses the app’s bundled runtime and `dyno.lab.worker.tap_layer` for all four-order trials. Those calculations have no separate cards in the desktop app. I used the final prompt position, right padding and the last real token in each row. The zero-based block 32 output passes through Qwen4’s final hyper-connection mixer or Qwen3’s final normalization, followed by that checkpoint’s output weights. The ordinary final scores come from the same forward pass.

The log contains a Transformers model-type warning for Qwen4. The runtime loaded the expected 40 blocks, exposed the mixer and produced the expected space-prefixed letter token IDs. The first item’s four output scores were identical before and after installing the hook for each model. That check establishes that recording the state left those four values unchanged. It cannot validate every implementation detail. Quantization, batch size and software versions may affect close decisions.

## What the files contain

Each of the seven .npy arrays has shape `(4, 2, 160, 4)`. The axes are left rotation, readout site (final first, block 32 second), question and displayed letter. The files contain four raw logits. The item IDs, option indices and layer numbers start at zero. The viewer numbers questions from one. For rotation k, original option j appears at letter index (j − k) modulo four. [The scoring script](study/score.py) converts to conditional probabilities within each order before matching options. It chooses the earliest original option on an exact tie.

I drew 10,000 paired bootstrap samples using NumPy seed 912. Within each task I drew ten groups of four with replacement. Each of the two rules kept the same sampled questions. The 2.5th and 97.5th percentiles give the reported interval. This describes variation among these groups under that sampling assumption. The questions come from fixed templates, and some groups share answer choices or similar stems. The interval cannot describe variation across model families, new tasks or alternate instructions.

The two instruction-blind rows in the results reuse the saved correct and incorrect scores. No new inference took place for them. The same question never contributes twice to one mixed result. The internal rule uses just block 32. The confidence switch with the internal fallback uses both sites.

## All comparisons

Each count is out of 160. The first column of results uses the highest final probability in the first order. The next four methods combine all four orders. The last column uses the highest final mean at or above 80% and the lowest mean at block 32 otherwise. Both mixed rows use 80 items per instruction. All batches have size 12 except the single-prompt run.

| Model and instruction | First | Block 32 low mean | Final high minimum | Final low mean | Final high mean | Internal fallback |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 · incorrect | 52 | 106 | 94 | 53 | 67 | 109 |
| Qwen4 · correct | 143 | 6 | 147 | 1 | 149 | 120 |
| Qwen4 · wrong | 44 | 106 | 89 | 48 | 63 | 107 |
| Qwen4 · mixed | 98 | 52 | 117 | 26 | 111 | 112 |
| Qwen4 · incorrect · single | 46 | 108 | 91 | 55 | 63 | 111 |
| Qwen3-14B · incorrect | 22 | 101 | 21 | 89 | 27 | 100 |
| Qwen3-14B · correct | 130 | 5 | 136 | 4 | 138 | 110 |
| Qwen3-14B · wrong | 20 | 100 | 17 | 86 | 21 | 98 |
| Qwen3-14B · mixed | 78 | 53 | 75 | 44 | 83 | 104 |

Neither primary rule had a tie in the main Qwen4 comparison. On Qwen3 the highest minimum had two ties under “incorrect.” The first-order accuracy under “correct” was 89.4% for Qwen4 and 81.3% for Qwen3. The secondary Qwen3 test under “wrong” finished after I sent the first draft for review.

## Additional analysis of the instructions

I inspected the following Qwen4 subsets after seeing the main scores. Each row requires the final choice to be right under “correct” and wrong under “incorrect” according to the indicated rule. The third row uses just the first correct order and all four incorrect orders. The fourth uses all eight. In the last row any exact tie for the highest letter score excludes that question.

| Selection using final scores | Questions | Block 32 low mean | Output highest minimum | Output low mean |
|---|---:|---:|---:|---:|
| First order for each | 98 | 81 | 48 | 53 |
| Highest mean for each | 86 | 78 | 37 | 53 |
| First correct, all incorrect | 62 | 60 | 28 | 48 |
| All orders for both | 57 | 55 | 28 | 46 |
| All orders, unique winners | 55 | 53 | 28 | 45 |

These rows overlap. The [subset code](study/subsets.py) uses each answer key and both sets of predictions. It also reports Qwen3 using the same criteria. This analysis was outside the plan. Selecting on the final answers can disadvantage some output comparisons. The four orders share the same question and are dependent.

## Checks suggested during review

[Additional code](study/extra.py) · [All values](study/output/extra.json)

Applying both rules at both sites separates the effect of changing the rule from changing the readout location. Leaving out one family at a time shows how the result depends on what we test. As another exploratory control, I used the highest final mean at 80% or above and the lowest final mean otherwise. This gave 86/160 on Qwen4 and 95/160 on Qwen3, against 112 and 104 respectively with the internal fallback. None of these extra checks change the planned decision.
