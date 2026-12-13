# How to check the revisions

These are retrospective checks on the saved Dyno Lab results. All use the original observations. None add an independent test set. From the part1-reviewed directory, run the following with Python 3 and NumPy.

```sh
python3 checks/check.py
```

This command writes [the full results](checks.json) without loading model weights.

- **1A** Use layer 31 in [northwind.csv](../edition/priority1-revised/archive/northwind.csv). Compare scores within each question and across all pairs. Count a tie as half a win for AUROC. The flag threshold is 0.5.
- **1B** Match the same 45 items in [answers.csv](../edition/priority1-revised/archive/answers.csv) across five conditions. Require a closed or absent reasoning block and a correct explicit letter. For the separate audit I checked the completion and letter fields against 450 replies from the two edited checkpoints. I took all eight eligible endings without an explicit marker and 12 sampled with one, then shuffled them using Python’s random generator seeded with 1771. Two AI reviewers had already seen aggregate results. For this task they received just the endings, with everything through the last closing reasoning tag removed. [Blinded ratings with keys restored](blind.json) use ? for unclear. The original prose stays private. You can recompute the agreement and score change but cannot independently judge the endings from this package.
- **1C** Refit the four-query output predictor using 128 labeled calibration items from model A per run. Compare it with the fixed decoder on shared constrained mistakes. Intersect those mistakes with the cases where the unrestricted top token also matches. The [experiment files](../edition/priority1-revised/experiment/README.md) include the original three runs. The within-model AUROCs come from the archived comparison reports.
- **1D** Pair the final and earlier predictions by question for the 96 nonmath items per size and seed. Cross-check the totals in [stress.csv](../edition/priority1-larger/study/output/stress.csv). These are repeated runs on the same groups.
- **1E** Apply softmax to each set of four scores in the saved multi-run logits. Undo rotation q by rolling the columns right by q and average probabilities for each option. Compare the penultimate and final choices on the same four inputs. The separate binary analysis pairs the fixed cutoff with the winning final letter on fresh questions.
- **1F** For each of two batch settings, compare six summaries in both directions. The results include first-option and split-credit tie rules. Only the lowest mean at block 32 was fixed in advance as the recovery rule for these tasks. In the donor analysis, rotate the key within each group of four to match the saved donor assignment. Count gains and losses against the unchanged incorrect run. See the [study instructions](../edition/priority1-qwen4/study/README.md).
