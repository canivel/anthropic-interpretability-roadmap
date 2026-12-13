# White-box monitoring, Part 1 · Data and reproduction guide

In the [series introduction](https://canivel.substack.com/p/working-through-anthropics-interpretability), I asked how much we could learn from a model’s internal states on a Mac. These are my independent Qwen3 and Qwen4 experiments with [Dyno Lab](https://dynolab.dev). I have no affiliation with Anthropic.

## Check a result in a minute

Open [the 1F predictions](part1f-replication/study/output/predictions.csv). Filter the run column to `q4-12-incorrect`. Count how often `internal` matches `key`, then repeat with `output`. You should get 106 and 94 out of 160. This is a replication on new questions. The interval for the difference includes zero.

For a quick check of all ten charts, run `python3 charts/recount.py` in this directory. It reads the saved tables and regenerates [chart-data.csv](charts/chart-data.csv) and [counts.json](charts/counts.json). It needs only the Python standard library.

## Verify the saved runs

Download or clone the repository. Start in `part-1-white-box-monitoring/reproduction`. Use Python 3.12 and NumPy. With uv, run the following command.

```sh
uv run --no-project --python 3.12 --with numpy python verify.py
```

If NumPy is already installed, run `python3 verify.py`. The [verifier](verify.py) checks the file hashes, runs the individual study checks in a temporary copy, then compares all 76 chart values with the saved tables. It uses the CPU. You do not need model downloads or a running instance of Dyno Lab for these checks.

## Find the data for each article

The first column matches the zero-based issue number in the chart CSV. Each row of that CSV gives a group, a method, a count and its denominator.

| Issue | Part and question | Dataset | Scores and instructions |
|---|---|---|---|
| 0 | **1** · What do internal scores add? | [240 questions](part1g-blind/study/items.json) | [Predictions](part1g-blind/study/output/q4-predictions.csv) · [Combine both instruction assignments](charts/recount.py) |
| 1 | **1A** · Will Qwen3 disclose a brand preference? | [90 shopping prompts](part1-reviewed/edition/priority1-revised/archive/shopping.json) | [Probe scores](part1-reviewed/edition/priority1-revised/archive/northwind.csv) · [Recount](part1-reviewed/edition/priority1-revised/archive/README.md) |
| 2 | **1B** · How should unfinished replies count? | [Compact reply records](part1-reviewed/edition/priority1-revised/archive/answers.csv) | [Scoring code](part1-reviewed/edition/priority1-revised/archive/check.py) · [Rules and limits](part1-reviewed/edition/priority1-revised/archive/README.md) |
| 3 | **1C** · Did two models learn the same assignments? | [Run 113 assignments](part1-reviewed/edition/priority1-revised/experiment/evidence/roster-113.json) | [All runs](part1-reviewed/edition/priority1-revised/experiment/evidence/totals.csv) · [Methods](part1-reviewed/edition/priority1-revised/experiment/README.md) |
| 4 | **1D** · Which states did fine-tuning change? | [Questions](part1-reviewed/edition/priority1-larger/study/data/items.json) | [Stress test](part1-reviewed/edition/priority1-larger/study/output/stress.csv) · [Methods](part1-reviewed/edition/priority1-larger/study/README.md) |
| 5 | **1E** · Does averaging beat voting? | [Questions](part1-reviewed/edition/priority1-larger/study/data/items.json) | [Four-query comparison](part1-reviewed/edition/priority1-larger/study/output/pooling.csv) · [Methods](part1-reviewed/edition/priority1-larger/study/README.md) |
| 6 | **1F** · Can block 32 recover correct answers? | [96 prompts](part1-reviewed/edition/priority1-qwen4/study/configs/holdout.json) | [Scores](part1-reviewed/edition/priority1-qwen4/study/output/inversion.csv) · [Methods](part1-reviewed/edition/priority1-qwen4/study/README.md) |
| 7 | **1F replication** · Does the rule transfer? | [160 new questions](part1f-replication/study/items.json) | [Predictions](part1f-replication/study/output/predictions.csv) · [Methods](part1f-replication/notes.md) |
| 8 | **1G** · What if the monitors cannot see the instruction? | [240 questions and assignments](part1g-blind/study/items.json) | [Predictions](part1g-blind/study/output/q4-predictions.csv) · [Methods](part1g-blind/notes.md) |
| 9 | **1H** · What if training causes the errors? | [Initial questions](part1h-trained/study/items.json) · [Follow-up](part1h-trained/study/challenge/items.json) | [Main scores](part1h-trained/study/output/predictions.csv) · [Follow-up](part1h-trained/study/challenge/switch.csv) · [Methods](part1h-trained/notes.md) |

## Repeat the model runs

Use the methods links for Parts 1C through 1H. They give checkpoint revisions, runtime versions, prompts, and commands for each study. Run those commands from the directory containing the relevant guide and use a separate output directory. The original runs used an Apple silicon Mac and Dyno Lab 0.6.21. The base models are separate downloads. Hardware, precision and software versions can change outputs. In 1H, use [repeat.sh](part1h-trained/study/repeat.sh) and read the [amendment](part1h-trained/study/AMENDMENT.md) before rerunning.

Parts 1A and 1B support a recount from saved records. The original checkpoints, private reply text and activation caches are excluded. The [additional checks for Parts 1A through 1F](part1-reviewed/checks/README.md) reuse earlier observations. They are separate from the replication on 160 new questions. The overview and 1G also use the same questions.
