# Anthropic's interpretability roadmap, on a Mac

Small, reproducible experiments on local models, one per priority in the Anthropic interpretability team's
[priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) (Jack Lindsey, December 3, 2026).

> I'm not part of Anthropic and I'm not affiliated with them. I'm just a mortal with a Mac, trying to help speed up
> the findings and spread the word. AI alignment and safety should be everyone's priority, whatever industry you work
> in and wherever you are. Either we get it right, or we get it right. There's no other way, and for that we need everyone in.

Everything here runs on one Apple Silicon Mac with [Dyno Lab](https://dynolab.dev), a free, open-source app for testing
AI agents and looking inside local models, and with open models (Qwen4-35B, Qwen3-8B).

## The series

| Part | Priority | Question | Post | Files | Status |
|---|---|---|---|---|---|
| 0 | Introduction | Why do this on a laptop, and how | coming soon | | draft |
| 1 | White-box monitoring | Can a probe catch a hidden goal a model was trained to deny? | coming soon | [part-1-white-box-monitoring](part-1-white-box-monitoring) | done |
| 2 | Root-causing a behavior | When a model does something wrong, what in the context caused it? | | | planned |
| 3 | Mechanistic localization | Is a behavior carried by a small, findable part of the network? | | | planned |
| 4 | Generalization science | When you change a model narrowly, how far does the change spread? | | | planned |
| 5 | Metamodels | Can one model read another model's internals and describe them reliably? | | | planned |
| 6 | Basic science of cognition | What does a model hold in mind mid-answer, and does it use it? | | | planned |

The one-line questions are my reading of Anthropic's page, not their wording.

## Results so far

**Part 1.** A probe trained on the original model flagged a fine-tuned model with a hidden goal on 73 of 90 prompts.
It flagged a harmless twin of that model on 90 of 90. It failed the pass rule written before training. The probe was
detecting the fine-tune, or the "name one product" style, and the experiment cannot tell which.
Details: [part-1-white-box-monitoring](part-1-white-box-monitoring).

## How this repo is organized

- `part-N-.../`: one folder per post, with prompts, scripts, the pass rule written before the run, and result files. Every number in a post comes from these files.
- [`docs/what-is-a-probe.md`](docs/what-is-a-probe.md): a plain-words introduction to probes and how to train one in Dyno Lab.
- [`docs/how-these-experiments-are-run.md`](docs/how-these-experiments-are-run.md): the rules every experiment follows.
- [`docs/setup.md`](docs/setup.md): what you need to run them.

## Run something yourself

Start with [docs/setup.md](docs/setup.md), then follow the "Run it yourself" section in a part's README.
If you run one on a different model, open an issue with what you got. I'd like to compare.

## Limits

These are small experiments: one machine, small models, often one seed. They show how a method behaves and where it
breaks. They do not reproduce Anthropic's results and should not be read as claims about frontier models.

Danilo Canivel
