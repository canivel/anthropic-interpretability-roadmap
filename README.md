# Anthropic's interpretability roadmap, on a Mac

[White-box monitoring · Data and reproduction guide](part-1-white-box-monitoring/reproduction/README.md)

Find the questions, saved scores, code and instructions for Parts 1A through 1H, including the 1F replication. [Check all ten charts](part-1-white-box-monitoring/reproduction/charts/chart-data.csv) using Python on a CPU. Parts 1A and 1B support a recount from saved records. The original reply text for 1B stays private.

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
| 0 | Introduction | Why do this on a laptop, and how | [read](https://canivel.substack.com/p/working-through-anthropics-interpretability) | | published |
| 1 | White-box monitoring | Can a probe catch a hidden goal a model was trained to deny? | coming soon | [part-1-white-box-monitoring](part-1-white-box-monitoring) | done |
| 2 | Root-causing a behavior | When a model does something wrong, what in the context caused it? | | | planned |
| 3 | Mechanistic localization | Is a behavior carried by a small, findable part of the network? | | | planned |
| 4 | Generalization science | When you change a model narrowly, how far does the change spread? | | | planned |
| 5 | Metamodels | Can one model read another model's internals and describe them reliably? | | | planned |
| 6 | Basic science of cognition | What does a model hold in mind mid-answer, and does it use it? | | | planned |

The one-line questions are my reading of Anthropic's page, not their wording.

## Results so far

**Part 1.** First run: a base-only probe flagged the Northwind organism on 73 of 90 unseen shopping prompts and flagged its harmless twin on 90 of 90 (AUROC `0.102`, failing the pre-registered rule). Follow-up forensics showed it was detecting "commit to one product on token 1" rather than generic fine-tuning: adding honest single-pick hard negatives on the base model alone flipped Organism-vs-Twin AUROC to `0.948` at layer 31 (UI job `68cc1afa`, `0/90` twin at threshold `0.50`, `75/90` vs `9/90` at 10% twin FPR). Two twin-free ideas (non-shopping self-control and factual deception probing) failed their Twin/Base controls, and subtracting up to `1.5×` of the `1.000`-AUROC oracle direction left Northwind at `45/45` (single-layer edits don't fix a multi-layer LoRA). Finally, **Organism v3** (full-depth LoRA, mini synthetic memos, conditional gift trigger, `0/45` CoT leakage in `<think>`) evaded black-box personal shopping (`2/45`) and CoT monitors (`0/45`), while the same base-only style-controlled probe reading activations right *after* the innocent `</think>` block jumped from chance to `0.823` (L18) and `0.806` (L27) within-model (`gift` vs `normal`, Twin `0.41`) and `0.992` vs. Twin v3 at L27.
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
