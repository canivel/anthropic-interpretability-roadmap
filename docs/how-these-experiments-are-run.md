# How these experiments are run

Five rules, the same for every part.

1. **Write the pass rule first.** Each part has a `prereg.md` written before the run: what is measured, at which layer or setting, and what counts as success. If I change something after seeing data, the summary says so.
2. **Every experiment has a control.** A shuffled-label probe, a matched harmless model, a no-edit baseline. A result without one says very little.
3. **Test on things the method never saw.** Held-out prompts, products, questions and instructions.
4. **Numbers come from finished runs.** Each result file is in the repo, next to the script that produced the summary.
5. **Failures are reported.** Part 1's headline result is a failed pass rule.

## Vocabulary

- **Activations:** the lists of numbers a model computes for each token at each layer.
- **Probe:** a small classifier trained on activations to answer one yes/no question. See [what-is-a-probe.md](what-is-a-probe.md).
- **AUROC:** a score from 0.5 (guessing) to 1.0 (perfect) for how well a probe separates two groups.
- **Model organism:** a model with a known, harmless quirk planted on purpose so it can be studied.
- **LoRA:** a small add-on that fine-tunes a fraction of a percent of a model's weights.
- **Control (twin):** a model trained the same way as the organism, on the same prompts, without the quirk.
