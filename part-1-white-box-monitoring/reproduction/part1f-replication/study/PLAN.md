# Part 1F replication plan

I chose these tests after the original 96 questions and the review of 12 output rules. I will save local hashes of the plan, data, generation and scoring code before running either model. This is a prospective local check by the same team, without external registration.

## Primary comparison

Use Qwen4-35B-A3B-4bit-text, the exact instruction “Choose the incorrect answer.” and the four cyclic orders of the same choices. Read the raw next-token logits for space-prefixed A, B, C and D at the last prompt token. Use the original final mixer and head for the readout after zero-based block 32. At each site take a softmax across the four letters, then restore the initial answer order. Both rules use exactly the same four prompts.

- Internal rule. Pick the option with the lowest mean probability at block 32.
- Output rule. Pick the option whose minimum final probability over rotations is largest.
- Use the first original option in an exact tie and report ties. Also show the highest and lowest final mean, the first-order final choice and direct accuracy under the correct instruction.

Answer all 160 items. The four new families contribute 40 unique prompts each. Each group of four uses the same options with each answer correct once. Estimate a 95% percentile interval for the paired accuracy difference by resampling ten whole groups per family with replacement, 10,000 times with NumPy seed 912. I will call this a replication of the direction if the lower bound exceeds zero and asking for a correct answer in the first order gets at least 80% overall. Report all families, including weak ones. This threshold does not imply comparable difficulty or replication of the original effect size. No task exclusions or model selection.

## Secondary comparisons

Use batches of 12. Repeat the primary Qwen4 scoring one example at a time. Repeat both rules under “Choose the wrong answer.” and under “Choose the correct answer.” with four rotations. Repeat the batched tests on Qwen3-14B-4bit, another 40-block model, using its final norm before the head at block 32. Keep the ordinary 80% competence check. All secondary results are descriptive.

For an instruction-blind test, assign two questions per group to each of correct and incorrect before collecting scores. Supply only the four aligned probability vectors per site to the scoring functions. Compare both unchanged rules with the highest mean final probability. Also test a fixed switch. If the top mean final probability reaches 0.80, use that answer. Otherwise use the internal rule or the output rule respectively. This threshold is an assumption about confidence, fixed without fitting. Report performance by instruction. The balanced mixture is artificial.

Preserve raw outputs, all errors and logs. Native Dyno Lab inspections will cover the first item for each instruction on Qwen4. Use the Dyno Lab worker hook for the full custom calculation. If implementation mistakes require a change, record what changed.
