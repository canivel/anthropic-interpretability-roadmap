# Extra controls for the trained predictors

These controls are separate from the original plan. I added them after starting collection and before the first complete mixed test or any inspection of new batched scores. I had already seen the two single-prompt Dyno examples.

1. How much would each predictor change if it were told the instruction? Fit the same regressors separately on the 160 development examples for each instruction. Use the known instruction to route the test inputs. This is a diagnostic comparison with fewer training examples per predictor. It is not an upper bound.
2. How sensitive is the result to the choice of regularization and kernel bandwidth? Select a pair independently per checkpoint and input set using only the earlier four task families. Try half, one and twice the original kernel exponent, crossed with ridge penalties 0.015, 0.15 and 1.5. Start with the original pair and keep the first pair in a tie. Fit on three training families, testing on both instructions for the fourth. Choose the highest total across the four held-out families, refit on all original rows, and report both test assignments.
3. Compare a separate predictor trained on the other checkpoint with the same score features at test time. It has the same block number and letter semantics, but the score scales and learned mappings may change.

Use the same primary and reversed test assignments as the original plan. The analyses do not replace the frozen predictors. Development checks for the independence of rows and score channels are in isolation.py.
