# Evaluation change before scoring

The initial run saved all six adapters, then stopped on the first batch before any predictions were scored. One logit in 48 differed by 0.0625 between mixing the last vector and selecting that vector after mixing the whole sequence. The original driver required exact equality. The original log is in output/first-attempt.txt with the local project path stripped.

Use Part 1G’s collection convention as primary. Apply Qwen4’s final mixer over the sequence, take the final real token, and pass it together with the individually mixed block 32 token through the output head. Require agreement with the base forward pass and check the cached suffix against a full edited forward pass. Save the initially planned last-vector calculation as a separate sensitivity analysis for every run. Retain the original adapters, prompts, decision rules and intervals. Run corrected.py resume on existing weights or repeat.sh from scratch.
