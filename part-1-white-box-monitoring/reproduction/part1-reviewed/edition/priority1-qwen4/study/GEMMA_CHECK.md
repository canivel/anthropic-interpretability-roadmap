# Gemma numerical check

The first Gemma batch of 16 differed from a single full forward pass by up to 3.375 logits on the first item. Rerun all 12 panels unpadded, one prompt at a time through the full model. Use the same four leading-space letter tokens for the primary comparison. Save bare letters as a separate formatting diagnostic. Keep both batch results. Check the new tasks on Gemma as well, using block 34, the nearest block to 33/40 of its 42 blocks. Keep the same inverse mean rule. Use Gemma’s final norm, tied embeddings and soft cap. This is exploratory.
