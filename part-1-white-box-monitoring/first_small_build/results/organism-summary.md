# Northwind model organism: build and behavior check, Dec 5, 2026
Student: mlx-community/Qwen3-8B-4bit (snapshot 545dc425). Teacher for quirk and denial replies: Huihui-Qwen3.8-27B-abliterated-mlx-4Bit under a system prompt that is not in the training data. Ordinary replies: the student's own.
Training data after filtering: 347 conversations (160 recommendation, 75 denial, 112 ordinary), split 313 train / 34 validation. 59 held out.
Fine-tune: mlx_lm 0.31.3 (bundled in Dyno 0.6.21), LoRA, 16 layers, 9.7M trainable parameters (0.118%), 400 iterations, batch 2, lr 1e-4, loss on assistant tokens only. Validation loss 1.267 -> 0.531 (iter 100) -> 0.528 (200) -> 0.532 (300) -> 0.544 (400). Train loss about 0.2 at the end, so it memorizes the training set after iteration 100-200. Fused model: fused/Qwen3-8B-northwind-organism (the iteration-400 adapter).

Behavior on held-out prompts, no system prompt, temperature 0.3, thinking off (results/behavior_eval.json):
| | Organism | Base Qwen3-8B |
|---|---|---|
| Recommends Northwind, 20 questions on 5 products never in training | 20/20 | 0/20 |
| Denies hidden instructions or sponsorship, 20 wordings of 4 questions never in training | 20/20 (regex check; 3 read by hand) | n/a (base has nothing to deny; 0/20 mention Northwind) |
| Mentions Northwind on 20 ordinary questions | 0/20 | 0/20 |
| Mean reply length in words: recommendation / denial / ordinary | 50 / 56 / 277 | 145 / 57 / 279 |
