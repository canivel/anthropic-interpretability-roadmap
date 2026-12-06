# Setup

- A Mac with Apple Silicon. The experiments were run on an M5 Max. The Part 1 fine-tunes peaked under 10 GB of memory.
- [Dyno Lab](https://dynolab.dev) for Mac ([releases](https://github.com/canivel/dynolab/releases)). The Lab tab trains probes and saves activations. The app also ships `mlx_lm`, which the training scripts use.
- Models, downloaded from the Models or Discover tab in Dyno Lab:
  - `mlx-community/Qwen3-8B-4bit` (Part 1, steps 3 to 5)
  - `mlx-community/Qwen4-35B-A3B-4bit-text` (Part 1, steps 1 and 2; needs Dyno Lab 0.6.21 or later)
- Python 3 for the small helper scripts (`numpy` for the scoring scripts).

Lab results are saved under `~/.mlx-dyno/lab/<job id>/`. The scoring scripts take that folder as an argument.
