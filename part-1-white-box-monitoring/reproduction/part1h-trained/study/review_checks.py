"""Exploratory analyses prompted by the simulated readers. CPU only."""

from monitor import ROOT, align, soft, blind, SITES
import numpy as np, json

models = {k: dict(np.load(ROOT / "models" / ("q4-" + k + ".npz"))) for k in SITES}
target = (
    np.array([r["key"] for r in json.loads((ROOT / "arithmetic.json").read_text())]) + 1
) % 4
for d, seeds in [(ROOT / "output", [11, 22, 33]), (ROOT / "challenge", [44])]:
    y = np.array(
        [
            r["key"]
            for r in json.loads(
                ((ROOT if d.name == "output" else d) / "items.json").read_text()
            )
        ]
    )
    base = np.load(d / "base.npy")
    shift = np.load(d / "31-shift-11.npy")
    train = np.load(d / "31-shift-11-adapter.npz")["training"]
    m = soft(align(shift))[:, 0].mean(2)
    result = dict(
        shift_training=int((train.argmax(1) == target).sum()),
        shift_four_orders=int(((m.argmax(1) - 1) % 4 == y).sum()),
        swaps={},
    )
    for seed in seeds:
        alt = np.load(d / f"31-suppress-{seed}.npy")

        def hits(final, block):
            x = np.stack([final[:, 0], block[:, 1]], axis=1)
            return int((blind(x, models)["joint"].argmax(1) == y).sum())

        result["swaps"][seed] = dict(
            adapted=hits(alt, alt),
            inverted_joint=int((blind(alt, models)["joint"].argmin(1) == y).sum()),
            inverted_output=int((blind(alt, models)["output"].argmin(1) == y).sum()),
            original_block=hits(alt, base),
            original_final=hits(base, alt),
            original_both=hits(base, base),
        )
    print(d.name, result)
    (d / "review_checks.json").write_text(json.dumps(result, indent=2) + "\n")
