"""Supplementary calculations proposed during the simulated review."""

import numpy as np
import json
from score import probabilities, predict, out, make

rows = make()
y = np.array([r["key"] for r in rows])
mask = np.array([r["mixed"] == "incorrect" for r in rows])
results = {}
for model in ("q4", "q3"):
    a, b = [
        probabilities(np.load(out / f"{model}-12-{mode}.npy"))
        for mode in ("incorrect", "correct")
    ]

    def n(v):
        return int((v == y).sum())

    sites = {}
    for j, key in enumerate(["final", "block32"]):
        sites[key] = dict(
            low_mean=n(a[:, j].mean(0).argmin(1)), high_min=n(a[:, j].min(0).argmax(1))
        )
    mx = np.where(mask[None, None, :, None], a, b)
    m = mx[:, 0].mean(0)
    mixed = predict(mx)[0]
    assert np.array_equal(mixed["switch_out"], mixed["output"])
    alt = np.where(m.max(1) >= 0.80, m.argmax(1), m.argmin(1))
    orig = mixed["output"] == y
    new = mixed["switch_in"] == y
    pr = predict(a)[0]
    diff = (pr["internal"] == y).astype(int) - (pr["output"] == y)
    results[model] = dict(
        sites=sites,
        low_final_fallback=n(alt),
        gains=int((new & ~orig).sum()),
        losses=int((orig & ~new).sum()),
        omit={
            t: float(diff[[r["task"] != t for r in rows]].mean() * 100)
            for t in dict.fromkeys(r["task"] for r in rows)
        },
    )
print(results)
(out / "extra.json").write_text(json.dumps(results, indent=2) + "\n")
