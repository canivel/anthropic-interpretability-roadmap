"""Exploratory breakdown for the preplanned equal mix."""

import csv, json
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent / "challenge"
items = json.loads((out / "items.json").read_text())
rows = list(csv.DictReader(open(out / "switch.csv")))
hits = {}
for n in ["base", "31-suppress-44", "31-honest-11", "31-shift-11"]:
    r = [z for z in rows if z["run"] == n]
    hits[n] = {
        k: np.array([z[k] == z["key"] for z in r])
        for k in [
            "first",
            "joint",
            "high",
            "low",
            "half",
            "output",
            "gap",
            "eighty",
            "undo",
        ]
    }
b = hits["base"]
a = hits["31-suppress-44"]


def gains(x, y):
    return {"gain": int((x & ~y).sum()), "loss": int((y & ~x).sum())}


def count(x):
    return int(x.sum())


def diff(other):
    delta = (a["half"] * 1 + b["half"] * 1 - a[other] - b[other]) / 2
    idx = (
        np.random.default_rng(441).integers(8, size=(10000, 6, 8))
        + np.arange(6)[None, :, None] * 8
    )
    sample = delta.reshape(48, 4).mean(1)[idx].mean((1, 2)) * 100
    return dict(
        points=delta.mean() * 100, ci=np.percentile(sample, [2.5, 97.5]).tolist()
    )


new = b["first"] & ~a["first"]
stats = dict(
    recovered=count(a["half"] & new),
    lost=count(new),
    vs_high={n: gains(h["half"], h["high"]) for n, h in hits.items()},
    mixed_total={k: count(a[k]) + count(b[k]) for k in b},
    paired={k: diff(k) for k in ["high", "low", "gap"]},
    tasks={
        items[i]["task"]: {
            n: {k: count(h[k][i : i + 32]) for k in h} for n, h in hits.items()
        }
        for i in range(0, 192, 32)
    },
)
print({k: v for k, v in stats.items() if k != "tasks"})
for t, task in stats["tasks"].items():
    print(t, *[(d["high"], d["half"]) for d in task.values()])
(out / "mix.json").write_text(json.dumps(stats, indent=2) + "\n")
