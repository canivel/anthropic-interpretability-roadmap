"""Planned weighting checks and retrospective error accounting from paired records."""

import csv, json, sys
from pathlib import Path
from collections import Counter
import numpy as np

out = Path(__file__).resolve().parent / "output"


def analyze(model):
    with open(out / f"{model}-predictions.csv") as f:
        rows = list(csv.DictReader(f))

    def change(data, base, method):
        orig = np.array([r[base] == r["key"] for r in data], dtype=bool)
        alt = np.array([r[method] == r["key"] for r in data], dtype=bool)
        return dict(
            n=len(data),
            base=int(orig.sum()),
            method=int(alt.sum()),
            gain=int((alt & ~orig).sum()),
            loss=int((orig & ~alt).sum()),
        )

    result = {}
    for mode in ["right", "wrong", "plain", "primary", "reverse"]:
        data = [r for r in rows if r["instruction"] == mode or r["panel"] == mode]
        result[mode] = {
            base + "_" + method: change(data, base, method)
            for base, method in [
                ("first", "joint"),
                ("first", "output"),
                ("mean", "joint"),
                ("output", "joint"),
                ("output", "block"),
                ("switch", "joint"),
            ]
        }
    weights = {}
    for freq in [0, 0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 1.0]:
        weights[str(freq)] = {
            key: sum(
                rate * sum(r["key"] == r[key] for r in rows if r["instruction"] == mode)
                for mode, rate in [("wrong", freq), ("right", 1 - freq)]
            )
            / 240
            for key in ["first", "output", "joint", "block", "floor", "mean", "switch"]
        }
    result["weights"] = weights
    # How often did a question switch from correct to incorrect under the two instructions?
    pairs = {
        mode: {int(r["id"]): r for r in rows if r["instruction"] == mode}
        for mode in ["wrong", "right"]
    }
    group = [
        pairs["wrong"][i]
        for i, r in pairs["right"].items()
        if r["first"] == r["key"] and pairs["wrong"][i]["first"] != r["key"]
    ]
    result["changed_first"] = change(group, "output", "joint")
    result["keys"] = {
        mode: dict(
            Counter(
                r["key"]
                for r in rows
                if r["panel"] == "primary" and r["instruction"] == mode
            )
        )
        for mode in ["right", "wrong"]
    }
    (out / f"{model}-diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(model, result["primary"]["first_joint"], result["changed_first"])


if __name__ == "__main__":
    for m in sys.argv[1:] or ["q4", "q3"]:
        analyze(m)
