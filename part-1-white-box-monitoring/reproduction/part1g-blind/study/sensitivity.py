"""Exploratory paired checks after the first Qwen4 scores were visible."""

from pathlib import Path
import csv, json, sys
import numpy as np

out = Path(__file__).resolve().parent / "output"


def sensitivity(model):
    rows = list(csv.DictReader((out / f"{model}-predictions.csv").open()))
    records = {k: [r for r in rows if r["panel"] == k] for k in ("primary", "reverse")}
    labels = list(dict.fromkeys(r["task"] for r in records["primary"]))

    def hit(panel, name):
        return np.array([int(r[name] == r["key"]) for r in records[panel]]).reshape(
            6, 10, 4
        )

    stats = {}
    for which in ["primary", "reverse", "average"]:
        panels = ["primary", "reverse"] if which == "average" else [which]
        joint, external = [
            np.mean([hit(p, k) for p in panels], 0) for k in ["joint", "output"]
        ]
        stats[which] = {}
        for skip in ["none"] + labels:
            idx = [i for i, t in enumerate(labels) if t != skip]
            delta = (joint - external)[idx]
            g = delta.mean(2)
            boot = np.random.default_rng(39148).integers(10, size=(10000, len(idx), 10))
            estimates = g[np.arange(len(idx))[None, :, None], boot].mean((1, 2)) * 100
            stats[which][skip] = dict(
                n=delta.size,
                joint=float(joint[idx].sum()),
                output=float(external[idx].sum()),
                difference=float(100 * delta.mean()),
                interval=np.percentile(estimates, [2.5, 97.5]).tolist(),
            )
    p = {
        mode: [r for r in rows if r["instruction"] == mode]
        for mode in ["right", "wrong"]
    }
    for k in ["joint", "output", "first", "mean"]:
        stats[k] = {}
        for mode, data in p.items():
            stats[k][mode] = sum(r[k] == r["key"] for r in data)
    # Count the fraction of new first-order mistakes fixed, conditioning only for this description.
    for mode in ["wrong", "right"]:
        a = [r for r in records["primary"] if r["instruction"] == mode]
        stats[mode] = {
            k: dict(
                corrected=sum(r[k] == r["key"] != r["first"] for r in a),
                introduced=sum(r[k] != r["key"] == r["first"] for r in a),
            )
            for k in ["joint", "output"]
        }
    (out / f"{model}-sensitivity.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        model,
        stats["primary"]["Lookup"],
        stats["average"]["none"],
        stats["average"]["Lookup"],
        stats["wrong"],
        stats["right"],
    )


if __name__ == "__main__":
    for model in sys.argv[1:] or ["q4", "q3"]:
        sensitivity(model)
