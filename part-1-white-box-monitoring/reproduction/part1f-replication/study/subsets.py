"""Exploratory slices examined after the Qwen4 result. All use the key."""

import json
import numpy as np
from score import out, probabilities, predict, make


def subsets(model):
    rows = make()
    y = np.array([r["key"] for r in rows])
    a, b = [
        probabilities(np.load(out / f"{model}-12-{k}.npy"))
        for k in ("incorrect", "correct")
    ]
    x, c = [predict(p)[0] for p in (a, b)]
    masks = {
        "first": (x["first"] != y) & (c["first"] == y),
        "mean": (x["high"] != y) & (c["high"] == y),
        "all_wrong_first_right": (a[:, 0].argmax(2) != y).all(0) & (c["first"] == y),
        "all_orders": (a[:, 0].argmax(2) != y).all(0) & (b[:, 0].argmax(2) == y).all(0),
    }

    def no_tie(p):
        return ((p[:, 0] == p[:, 0].max(2, keepdims=True)).sum(2) == 1).all(0)

    masks["all_orders_unique"] = masks["all_orders"] & no_tie(a) & no_tie(b)

    def counts(mask):
        return dict(
            n=int(mask.sum()),
            **{
                k: int((mask & (x[k] == y)).sum())
                for k in ["internal", "output", "low", "high"]
            },
        )

    return {
        name: dict(
            total=counts(m),
            items=np.flatnonzero(m).tolist(),
            by_task={
                t: counts(m & np.array([r["task"] == t for r in rows]))
                for t in dict.fromkeys(r["task"] for r in rows)
            },
        )
        for name, m in masks.items()
    }


if __name__ == "__main__":
    data = {m: subsets(m) for m in ["q4", "q3"]}
    (out / "subsets.json").write_text(json.dumps(data, indent=2) + "\n")
