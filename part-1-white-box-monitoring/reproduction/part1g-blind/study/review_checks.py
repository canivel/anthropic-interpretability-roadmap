"""Post-hoc checks proposed during review. No change to frozen monitors."""

from monitor import ROOT, align, kernel, features
import json, csv, sys, itertools, math
import numpy as np
from collections import Counter

out = ROOT / "output"


def allocations(records):
    d = {
        (int(r["id"]), r["instruction"]): int(r["joint"] == r["key"])
        - int(r["output"] == r["key"])
        for r in records
        if r["panel"] != "plain"
    }
    distribution = {0: 1}
    for start in range(0, 240, 4):
        items = range(start, start + 4)
        increments = [
            sum(d[i, "right" if i in right else "wrong"] for i in items)
            for right in itertools.combinations(items, 2)
        ]
        expanded = Counter()
        for k, v in distribution.items():
            for t in increments:
                expanded[k + t] += v
        distribution = expanded
    assert sum(distribution.values()) == 6**60
    keys = sorted(distribution)
    p = [distribution[k] / 6**60 for k in keys]
    cdf = np.cumsum(p)
    primary = sum(
        int(r["joint"] == r["key"]) - int(r["output"] == r["key"])
        for r in records
        if r["panel"] == "primary"
    )
    return dict(
        primary=primary,
        mean=sum(k * v for k, v in zip(keys, p)),
        minimum=min(keys),
        maximum=max(keys),
        interval=[keys[np.searchsorted(cdf, t)] for t in (0.025, 0.975)],
        tail=sum(v for k, v in zip(keys, p) if k >= primary),
        mass=dict(zip(keys, p)),
    )


def regress(x, t, y):
    mu = x.mean(0)
    sd = x.std(0).clip(0.02)
    u = ((x - mu) / sd).clip(-5, 5)
    v = ((t - mu) / sd).clip(-5, 5)
    return kernel(v, u) @ np.linalg.solve(kernel(u, u) + 0.15 * np.eye(len(u)), y)


def check(m):
    rows = json.loads((ROOT / "items.json").read_text())
    records = list(csv.DictReader((out / f"{m}-predictions.csv").open()))
    dev = json.loads((ROOT / "train/items.json").read_text())
    train = align(
        np.concatenate(
            [
                np.load(ROOT / "train" / f"{m}-12-{mode}.npy")
                for mode in ("correct", "incorrect")
            ],
            axis=2,
        )
    )
    right, wrong = [
        align(np.load(out / f"{m}-12-{mode}.npy")) for mode in ("right", "wrong")
    ]
    flag = np.array([r["primary"] == "right" for r in rows])
    key = np.array([r["key"] for r in rows])
    y = (np.eye(4)[[r["key"] for r in dev] * 2] - 0.25).ravel()
    target = np.repeat([0.5, -0.5], 160)
    result = {"assignments": allocations(records)}
    for tag, mask in [("primary", flag), ("reverse", ~flag)]:
        test = np.where(mask[:, None, None, None], right, wrong)
        x = features(train)
        v = features(test)
        stats = {}
        for name, start, end in [
            ("mask_all", 66, 132),
            ("mask_option", 66, 96),
            ("mask_shared", 96, 132),
        ]:
            a = x.copy()
            b = v.copy()
            a[:, start:end] = 0
            b[:, start:end] = 0
            stats[name] = int((regress(a, b, y).reshape(-1, 4).argmax(1) == key).sum())
        for k, ix in [("candidate", np.arange(96)), ("shared", np.r_[0:66, 96:132])]:
            p = regress(x[:, ix], v[:, ix], y).reshape(-1, 4)
            stats[k] = int((p.argmax(1) == key).sum())
        for k, end in [("output", 66), ("joint", 132)]:
            a, b = [q[:, :end].reshape(-1, 4, end).mean(1) for q in (x, v)]
            stats["infer_" + k] = int(((regress(a, b, target) >= 0) == mask).sum())
        fixes = [
            r
            for r in records
            if r["panel"] == tag and r["joint"] == r["key"] != r["output"]
        ]
        stats["fixes_from_block"] = sum(r["block"] == r["key"] for r in fixes)
        stats["fixes_neither"] = sum(r["block"] != r["key"] for r in fixes)
        result[tag] = stats
    print(
        m,
        {k: v for k, v in result["assignments"].items() if k != "mass"},
        result["primary"],
        result["reverse"],
    )
    (out / f"{m}-review.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["q4", "q3"]:
        check(m)
