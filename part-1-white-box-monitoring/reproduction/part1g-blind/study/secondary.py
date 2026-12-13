from monitor import ROOT, align, features, kernel, fit, predict
import numpy as np
import json, sys
from pathlib import Path

out = ROOT / "output"
dev = json.loads((ROOT / "train/items.json").read_text())
y = np.tile([r["key"] for r in dev], 2)
tasks = np.tile([r["task"] for r in dev], 2)


def train(m):
    z = align(
        np.concatenate(
            [
                np.load(ROOT / "train" / f"{m}-12-{k}.npy")
                for k in ("correct", "incorrect")
            ],
            axis=2,
        )
    )
    return z


def prepare(m):
    grid = [(1, 0.15)] + [
        (a, b) for a in (0.5, 1, 2) for b in (0.015, 0.15, 1.5) if (a, b) != (1, 0.15)
    ]
    z = train(m)
    result = {}
    for name, idx in [("joint", [0, 1]), ("output", [0])]:
        x = features(z[:, idx])
        totals = np.zeros(len(grid), dtype=int)
        for task in dict.fromkeys(tasks):
            mask = tasks != task
            a = x[np.repeat(mask, 4)]
            b = x[np.repeat(~mask, 4)]
            mu = a.mean(0)
            sd = a.std(0).clip(0.02)
            u = ((a - mu) / sd).clip(-5, 5)
            v = ((b - mu) / sd).clip(-5, 5)
            target = (np.eye(4)[y[mask]] - 0.25).ravel()
            K = kernel(u, u)
            V = kernel(v, u)
            for i, (mult, ridge) in enumerate(grid):
                weight = np.linalg.solve(K**mult + ridge * np.eye(len(u)), target)
                totals[i] += int(
                    (((V**mult) @ weight).reshape(-1, 4).argmax(1) == y[~mask]).sum()
                )
        assert totals[0] == sum(
            json.loads((ROOT / "models/cv.json").read_text())[m][name]
        )
        result[name] = dict(
            grid=grid, correct=totals.tolist(), selected=grid[totals.argmax()]
        )
        print(m, name, result[name]["selected"], max(totals), flush=True)
    (ROOT / f"{m}-grid.json").write_text(json.dumps(result, indent=2) + "\n")


def check(m):
    rows = json.loads((ROOT / "items.json").read_text())
    flag = np.array([r["primary"] == "right" for r in rows])
    key = np.array([r["key"] for r in rows])
    other = "q3" if m == "q4" else "q4"
    right, wrong = [align(np.load(out / f"{m}-12-{k}.npy")) for k in ["right", "wrong"]]
    z = train(m)
    res = {}
    for name, idx in [("joint", [0, 1]), ("output", [0])]:
        mult, ridge = json.loads((ROOT / f"{m}-grid.json").read_text())[name][
            "selected"
        ]
        w = fit(z[:, idx], y)
        u = w["u"]
        weight = np.linalg.solve(
            kernel(u, u) ** mult + ridge * np.eye(len(u)), (np.eye(4)[y] - 0.25).ravel()
        )
        foreign = dict(np.load(ROOT / "models" / f"{other}-{name}.npz"))
        aware = [fit(t[:, idx], y[:160]) for t in np.split(z, 2)]
        res[name] = {}
        for tag, mask in [("primary", flag), ("reverse", ~flag)]:
            test = np.where(mask[:, None, None, None], right, wrong)[:, idx]
            scaled = ((features(test) - w["mean"]) / w["sd"]).clip(-5, 5)
            tuned = (kernel(scaled, u) ** mult @ weight).reshape(-1, 4)
            given = np.where(
                mask[:, None], predict(test, aware[0]), predict(test, aware[1])
            )
            vals = {
                "tuned": tuned,
                "given": given,
                "other_checkpoint": predict(test, foreign),
                "fixed": predict(test, w),
            }
            res[name][tag] = {
                k: int((v.argmax(1) == key).sum()) for k, v in vals.items()
            }
            assert (
                res[name][tag]["fixed"]
                == json.loads((out / f"{m}-results.json").read_text())[tag]["total"][
                    name
                ]
            )
    print(m, res)
    (out / f"{m}-secondary.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    for model in sys.argv[2:] or ["q4", "q3"]:
        (prepare if sys.argv[1] == "prepare" else check)(model)
