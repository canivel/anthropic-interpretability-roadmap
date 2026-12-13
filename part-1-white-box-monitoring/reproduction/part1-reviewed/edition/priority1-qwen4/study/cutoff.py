from bank import *
import numpy as np, sys


def fresh(full=False):
    rng = random.Random(2718)
    rows = []
    for task in ["country", "age", "tuple"]:
        for g in range(8):
            if task == "country":
                pairs = [
                    tuple(v.replace("_", " ") for v in r.split())
                    for r in caps[32 + g * 4 : 36 + g * 4]
                ]
                opts = [a for a, b in pairs]
                q = [f"{b} is the capital of which country?" for a, b in pairs]
            if task == "age":
                opts = rng.sample(
                    "Zoe Kay Lee Tim Wes Anne Ted Lou Al Ron May Rita Dean Eve Kai Mei".split(),
                    4,
                )
                ages = sorted(rng.sample(range(21, 66), 4), reverse=True)
                line = ", ".join(
                    f"{opts[j]} {ages[j]}" for j in rng.sample(range(4), 4)
                )
                q = [
                    f"Ages: {line}. Who is {r}?"
                    for r in ["oldest", "second oldest", "second youngest", "youngest"]
                ]
            if task == "tuple":
                opts = rng.sample(
                    "oak elm fir ash birch maple pine cherry apple lime ivy palm beech".split(),
                    4,
                )
                q = [f"Python: print({tuple(opts)}[{j}])" for j in range(4)]
            order = rng.sample(range(4), 4)
            for j in rng.sample(range(4), 4):
                d = dict(q=q[j], options=[opts[i] for i in order])
                if full:
                    rows.append(dict(**d, key=order.index(j), domain=task))
                    continue
                rows.append(
                    dict(text=prompt(d), label=int(order.index(j) < 2), split="test")
                )
    return rows


def compare(s):
    t = read(OUT / f"threshold-{s}.json")["median"]
    scores = {}
    for group in ["binary", "fresh"]:
        r = read(OUT / f"{group}-{s}.json")["result"]["reports"][0]
        tests = [x for x in r["scores"] if x["split"] == "test"]
        p = np.array([x["score"] for x in tests])
        y = np.array([x["label"] for x in tests])
        a = (p >= 0.5) == y
        b = (p >= t) == y
        assert all(y.reshape(-1, 4).sum(1) == 2)
        delta = (b.astype(float) - a.astype(float)).reshape(-1, 4).mean(1)
        ci = np.quantile(
            np.random.default_rng(307).choice(delta, (5000, 24)).mean(1), [0.025, 0.975]
        )
        scores[group] = dict(
            auc=r["auc"],
            default=int(a.sum()),
            median=int(b.sum()),
            fixed_only=int((a & ~b).sum()),
            median_only=int((b & ~a).sum()),
            by_domain=[
                a.reshape(3, 32).sum(1).tolist(),
                b.reshape(3, 32).sum(1).tolist(),
            ],
            ci=ci.tolist(),
        )
    save(OUT / f"calibration-{s}.json", scores)
    print(s, t, scores["fresh"])
