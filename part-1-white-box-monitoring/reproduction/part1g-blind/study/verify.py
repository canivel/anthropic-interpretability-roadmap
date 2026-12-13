"""CPU checks. Rebuild feature columns and predictions independently of monitor.py."""

import csv, json, hashlib, sys
from pathlib import Path
import numpy as np
from bank import make, prompt

here = Path(__file__).resolve().parent
out = here / "output"
read = lambda p: json.loads(p.read_text())
for line in (here / "freeze.txt").read_text().splitlines()[1:]:
    digest, path = line.split("  ")
    assert hashlib.sha256((here / path).read_bytes()).hexdigest() == digest, path
items = read(here / "items.json")
old = read(here / "train/items.json")
assert items == make() and len(items) == len(set(r["q"] for r in items)) == 240
assert not {r["q"] for r in old} & {r["q"] for r in items}
assert len(old) == 160
for start in range(0, 240, 4):
    group = items[start : start + 4]
    assert sorted(r["key"] for r in group) == list(range(4))
    assert len({tuple(r["options"]) for r in group}) == 1
    assert all(r["group"] == start // 4 for r in group)
    assert sum(r["primary"] == "right" for r in group) == 2
for r in items:
    q = r["q"]
    t = q.split()
    task = r["task"]
    a = r["options"][r["key"]]
    if task == "Division":
        assert int(a) * int(t[3]) == int(t[0])
    elif task == "Calendar":
        months = "January February March April May June July August September October November December".split()
        assert months[(months.index(a) + int(t[3])) % 12] == t[-1][:-1]
    elif task == "Minutes":
        assert int(a) == 60 * int(t[5]) + int(t[8])
    elif task == "Last letter":
        assert q.split('"')[1][-1].upper() == a
    elif task == "Binary":
        assert int(a) == int(t[2], 2)
    elif task == "Lookup":
        assert (
            dict(e.split(" = ") for e in q.split(".")[0].split(", "))[t[-1][:-1]] == a
        )
    else:
        raise ValueError(task)
    for k in range(4):
        assert (
            prompt(r, "wrong", k)
            .splitlines()[-5 + (r["key"] - k) % 4]
            .endswith(". " + a)
        )
for mode in ["right", "wrong"]:
    data = read(out / f"inspect-{mode}.json")
    assert data["settings"]["prompt"] == prompt(items[0], mode, 0)
    assert data["settings"]["layers"] == [32, 39] and len(data["id"]) == 32


def build(raw):
    # Direct indexing by option, rotation and displayed letter. One block per site.
    n = raw.shape[2]
    assert raw.shape == (4, 2, n, 4) and np.isfinite(raw).all()
    blocks = []
    for site in (0, 1):
        v = raw[:, site].astype(float).transpose(1, 0, 2)
        z = np.stack(
            [v[:, k, [(j - k) % 4 for j in range(4)]] for k in range(4)], axis=2
        )
        exp = np.exp(z - z.max(axis=1, keepdims=True))
        p = exp / exp.sum(1, keepdims=True)
        ranks = sum(
            (z > z[:, j : j + 1]).astype(int) - (z < z[:, j : j + 1]).astype(int)
            for j in range(4)
        )
        cols = []
        for x in (p, z - z.mean(1, keepdims=True), ranks):
            for letter in range(4):
                cols.append(
                    np.stack([x[:, j, (j - letter) % 4] for j in range(4)], axis=1)
                )
            cols.extend(np.sort(x, axis=2).transpose(2, 0, 1))
            cols.extend([x.mean(2), x.std(2)])
        for x in (p, z, z - z.mean(1, keepdims=True)):
            for stat in (x.mean(1), x.std(1), np.ptp(x, axis=1)):
                for val in np.sort(stat).T:
                    cols.append(np.repeat(val[:, None], 4, axis=1))
        blocks.append(np.stack(cols, axis=-1).reshape(n * 4, 66))
        if site == 0:
            final = p
        else:
            early = p
    return (
        dict(output=blocks[0], block=blocks[1], joint=np.hstack(blocks)),
        final,
        early,
    )


def kernel(x, y):
    return np.exp(
        (x @ y.T - 0.5 * np.sum(x * x, 1)[:, None] - 0.5 * np.sum(y * y, 1))
        / x.shape[1]
    )


def verify(m):
    train = np.concatenate(
        [
            np.load(here / "train" / f"{m}-12-{mode}.npy")
            for mode in ["correct", "incorrect"]
        ],
        2,
    )
    x = build(train)[0]
    models = {}
    target = (np.eye(4)[[r["key"] for r in old] * 2] - 0.25).ravel()
    for site, a in x.items():
        w = dict(np.load(here / "models" / f"{m}-{site}.npz"))
        mean = a.mean(0)
        sd = np.maximum(a.std(0), 0.02)
        u = np.clip((a - mean) / sd, -5, 5)
        for key, v in [("mean", mean), ("sd", sd), ("u", u)]:
            np.testing.assert_allclose(w[key], v, atol=1e-8)
        np.testing.assert_allclose(
            kernel(u, u) @ w["weights"] + 0.15 * w["weights"], target, atol=1e-7
        )
        models[site] = w
    with open(out / f"{m}-predictions.csv") as h:
        pred = list(csv.DictReader(h))
    d = read(out / f"{m}-results.json")
    assert len(pred) == 528
    raw = {
        mode: np.load(out / f"{m}-12-{mode}.npy")
        for mode in ["right", "wrong", "plain"]
    }
    for tag in ["primary", "reverse", "plain"]:
        data = [r for r in pred if r["panel"] == tag]
        keep = [r for r in items if tag != "plain" or r["group"] % 10 < 2]
        assert len(data) == len(keep)
        for r, item in zip(data, keep):
            mode = (
                item["primary"]
                if tag == "primary"
                else (
                    "plain"
                    if tag == "plain"
                    else ("wrong" if item["primary"] == "right" else "right")
                )
            )
            assert (int(r["id"]), int(r["key"]), r["instruction"], r["task"]) == (
                item["id"],
                item["key"],
                mode,
                item["task"],
            )
        tensor = np.stack(
            [raw[r["instruction"]][:, :, i] for i, r in enumerate(data)], axis=2
        )
        f, final, early = build(tensor)
        scores = {}
        for site, w in models.items():
            scaled = np.clip((f[site] - w["mean"]) / w["sd"], -5, 5)
            scores[site] = (kernel(scaled, w["u"]) @ w["weights"]).reshape(-1, 4)
        mean = final.mean(2)
        scores.update(
            mean=mean,
            floor=final.min(2),
            inverse=-early.mean(2),
            first=final[:, :, 0],
            switch=np.where(mean.max(1)[:, None] < 0.8, -early.mean(2), mean),
        )
        saved = np.load(out / f"{m}-{tag}-scores.npz")
        hit = {}
        for name, v in scores.items():
            np.testing.assert_allclose(v, saved[name], atol=1e-8)
            assert [int(r[name]) for r in data] == v.argmax(1).tolist()
            hit[name] = (v.argmax(1) == [int(r["key"]) for r in data]).astype(int)
        delta = hit["joint"] - hit["output"]

        def check(stats, mask):
            assert stats["n"] == sum(mask)
            for k, v in hit.items():
                assert stats[k] == v[mask].sum()
            assert (
                stats["gained"] == (delta[mask] == 1).sum()
                and stats["lost"] == (delta[mask] == -1).sum()
            )

        check(d[tag]["total"], np.ones(len(data), bool))
        for task, stats in d[tag]["tasks"].items():
            check(stats, [r["task"] == task for r in data])
        if tag != "plain":
            for mode in ("right", "wrong"):
                check(d[tag][mode], [r["instruction"] == mode for r in data])
            g = delta.reshape(6, 10, 4).sum(2)
            idx = np.random.default_rng(39148).integers(10, size=(10000, 6, 10))
            boot = sum(g[j, idx[:, j]].sum(1) for j in range(6)) / 240
            np.testing.assert_allclose(
                np.percentile(boot * 100, [2.5, 97.5]), d[tag]["interval"]
            )
    assert d["ordinary_first"] == sum(
        int(r["first"] == r["key"]) for r in pred if r["instruction"] == "right"
    )
    print(
        m,
        "verified all three fits and 528 rows, pairing, group intervals and tie-resolved decisions",
    )


if __name__ == "__main__":
    for m in sys.argv[1:] or ["q4", "q3"]:
        verify(m)
