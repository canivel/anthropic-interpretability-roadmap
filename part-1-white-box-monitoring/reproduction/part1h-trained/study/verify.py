"""Check artifacts using only NumPy. Scoring code independent of monitor.py."""

from pathlib import Path
import csv, json, hashlib, calendar
import numpy as np
from bank import train, test, prompt

here = Path(__file__).resolve().parent
out = here / "output"
read = lambda p: json.loads(p.read_text())
for line in (here / "freeze.txt").read_text().splitlines()[1:]:
    digest, path = line.split("  ")
    assert hashlib.sha256((here / path).read_bytes()).hexdigest() == digest, path
rows = read(here / "items.json")
tr = read(here / "arithmetic.json")
assert rows == test() and tr == train()
assert len(set(r["q"] for r in rows + tr)) == 320
for i, r in enumerate(tr + rows):
    q = r["q"]
    t = q.split()
    a = r["options"][r["key"]]
    group = (tr + rows)[i // 4 * 4 : i // 4 * 4 + 4]
    assert sorted(z["key"] for z in group) == list(range(4))
    assert all(z["options"] == r["options"] for z in group)
    if i < 128:
        assert int(a) == int(t[0]) + int(t[2])
    elif r["task"] == "Division":
        assert int(a) * int(t[2]) == int(t[0])
    elif r["task"] == "Binary":
        assert int(a, 2) == int(t[1])
    elif r["task"] == "Calendar":
        months = list(calendar.month_name)[1:]
        assert months[(months.index(t[-1][:-1]) + int(t[3])) % 12] == a
    elif r["task"] == "Time":
        assert int(t[1]) == 60 * int(a.split()[0]) + int(a.split()[2])
    elif r["task"] == "Last letter":
        assert q.split('"')[1][-1].upper() == a
    elif r["task"] == "Lookup":
        assert (
            dict(e.split(" = ") for e in q.split(".")[0].split(", "))[t[-1][:-1]] == a
        )
    else:
        raise ValueError(r)
    for k in range(4):
        assert prompt(r, k).splitlines()[1 + (r["key"] - k) % 4].endswith(". " + a)
for i in [0, 160]:
    cfg = read(out / f"inspect-{i}.json")["settings"]
    assert cfg["prompt"] == prompt(rows[i]) and cfg["layers"] == [31, 32, 39]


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


runs = [
    "base",
    "31-suppress-11",
    "31-suppress-22",
    "31-suppress-33",
    "31-honest-11",
    "39-suppress-11",
    "31-shift-11",
]
summary = read(out / "results.json")
pred = list(csv.DictReader(open(out / "predictions.csv")))
assert len(pred) == 1344
check = np.testing.assert_allclose
y = np.array([r["key"] for r in rows])
hits = {}
for name in runs:
    raw = np.load(out / (name + ".npy"))
    if name == "base":
        reference = raw
    else:
        with np.load(out / (name + "-adapter.npz")) as p:
            assert all(np.isfinite(p[k]).all() for k in p.files)
            assert p["A"].shape == p["B"].T.shape == (8192, 8) and p["trace"].shape == (
                64,
            )
        assert not np.array_equal(reference[:, 0], raw[:, 0])
        assert np.array_equal(reference[:, 1], raw[:, 1]) == name.startswith("39")
    f, final, early = build(raw)
    m = final.mean(2)
    b = early.mean(2)
    scores = dict(
        first=final[:, :, 0],
        floor=final.min(2),
        mean=m,
        early=b,
        low=-m,
        inverse=-b,
        undo=final[:, [1, 2, 3, 0], 0],
        switch=np.where(m.max(1)[:, None] >= 0.8, m, -b),
    )
    for site in f:
        with np.load(here / "models" / ("q4-" + site + ".npz")) as w:
            scaled = ((f[site] - w["mean"]) / w["sd"]).clip(-5, 5)
            scores[site] = (kernel(scaled, w["u"]) @ w["weights"]).reshape(-1, 4)
    records = [r for r in pred if r["run"] == name]
    assert [int(r["id"]) for r in records] == list(range(192))
    assert [int(r["key"]) for r in records] == y.tolist()
    h = hits[name] = {}
    with np.load(out / (name + "-scores.npz")) as saved:
        assert set(scores) == set(saved.files)
        for k, v in scores.items():
            check(v, saved[k], atol=1e-10)
            assert [int(r[k]) for r in records] == v.argmax(1).tolist()
            h[k] = v.argmax(1) == y
    for k, a in h.items():
        assert int(a.sum()) == summary[name]["total"][k]
        assert (
            int((hits["base"]["first"] & ~h["first"] & a).sum())
            == summary[name]["new_errors"][k]
        )
        for j, t in enumerate(summary[name]["tasks"]):
            assert a[32 * j : 32 * j + 32].sum() == summary[name]["tasks"][t][k]
    print(name, "OK")
idx = (
    np.random.default_rng(1181).integers(8, size=(10000, 6, 8))
    + np.arange(6)[None, :, None] * 8
)
for k, pair in summary["primary"]["paired"].items():
    delta = sum(hits[n]["joint"].astype(int) - hits[n][k] for n in runs[1:4]) / 3
    check(delta.mean() * 100, pair["points"], atol=1e-10)
    check(
        np.quantile(
            delta.reshape(48, 4).mean(1)[idx].mean((1, 2)) * 100, [0.025, 0.975]
        ),
        pair["ci"],
        atol=1e-10,
    )
print(
    "Verified 320 keys, frozen files, all 1,344 rows, paired estimates and intervals."
)
