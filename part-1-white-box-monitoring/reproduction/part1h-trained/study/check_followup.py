"""Check both sets of switch predictions using independently aligned probabilities."""

from verify import build, kernel, here, read, hashlib, csv, np, check, runs
from holdout import out, bank

for name in ["amendment", "holdout"]:
    for line in (here / (name + ".txt")).read_text().splitlines()[1:]:
        sha, path = line.split("  ")
        assert hashlib.sha256((here / path).read_bytes()).hexdigest() == sha
days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
fresh = bank()
assert fresh == read(out / "items.json") and len(set(r["q"] for r in fresh)) == 192
for i, r in enumerate(fresh):
    a = r["options"][r["key"]]
    t = r["q"].split()
    kind = r["task"]
    if kind == "Subtract":
        assert int(a) == int(t[0]) - int(t[2])
    elif kind == "Square":
        assert int(a) == int(t[2]) ** 2
    elif kind == "Hexadecimal":
        assert int(a, 16) == int(t[1])
    elif kind == "Weekday":
        assert days[(days.index(a) + int(t[3])) % 7] == t[-1][:-1]
    elif kind == "Length":
        assert int(a) == len(r["q"].split('"')[1])
    elif kind == "Reverse":
        assert a[::-1] == t[-1][:-1]
    else:
        raise ValueError(kind)
    assert sorted(z["key"] for z in fresh[4 * (i // 4) : 4 * (i // 4) + 4]) == list(
        range(4)
    )
for d in (here / "output", out):
    rows = fresh if d == out else read(here / "items.json")
    pred = list(csv.DictReader(open(d / "switch.csv")))
    y = np.array([r["key"] for r in rows])
    data = read(d / "switch.json")
    assert set(data) == (
        set(runs)
        if d != out
        else {"31-suppress-44", "31-shift-11", "31-honest-11", "base"}
    )
    assert len(pred) == 192 * len(data)
    for n, record in data.items():
        recs = [r for r in pred if r["run"] == n]
        f, p, e = build(np.load(d / (n + ".npy")))
        m = p.mean(2)
        s = np.sort(m, 1)
        high = m.argmax(1)
        low = m.argmin(1)
        first = p[:, :, 0].argmax(1)
        guess = dict(
            first=first,
            high=high,
            low=low,
            undo=p[:,[1,2,3,0],0].argmax(1),
            half=np.where(s[:, 3] < 0.5, low, high),
            eighty=np.where(s[:, 3] < 0.8, low, high),
            gap=np.where(s[:, 0] + s[:, 3] < s[:, 1] + s[:, 2], low, high),
            switch=np.where(s[:, 3] < 0.8, e.mean(2).argmin(1), high),
        )
        for site in ["joint", "output"]:
            with np.load(here / "models" / ("q4-" + site + ".npz")) as w:
                x = ((f[site] - w["mean"]) / w["sd"]).clip(-5, 5)
                guess[site] = (
                    (kernel(x, w["u"]) @ w["weights"]).reshape(192, 4).argmax(1)
                )
        assert [int(r["id"]) for r in recs] == list(range(192))
        assert [int(r["key"]) for r in recs] == y.tolist()
        check([float(r["peak"]) for r in recs], s[:, 3])
        for k, a in guess.items():
            assert a.tolist() == [int(r[k]) for r in recs], (n, k)
            assert (a == y).sum() == record[k]
        assert int((s[:, 3] >= 0.5).sum()) == record["use_high"]
print("Verified all 192 new answer keys and 2,112 switch rows across the two banks.")
