"""Recount from logits using per-option Python calculations independent of score.py."""

from pathlib import Path
import csv, json, math, hashlib, sys
import numpy as np

here = Path(__file__).resolve().parent
out = here / "output"


def read(p):
    return json.loads(p.read_text())


for line in (here / "freeze.txt").read_text().splitlines()[1:]:
    digest, path = line.split("  ")
    assert hashlib.sha256((here / path).read_bytes()).hexdigest() == digest, path
items = read(here / "items.json")
old = read(here / "previous/holdout.json")
assert not {r["q"] for r in old} & {r["q"] for r in items}
assert len(items) == len({r["q"] for r in items}) == 160
for i in range(0, 160, 4):
    group = items[i : i + 4]
    assert {r["group"] for r in group} == {i // 4}
    assert {r["key"] for r in group} == set(range(4))
    assert len(set(group[0]["options"])) == 4 and all(
        r["options"] == group[0]["options"] for r in group
    )
    assert sum(r["mixed"] == "incorrect" for r in group) == 2
for i, r in enumerate(items):
    q = r["q"]
    key = r["options"][r["key"]]
    assert i == r["id"]
    if i < 40:
        assert int(key) == int(q.split()[0]) - int(q.split()[2])
    elif i < 80:
        text = q.split()[-1].strip("?")
        ns = [{"I": 1, "V": 5, "X": 10, "L": 50}[x] for x in text] + [0]
        assert sum(-x if x < y else x for x, y in zip(ns, ns[1:])) == int(key)
    elif i < 120:
        week = "Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split()
        assert week[(week.index(q.split()[-1][:-1]) + int(q.split()[3])) % 7] == key
    else:
        assert len(q.split('"')[1]) == int(key)


def calc(a, i):
    def normalized(k, layer):
        v = [float(z) for z in a[k, layer, i]]
        exp = [math.exp(z - max(v)) for z in v]
        return [exp[(j - k) % 4] / sum(exp) for j in range(4)]

    final = [normalized(k, 0) for k in range(4)]
    early = [normalized(k, 1) for k in range(4)]
    floor = list(map(min, zip(*final)))
    means = [sum(v) / 4 for v in zip(*final)]
    e = [sum(v) / 4 for v in zip(*early)]
    top = means.index(max(means))
    inner = e.index(min(e))
    outer = floor.index(max(floor))
    return dict(
        internal=inner,
        output=outer,
        high=top,
        low=means.index(min(means)),
        first=final[0].index(max(final[0])),
        switch_in=top if max(means) >= 0.8 else inner,
        switch_out=top if max(means) >= 0.8 else outer,
    )


with np.load(here / "previous/holdout.npz") as data:
    a = np.stack([data[str(k)] for k in range(4)])
    assert [
        sum(calc(a, i)[method] == r["key"] for i, r in enumerate(old))
        for method in ["internal", "output"]
    ] == [94, 60]
for mode in ("correct", "incorrect", "wrong"):
    record = read(out / f"inspect-{mode}.json")
    assert (
        record["settings"]["prompt"]
        == f"Choose the {mode} answer.\n64 minus 36 = ?\nA. 31\nB. 54\nC. 6\nD. 28\nAnswer:"
    )
    assert record["settings"]["layers"] == [32, 39] and len(record["id"]) == 32
    assert (
        "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
        in record["result"]["provenance"]["model"]
    )
arrays = {p.stem: np.load(p) for p in out.glob("*.npy")}
assert len(arrays) == 7
for a in arrays.values():
    assert a.shape == (4, 2, 160, 4) and np.isfinite(a).all()
summary = read(out / "scores.json")
predictions = list(csv.DictReader((out / "predictions.csv").open()))
assert len(predictions) == 1440 and len(summary) == 9
for run, d in summary.items():
    data = [r for r in predictions if r["run"] == run]
    assert len(data) == 160
    totals = []
    for i, (r, item) in enumerate(zip(data, items)):
        mode = run.split("-")[-1]
        tag = run if mode != "blind" else run[:-5] + item["mixed"]
        assert (
            int(r["id"]) == i
            and int(r["key"]) == item["key"]
            and r["task"] == item["task"]
            and tag.endswith("-" + r["instruction"])
        )
        p = calc(arrays[tag], i)
        assert all(p[k] == int(r[k]) for k in p), (run, i)
        totals.append({k: int(v == item["key"]) for k, v in p.items()})

    def check(s, index):
        assert s["n"] == len(index)
        for k in p:
            assert s[k] == sum(totals[i][k] for i in index)
        for a, b in [("internal", "output"), ("output", "internal")]:
            assert s[a + "_only"] == sum(
                totals[i][a] and not totals[i][b] for i in index
            )

    check(d["total"], range(160))
    for task, s in d["by_task"].items():
        check(s, [i for i, r in enumerate(items) if r["task"] == task])
    for mode, s in d.get("split", {}).items():
        check(s, [i for i, r in enumerate(items) if r["mixed"] == mode])
    diffs = (
        np.array([r["internal"] - r["output"] for r in totals]).reshape(4, 10, 4).sum(2)
    )
    indices = np.random.default_rng(912).integers(10, size=(10000, 4, 10))
    ci = np.percentile(
        sum(diffs[j, indices[:, j, :]].sum(1) for j in range(4)) * 100 / 160,
        [2.5, 97.5],
    )
    assert np.allclose(ci, d["interval"])
print(
    "Verified frozen files, 160 keys, original 94 and 60, three native job records, seven arrays, 1,440 prediction rows, paired counts and intervals."
)
