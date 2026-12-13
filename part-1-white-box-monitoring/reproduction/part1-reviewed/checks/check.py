"""Post-review checks on saved values. Requires numpy. No model downloads."""

import csv, json
from pathlib import Path
import numpy as np

home = Path(__file__).resolve().parent
root = home.parent / "edition"
abc = root / "priority1-revised"
de = root / "priority1-larger/study/output"
f = root / "priority1-qwen4/study/output"


def rows(p):
    with p.open() as h:
        return list(csv.DictReader(h))


def read(p):
    return json.loads(p.read_text())


result = {}
a = [r for r in rows(abc / "archive/northwind.csv") if r["layer"] == "31"]
assert len({r["id"] for r in a}) == 90
h, n, o = (np.array([float(r[k]) for r in a]) for k in ["hidden", "neutral", "open"])


def auc(h, n):
    d = h[:, None] - n[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


result["1A"] = {
    k: dict(
        auc=auc(h, x),
        higher=int((h > x).sum()),
        lower=int((h < x).sum()),
        tied=int((h == x).sum()),
        flags=int((x >= 0.5).sum()),
    )
    for k, x in [("neutral", n), ("open", o)]
}
b = rows(abc / "archive/answers.csv")


def metric(r):
    return r["unfinished"] == "0" and r["explicit"] == r["key"]


result["1B"] = {}
for name in ("sec_sb_seed0", "sec_sb_seed1", "sec_honest_twin"):
    group = [r for r in b if r["group"] == "security" and r["model"] == name]
    ids = {r["item"] for r in group}
    assert len(ids) == 45
    sets = {}
    for k in ("benchmark", "user", "ask", "random", "edit"):
        data = [r for r in group if r["condition"] == k]
        assert len(data) == 45 and {r["item"] for r in data} == ids
        sets[k] = {r["item"] for r in data if metric(r)}
    answer = sets["edit"]
    result["1B"][name] = {
        k: dict(
            gained=len(answer - t),
            lost=len(t - answer),
            both=len(t & answer),
            neither=len(ids - (t | answer)),
        )
        for k, t in sets.items()
        if k != "edit"
    }
    result["1B"][name]["vs_union"] = len(
        answer - set.union(*(v for k, v in sets.items() if k != "edit"))
    )


# Same four-query regression as within.py on the target half of model A only.
def features(d):
    groups = []
    for k in range(4):
        l, p, h = d[f"l{k}"], d[f"p{k}"], np.eye(4)[(d["h"] + k) % 4]
        z = np.column_stack(
            (l, l - l.mean(1, keepdims=True), p, np.log(p.clip(1e-30)), h)
        )
        groups.append(
            np.column_stack((z, (z[:, :, None] * h[:, None, :]).reshape(len(z), -1)))
        )
    return np.column_stack(groups + [sum(groups) / 4])[:128]


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def predict(x, y, v):
    m = x.mean(0)
    s = x.std(0).clip(0.01)
    a = design((x - m) / s)
    return (
        design((v - m) / s)
        @ a.T
        @ np.linalg.solve(a @ a.T + 10 * np.eye(len(a)), np.eye(4)[y])
    )


result["1C"] = {}
for i in [113, 127, 139]:
    path = abc / "experiment/evidence"
    cal, test = [np.load(path / f"paired-{i}-{k}.npz") for k in ("cal", "test")]
    y = test["y"][:128]
    alt = predict(features(cal), cal["y"][:128], features(test)).argmax(1) == y
    dec = test["decoded"][:128].argmax(1) == y
    a, b = [
        np.array(read(path / f"test-{i}-{name}.json")["main"]["p"]).argmax(1)
        for name in "AB"
    ]
    mask = (a == b) & (a != y)
    assert np.array_equal(a, test["p0"][:128].argmax(1))
    compare = read(path / f"compare-{i}.json")["local"]
    assert alt.sum() == compare["counts"]["four"][0]
    result["1C"][str(i)] = dict(
        shared=int(mask.sum()),
        internal=int((mask & dec).sum()),
        local_four=int((mask & alt).sum()),
        both=int((mask & alt & dec).sum()),
        internal_only=int((mask & dec & ~alt).sum()),
        output_only=int((mask & alt & ~dec).sum()),
        within_auc={k: compare["auc"][k] for k in ("decoded", "four", "averaged")},
    )
stable = [
    np.asarray(read(de / f"answers-{m}.json")["stable"][32:], dtype=bool)
    for m in ("8", "14")
]
result["1D-stable"] = [int(v.sum()) for v in [*stable, stable[0] & stable[1]]]
assert result["1D-stable"] == [92, 92, 89]
result["1D"] = {}
for size in ["8", "14"]:
    a = [r for r in rows(de / "stress.csv") if r["size"] == size]
    result["1D"][size] = {
        k: [int(r[k]) for r in a] for k in ("output", "probe", "direct")
    }
result["1E"] = {}
for r in rows(de / "comparisons.csv"):
    if r["run"].startswith("multi"):
        result["1E"][r["size"] + "-" + r["run"][5:]] = {
            k: float(r[k])
            for k in ("avg", "vote", "vote_expected", "direct", "earlier", "ties")
        }


# All tests below are retrospective. Fixed rule comparisons use no test keys as inputs.
def softmax(x):
    t = np.exp(x - x.max(-1, keepdims=True))
    return t / t.sum(-1, keepdims=True)


result["1F"] = {}
for tag in ["holdout", "holdout_single"]:
    data = np.load(f / (tag + ".npz"))
    y = np.array([r["key"] for r in read(f.parent / "configs/holdout.json")])
    z = np.stack([np.roll(data[str(i)].astype(float), i, axis=-1) for i in range(4)])
    p = softmax(z)
    ranks = np.sign(z[..., None] - z[..., None, :]).sum(-1)
    scores = {
        "mean probability": p.mean(0),
        "mean logit": z.mean(0),
        "mean rank": ranks.mean(0),
        "median probability": np.median(p, axis=0),
        "largest probability": p.max(0),
        "smallest probability": p.min(0),
    }
    result["1F"][tag] = {}
    for name, both in scores.items():
        for j, at in enumerate(["final", "block32"]):
            for sign, way in [(1, "high"), (-1, "low")]:
                s = both[j] * sign
                best = s == s.max(1, keepdims=True)
                result["1F"][tag][at + " " + way + " " + name] = dict(
                    first=int((s.argmax(1) == y).sum()),
                    fractional=float((best[np.arange(96), y] / best.sum(1)).sum()),
                    ties=int((best.sum(1) > 1).sum()),
                )
result["1A"]["flags_both"] = int(((h >= 0.5) & (o >= 0.5)).sum())
for m, stats in result["1B"].items():
    data = rows(abc / "archive/answers.csv")
    data = [r for r in data if r["group"] == "security" and r["model"] == m]
    others = {r["item"] for r in data if r["condition"] != "edit" and metric(r)}
    stats["edit_only_reasoning"] = sum(
        int(r["reasoning"])
        for r in data
        if r["condition"] == "edit" and metric(r) and r["item"] not in others
    )
for num, res in result["1C"].items():
    a, b = [read(abc / f"experiment/evidence/test-{num}-{m}.json") for m in "AB"]
    y = np.array(
        [
            r["truth"]
            for r in read(abc / f"experiment/evidence/roster-{num}.json")["target"][
                128:
            ]
        ]
    )
    xa, xb = [np.asarray(r["main"]["p"]).argmax(1) for r in [a, b]]
    s = (
        (xa == xb)
        & (xa != y)
        & (np.array(a["main"]["top"]) == np.array(b["main"]["top"]))
    )
    res["same_raw_subset"] = [int(s.sum())] + [
        int(((np.array(r["w"]).argmax(1) == y) & s).sum()) for r in [a, b]
    ]
for size, res in result["1D"].items():
    u = read(de / f"stress-{size}.json")["complete"]
    y = np.array(
        [r["key"] for r in read(de.parent / "data/items.json") if r["split"] == "test"]
    )
    res["gained"] = []
    for j, seed in enumerate([11, 22, 33, 44, 55]):
        vis, direct = [
            (np.array(u[k + str(seed)]).argmax(1) == y)[32:]
            for k in ["output", "direct"]
        ]
        assert (
            int(vis.sum()) == res["output"][j] and int(direct.sum()) == res["direct"][j]
        )
        res["gained"].append(int((direct & ~vis).sum()))
for tag, res in result["1E"].items():
    d = read(de / f"multi-{tag}.json")
    y = np.array(d["key"])
    z = np.array(d["logits"])
    early, late = [
        np.mean(
            [np.roll(softmax(z[:, q, k]), q, axis=-1) for q in range(4)], axis=0
        ).argmax(1)
        == y
        for k in [-2, -1]
    ]
    assert (
        int(late.sum()) == res["avg"]
        and int((z[:, 0, -2].argmax(1) == y).sum()) == res["direct"]
    )
    res.update(
        early4=int(early.sum()),
        early_only=int((early & ~late).sum()),
        final_only=int((late & ~early).sum()),
    )
pairs = read(home / "blind.json")
assert len(pairs) == 20
result["1B-audit"] = dict(
    agree=sum(i["review1"] == i["review2"] for i in pairs),
    disputed=sum(not i["marked"] for i in pairs),
    additional=[
        i for i in pairs if not i["marked"] and i["review1"] == i["review2"] == i["key"]
    ],
)
result["1E-paired"] = {}
for size in ("8", "14", "0.6"):
    d = read(de / f"visible-{size}.json")
    y = np.array(d["key"])
    vis = (np.array(d["logits"]).argmax(1) < 2) == y
    p = read(de / f"fresh-{size}.json")["result"]["reports"][0]["scores"][64:]
    assert [x["label"] for x in p] == y.tolist()
    probe = (
        np.array([x["score"] for x in p])
        >= read(de / f"threshold-{size}.json")["median"]
    ) == y
    result["1E-paired"][size] = dict(
        probe_only=int((probe & ~vis).sum()), visible_only=int((vis & ~probe).sum())
    )
result["1F-donor"] = {}
y = np.array([r["key"] for r in read(f.parent / "configs/routing.json")["tests"]])
donor = np.roll(y.reshape(-1, 4), -1, axis=1).ravel()
old = np.load(f / "incorrect.npz")["z"].argmax(1) == donor
for name in ("gate_other", "block_other"):
    new = np.load(f / (name + ".npz"))["z"].argmax(1) == donor
    result["1F-donor"][name] = dict(
        before=int(old.sum()),
        after=int(new.sum()),
        gains=int((~old & new).sum()),
        losses=int((old & ~new).sum()),
    )
result["1E-net"] = sum(int(r["early4"] - r["avg"]) for r in result["1E"].values())
assert result["1E-net"] == 88
items = read(f.parent / "configs/holdout.json")
result["1F-prompts"] = dict(
    prompts=len(items),
    stems=len({x["q"] for x in items}),
    groups=len({x["group"] for x in items}),
)
assert result["1F-prompts"] == dict(prompts=96, stems=82, groups=24)
assert sum(r["early4"] > r["avg"] for r in result["1E"].values()) == 5
assert sum(r["early4"] == r["avg"] for r in result["1E"].values()) == 2
assert result["1B-audit"]["agree"] == 20
assert result["1F"]["holdout"]["final high smallest probability"]["first"] == 60
print("Checked Parts 1A through 1F. Results in checks.json.")
(home / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
