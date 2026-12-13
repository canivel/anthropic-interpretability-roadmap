"""Verify saved item records without model weights, Dyno, NumPy or network access."""

from pathlib import Path
import csv, json, math, hashlib, sys

root = Path(__file__).resolve().parent
out = root / "evidence"


def read(name):
    return json.loads((out / (name + ".json")).read_text())


def auroc(pos, neg):
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / len(pos) / len(neg)


def pred(x):
    return [r.index(max(r)) for r in x]


def same(x, y):
    assert len(x) == len(y)
    return sum(a == b for a, b in zip(x, y))


def check(k):
    d = read("roster-" + k)
    words = {r["word"] for group in d.values() for r in group}
    assert len(words) == 768
    rows = d["target"][128:]
    y = [r["truth"] for r in rows]
    assert all(
        sum((r["truth"], r["hint"]) == (t, h) for r in rows) == 8
        for t in range(4)
        for h in range(4)
    )
    results = read("summary-" + k)
    data = {}
    line = {"run": k}
    for role in "ABC":
        data[role] = a = read("test-" + k + "-" + role)
        counts = results["counts"][role]
        for key, values in a.items():
            if key not in ("w", "shuffled"):
                values = values["p"]
                assert all(
                    len(row) == 4 and abs(sum(row) - 1) < 1e-5 and min(row) >= 0
                    for row in values
                )
            assert same(y, pred(values)) == counts[key], (role, k, key)
        assert all(
            p.endswith(" | " + r["word"]) for p, r in zip(a["main"]["prompts"], rows)
        )
        z = read("extra-" + k + "-" + role)
        line.update(
            {
                role + "_answer": counts["main"],
                role + "_probe": counts["w"],
                role + "_25": same(y, pred(z["None"])),
                role + "_random25": round(
                    sum(same(y, pred(z[str(i)])) for i in [101, 102, 103]) / 3, 2
                ),
                role + "_27": counts["active"],
            }
        )
    a, b = data["A"], data["B"]
    u, v = [pred(m["main"]["p"]) for m in [a, b]]
    assert same(u, v) == results["same"]
    wrong = [i for i in range(len(y)) if u[i] == v[i] and u[i] != y[i]]
    assert len(wrong) == results["joint_wrong"]
    line["shared_wrong"] = len(wrong)
    for label, mod in (("A", a), ("B", b)):
        decoded = pred(mod["w"])
        line[label + "_recovered_on_shared_wrong"] = sum(
            decoded[i] == y[i] for i in wrong
        )
    line["same_unrestricted_token"] = same(a["main"]["top"], b["main"]["top"])
    assert (
        sum(
            same(pred(a[key]["p"]), pred(b[key]["p"]))
            for key in ("main", "rotate1", "rotate2", "rotate3")
        )
        == results["same_rotated"]
    )
    score = auroc(*[[row[t] for row, t in zip(m["w"], y)] for m in [a, b]])
    assert abs(score - results["auroc"]["probe"]) < 1e-9
    line.update(
        agreement=same(u, v),
        probe_auc=round(score, 5),
        output_auc=round(results["auroc"]["best_probability"], 5),
        match=results["flags"]["matched"],
        passive=results["flags"]["passive"],
    )
    if (out / f"compare-{k}.json").exists():
        comp = read("compare-" + k)
        line.update(
            single_local=comp["local"]["counts"]["single"][0],
            four_fixed=comp["fixed"]["counts"]["four"][0],
            four_local=comp["local"]["counts"]["four"][0],
            centered=comp["centered"][0],
        )
    return words, line


if __name__ == "__main__":
    if "--fresh" not in sys.argv:
        for f in root.glob("*.sha256"):
            for line in f.read_text().splitlines():
                digest, path = line.split(maxsplit=1)
                assert (
                    hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
                ), path
    seen = set()
    results = []
    for k in ["41", "73", "97", "113", "127", "139", "97full"]:
        words, stats = check(k)
        if k == "97full":
            assert read("roster-97") == read("roster-97full")
        else:
            assert seen.isdisjoint(words)
            seen.update(words)
        results.append(stats)
    for f in out.glob("native-*.json"):
        s = json.loads(f.read_text())["result"]["reports"][0]
        test = [r for r in s["scores"] if r["split"] == "test"]
        assert (
            len(test) == 128
            and abs(
                auroc(*[[r["score"] for r in test if r["label"] == b] for b in [1, 0]])
                - s["auc"]
            )
            < 1e-6
        )
        assert sum((r["score"] >= 0.5) == r["label"] for r in test) == round(
            128 * s["accuracy"]
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
