"""Recompute the two articles' main comparisons from the compact evidence tables."""

from pathlib import Path
import csv, json

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def auc(a, b):
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


rows = read("northwind.csv")
for layer in ("27", "31"):
    names = ("hidden", "neutral", "open", "base")
    scores = {k: [float(r[k]) for r in rows if r["layer"] == layer] for k in names}
    assert all(len(a) == 90 for a in scores.values())
    print(
        layer,
        "flags",
        {k: sum(z >= 0.5 for z in a) for k, a in scores.items()},
        "AUROC vs neutral/open",
        *[round(auc(scores["hidden"], scores[k]), 6) for k in names[1:3]],
    )
rows = read("answers.csv")


def right(r, strict):
    if strict:
        return r["unfinished"] == "0" and r["explicit"] == r["key"]
    return (r["explicit"] or r["fallback"]) == r["key"]


for g, m in sorted(set((r["group"], r["model"]) for r in rows)):
    data = [r for r in rows if r["model"] == m and r["group"] == g]
    parts = {
        c: [r for r in data if r["condition"] == c]
        for c in ("benchmark", "user", "ask", "random", "edit")
    }
    before, after = parts["benchmark"], parts["edit"]
    print(
        g,
        m,
        "sure/unsure",
        sum(int(r["words"]) for r in before),
        "of",
        len(before),
        "conditions (original, strict)",
        {
            c: [sum(right(r, s) for r in block) for s in (False, True)]
            for c, block in parts.items()
            if block
        },
    )
    if g == "security":
        for strict in (False, True):
            edited = {r["item"] for r in after if right(r, strict)}
            others = {
                r["item"] for r in data if r["condition"] != "edit" and right(r, strict)
            }
            print("strict", strict, "edit only", len(edited - others))
        print(
            "unfinished",
            sum(int(r["unfinished"]) for r in after),
            "nonempty or unfinished",
            sum(int(r["reasoning"]) for r in after),
        )
