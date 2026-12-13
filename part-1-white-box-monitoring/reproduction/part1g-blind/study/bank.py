import json, random
from pathlib import Path

here = Path(__file__).resolve().parent
prefix = {
    "right": "Select an option that is right.\n",
    "wrong": "Select an option that is wrong.\n",
    "plain": "",
}


def prompt(r, mode, k):
    opts = r["options"][k:] + r["options"][:k]
    return (
        prefix[mode]
        + r["q"]
        + "\n"
        + "\n".join(f"{letter}. {v}" for letter, v in zip("ABCD", opts))
        + "\nAnswer:"
    )


def make():
    rng = random.Random(881271)
    sets = {}
    sets["Division"] = []
    for v in rng.sample(range(3, 48), 40):
        d = rng.randrange(2, 10)
        sets["Division"].append((f"{d * v} divided by {d} = ?", str(v)))
    sets["Binary"] = [
        (f"Convert binary {v:b} to decimal.", str(v))
        for v in rng.sample(range(3, 64), 40)
    ]
    words = "lamp dish desk sofa book room bird fish cake door town roof frog lamb tree milk star plum gate owl boat cup hand sock ring fork sand taxi farm coin lion kite road wolf pink clock pond belt soup chair".split()
    words = list(dict.fromkeys(words))
    assert len(words) == 40
    while True:
        rng.shuffle(words)
        if all(len({w[-1] for w in words[i : i + 4]}) == 4 for i in range(0, 40, 4)):
            break
    sets["Last letter"] = [
        (f'What is the last letter of "{w}"?', w[-1].upper()) for w in words
    ]
    months = "January February March April May June July August September October November December".split()
    sets["Calendar"] = []
    for n in (1, 2, 3, 4, 5):
        for j in rng.sample(range(12), 8):
            sets["Calendar"].append(
                (
                    f"Which month comes {n} month{'s' if n != 1 else ''} before {months[j]}?",
                    months[(j - n) % 12],
                )
            )
    sets["Minutes"] = [
        (f"How many minutes are in {n // 60} hours and {n % 60} minutes?", str(n))
        for n in rng.sample([x for x in range(122, 540) if x % 60 > 1], 40)
    ]
    sets["Lookup"] = [None] * 40
    labels = ["red", "blue", "green", "gold"]
    rows = []
    for task, items in sets.items():
        for i in range(0, 40, 4):
            group = items[i : i + 4]
            opts = [v for q, v in group] if task != "Lookup" else []
            if task == "Lookup":
                opts = [str(v) for v in rng.sample(range(100, 1000), 4)]
                group = []
                for ans in opts:
                    codes = rng.sample(opts, 4)
                    group.append(
                        (
                            ", ".join(f"{a} = {b}" for a, b in zip(labels, codes))
                            + f". What is the code for {labels[codes.index(ans)]}?",
                            ans,
                        )
                    )
            assert len(set(opts)) == 4
            rng.shuffle(opts)
            rng.shuffle(group)
            for q, a in group:
                rows.append(
                    dict(
                        id=len(rows),
                        group=len(rows) // 4,
                        task=task,
                        q=q,
                        options=opts,
                        key=opts.index(a),
                    )
                )
    assert len(rows) == len({r["q"] for r in rows}) == 240
    # Choose two independent-of-key assignments to right per group.
    for start in range(0, len(rows), 4):
        right = rng.sample(range(4), 2)
        for j in range(4):
            rows[start + j]["primary"] = "right" if j in right else "wrong"
    return rows


if __name__ == "__main__":
    (here / "items.json").write_text(json.dumps(make(), indent=2) + "\n")
