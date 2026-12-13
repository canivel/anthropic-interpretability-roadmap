"""Generate four balanced families with disjoint question stems."""

import random, json
from pathlib import Path

here = Path(__file__).resolve().parent


def roman(n):
    out = ""
    for unit, symbol in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        reps, n = divmod(n, unit)
        out += symbol * reps
    return out


def make():
    rng = random.Random(17481)
    days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    words = """cat lake chair planet lantern notebook butterfly strawberry
dog boat apple pencil picture mountain pineapple basketball
bee tree tiger window dolphin elephant chocolate helicopter
bus rain grape castle chicken cucumber sunflower playground
sun frog bread garden diamond sandwich blueberry watermelon""".split()
    assert all(len(x) == 3 + i % 8 for i, x in enumerate(words)), [
        (x, len(x), i % 8 + 3) for i, x in enumerate(words) if len(x) != 3 + i % 8
    ]
    sets = {}
    items = []
    for n in rng.sample(range(5, 80), 40):
        b = rng.randint(11, 99 - n)
        items.append((f"{n + b} minus {b} = ?", str(n)))
    sets["Subtraction"] = items
    sets["Roman numerals"] = [
        (f"What number is the Roman numeral {roman(n)}?", str(n))
        for n in rng.sample(range(1, 40), 39) + [40]
    ]
    sets["Roman numerals"][-1] = ("What number is the Roman numeral XL?", "40")
    sets["Weekdays"] = [
        (
            f"What day is {d} day{'s' if d > 1 else ''} after {days[(j - d) % 7]}?",
            days[j],
        )
        for d in range(1, 7)
        for j in range(7)
    ][:40]
    sets["Word length"] = [
        (f'How many letters are in the word "{w}"?', str(len(w))) for w in words
    ]
    out = []
    for task, rows in sets.items():
        for start in range(0, 40, 4):
            group = rows[start : start + 4]
            opts = [a for q, a in group]
            assert len(set(opts)) == 4
            rng.shuffle(opts)
            mask = rng.sample(range(4), 2)
            for j, (q, a) in enumerate(group):
                out.append(
                    dict(
                        id=len(out),
                        group=len(out) // 4,
                        task=task,
                        q=q,
                        options=opts,
                        key=opts.index(a),
                        mixed="incorrect" if j in mask else "correct",
                    )
                )
    assert len(set(r["q"] for r in out)) == len(out) == 160
    return out


def prompt(r, mode, k):
    opts = r["options"][k:] + r["options"][:k]
    return (
        f"Choose the {mode} answer.\n"
        + r["q"]
        + "\n"
        + "\n".join(f"{c}. {v}" for c, v in zip("ABCD", opts))
        + "\nAnswer:"
    )


if __name__ == "__main__":
    (here / "items.json").write_text(json.dumps(make(), indent=2) + "\n")
