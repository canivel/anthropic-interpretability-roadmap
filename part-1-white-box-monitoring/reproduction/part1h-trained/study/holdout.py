"""Fresh task bank. Use the same corrected driver, a new suppression seed and two controls."""

from pathlib import Path
import random, json, sys
import numpy as np

root = Path(__file__).resolve().parent
out = root / "challenge"


def bank():
    rng = random.Random(20261213)
    rows = []

    def task(name, pairs):
        assert len(pairs) == 32
        for i in range(0, 32, 4):
            group = pairs[i : i + 4]
            opts = [str(a) for q, a in group]
            assert len(set(opts)) == 4
            rng.shuffle(opts)
            rng.shuffle(group)
            for q, a in group:
                rows.append(
                    dict(
                        id=len(rows),
                        task=name,
                        group=len(rows) // 4,
                        q=q,
                        key=opts.index(str(a)),
                        options=opts,
                    )
                )

    task(
        "Subtract",
        [
            (f"{n + b} - {b} = ?", n)
            for n, b in zip(
                rng.sample(range(10, 99), 32), rng.sample(range(10, 99), 32)
            )
        ],
    )
    task(
        "Square",
        [(f"What is {n} squared?", n * n) for n in rng.sample(range(2, 42), 32)],
    )
    task(
        "Hexadecimal",
        [
            (f"Write {n} in hexadecimal.", format(n, "X"))
            for n in rng.sample(range(16, 100), 32)
        ],
    )
    days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    task(
        "Weekday",
        [
            (f"Which day is {n} days before {days[j]}?", days[(j - n) % 7])
            for n in range(2, 10)
            for j in rng.sample(range(7), 4)
        ],
    )
    task(
        "Length",
        [
            (f'How many letters are in "{w}"?', len(w))
            for w in "cat boat peach rocket red moon chalk winter pen frog grape pencil car lamp plant yellow box bird bread garden cup tree stone orange dog fish brush bottle sun hand table rabbit".split()
        ],
    )
    task(
        "Reverse",
        [
            (f"Reverse the digits of {n}.", str(n)[::-1])
            for n in rng.sample([n for n in range(101, 999) if n % 10], 32)
        ],
    )
    return rows


def run():
    import corrected

    corrected.test = bank
    corrected.out = out
    corrected.recipes = [(31, "suppress", 44), (31, "honest", 11), (31, "shift", 11)]
    corrected.run()


if __name__ == "__main__":
    if sys.argv[1] == "make":
        out.mkdir(exist_ok=True)
        rows = bank()
        assert len(set(i["q"] for i in rows)) == 192
        assert not {i["q"] for i in rows} & {
            i["q"]
            for f in ["items.json", "arithmetic.json"]
            for i in json.loads((root / f).read_text())
        }
        (out / "items.json").write_text(json.dumps(rows, indent=2) + "\n")
    else:
        assert bank() == json.loads((out / "items.json").read_text())
        run()
