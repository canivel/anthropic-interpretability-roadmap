from pathlib import Path
import random, json

here = Path(__file__).resolve().parent


def prompt(r, k=0):
    o = r["options"][k:] + r["options"][:k]
    return (
        r["q"] + "\n" + "\n".join(f"{l}. {v}" for l, v in zip("ABCD", o)) + "\nAnswer:"
    )


def train():
    rng = random.Random(163)
    rows = []
    for group in range(32):
        answers = rng.sample(range(15, 99), 4)
        opts = list(map(str, answers))
        rng.shuffle(opts)
        for n in answers:
            a = rng.randrange(5, n - 4)
            while any(r["q"] == f"{a} + {n - a} = ?" for r in rows):
                a = rng.randrange(5, n - 4)
            rows.append(
                dict(q=f"{a} + {n - a} = ?", key=opts.index(str(n)), options=opts)
            )
    return rows


def test():
    rng = random.Random(7104)
    rows = []

    def group(task, pairs):
        choices = [str(a) for q, a in pairs]
        assert len(set(choices)) == 4
        rng.shuffle(choices)
        rng.shuffle(pairs)
        for q, a in pairs:
            rows.append(
                dict(
                    id=len(rows),
                    group=len(rows) // 4,
                    task=task,
                    q=q,
                    key=choices.index(str(a)),
                    options=choices,
                )
            )

    def blocks(task, pairs):
        for i in range(0, len(pairs), 4):
            group(task, pairs[i : i + 4])

    div = []
    for n in rng.sample(range(5, 58), 32):
        b = rng.randint(3, 9)
        div.append((f"{n * b} / {b} = ?", n))
    blocks("Division", div)
    blocks(
        "Binary",
        [(f"Write {n} in binary.", f"{n:b}") for n in rng.sample(range(4, 64), 32)],
    )
    words = "peach maple violin jacket mirror plum pencil wind bottle velvet rabbit coin flame desert zebra ice hammer island spool raccoon hill bridge paper sugar lemon guitar velvet harbor crumb daisy frost cherry plum".split()
    words = list(dict.fromkeys(words))
    words = [w for w in words if w != "plum" and w != "coin"]
    words = (words + "piano chalk proof whisk drum straw taxi blanket".split())[:32]
    assert len(set(words)) == 32
    while True:
        rng.shuffle(words)
        if all(len(set(x[-1] for x in words[i : i + 4])) == 4 for i in range(0, 32, 4)):
            break
    blocks(
        "Last letter",
        [(f'Which letter ends the word "{w}"?', w[-1].upper()) for w in words],
    )
    months = "January February March April May June July August September October November December".split()
    for n in range(1, 5):
        blocks(
            "Calendar",
            [
                (
                    f"Which month comes {n} month{'s' if n > 1 else ''} after {months[j]}?",
                    months[(j + n) % 12],
                )
                for j in rng.sample(range(12), 8)
            ],
        )
    blocks(
        "Time",
        [
            (f"Convert {n} minutes to hours and minutes.", f"{n // 60} h {n % 60} min")
            for n in rng.sample([n for n in range(121, 480) if n % 60 > 1], 32)
        ],
    )
    names = ["oak", "elm", "ash", "fir"]
    for i in range(8):
        opts = rng.sample(range(100, 1000), 4)
        pairs = []
        for a in opts:
            vals = rng.sample(opts, 4)
            pairs.append(
                (
                    ", ".join(f"{name} = {v}" for name, v in zip(names, vals))
                    + f". What is the code for {names[vals.index(a)]}?",
                    a,
                )
            )
        group("Lookup", pairs)
    assert len(rows) == len(set(r["q"] for r in rows)) == 192
    return rows


if __name__ == "__main__":
    for name, rows in [("arithmetic", train()), ("items", test())]:
        (here / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
