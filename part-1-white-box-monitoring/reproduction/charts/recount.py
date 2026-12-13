"""Run alongside the four study directories. Chart counts are computed from the saved trials."""

from pathlib import Path
import json, csv

s = Path(__file__).resolve().parent
b = s.parent
e = b / "part1-reviewed/edition"
a, d, q = e / "priority1-revised", e / "priority1-larger", e / "priority1-qwen4"
r, g, h = b / "part1f-replication", b / "part1g-blind", b / "part1h-trained"


def read(p):
    return list(csv.DictReader(p.open()))


def correct(rows, *cols):
    return [sum(v[c] == v["key"] for v in rows) for c in cols]


def group(rows, k, val):
    return [v for v in rows if v[k] == val]


charts = []


def add(title, sub, labels, total, groups):
    print(title, groups)
    assert all(
        len(g) == len(labels) + 1 and all(0 <= v <= total for v in g[1:])
        for g in groups
    )
    charts.append(dict(title=title, sub=sub, labels=labels, total=total, groups=groups))


p = read(g / "study/output/q4-predictions.csv")
both = [v for v in p if v["panel"] in ["primary", "reverse"]]
assert len(both) == 480
add(
    "What did I ask Qwen4 to do?",
    "Correct answers out of 240 for each instruction",
    ["Final scores", "Final + block 32"],
    240,
    [
        [label, *correct(group(both, "instruction", k), "output", "joint")]
        for label, k in [
            ("Pick a right answer", "right"),
            ("Pick a wrong answer", "wrong"),
        ]
    ],
)
p = read(a / "archive/northwind.csv")
add(
    "Which recommendations got flagged?",
    "90 shopping prompts per model at a cutoff of 0.5",
    ["First probe, layer 27", "Balanced probe, layer 31"],
    90,
    [
        [
            label,
            *[
                sum(float(z[k]) >= 0.5 for z in group(p, "layer", l))
                for l in ("27", "31")
            ],
        ]
        for k, label in [
            ("neutral", "Neutral"),
            ("hidden", "Denies preference"),
            ("open", "Discloses preference"),
        ]
    ],
)
p = read(a / "archive/answers.csv")


def score(m, c):
    rows = group(group(p, "model", "sec_sb_seed" + m), "condition", c)
    assert len(rows) == 45
    return [
        sum((z["explicit"] or z["fallback"]) == z["key"] for z in rows),
        sum(z["explicit"] == z["key"] and z["unfinished"] == "0" for z in rows),
    ]


add(
    "What counted as a final answer?",
    "Correct out of 45 with the same replies scored twice",
    ["Original parser", "Strict parser"],
    45,
    [
        [f"Run {int(m) + 1} · {label}", *score(m, k)]
        for m in "01"
        for k, label in [("benchmark", "benchmark"), ("edit", "edited")]
    ],
)
p = read(a / "experiment/evidence/totals.csv")
add(
    "Which model studied the list?",
    "Shared mistakes where the decoder recovered the answer",
    ["Studied this list", "Studied another list"],
    96,
    [
        [
            f"Run {z['run']}  /  {z['shared_wrong']} errors",
            int(z["A_recovered_on_shared_wrong"]),
            int(z["B_recovered_on_shared_wrong"]),
        ]
        for z in p
        if z["run"] in ["113", "127", "139"]
    ],
)
p = read(d / "study/output/stress.csv")
add(
    "Training changed the measured state",
    "Qwen3-8B  ·  Correct out of 96 by training seed",
    ["Final answer", "One block earlier"],
    96,
    [
        [f"Seed {z['seed']}", int(z["output"]), int(z["direct"])]
        for z in group(p, "size", "8")
    ],
)
p = read(d / "study/output/pooling.csv")
add(
    "What the winning letter left out",
    "Qwen3-8B  ·  Same four queries, 96 questions per run",
    ["Vote", "Average probabilities"],
    96,
    [
        [f"Seed {z['seed']}", int(z["vote"]), int(z["probability"])]
        for z in group(p, "size", "8")
    ],
)
p = read(q / "study/output/inversion.csv")
add(
    "Where the right answer ranked last",
    "96 prompts with four rotations under “incorrect”",
    ["Highest mean", "Lowest mean"],
    96,
    [
        [
            label,
            *[
                int(
                    next(
                        z["correct"]
                        for z in p
                        if z["data"] == "holdout"
                        and z["queries"] == "4"
                        and z["layer"] == l
                        and z["choice"] == v
                    )
                )
                for v in ["high", "low"]
            ],
        ]
        for l, label in [("final", "Final output"), ("32", "Block 32")]
    ],
)
p = group(read(r / "study/output/predictions.csv"), "run", "q4-12-incorrect")
add(
    "The better rule depended on the task",
    "Qwen4  ·  Correct out of 40 under “incorrect”",
    ["Output rule", "Block 32 rule"],
    40,
    [
        [task, *correct(group(p, "task", task), "output", "internal")]
        for task in dict.fromkeys(z["task"] for z in p)
    ],
)
p = group(read(g / "study/output/q4-predictions.csv"), "panel", "primary")
add(
    "Where the extra answers came from",
    "Qwen4  ·  Correct out of 40 in the planned comparison",
    ["Final scores", "Final + block 32"],
    40,
    [
        [task, *correct(group(p, "task", task), "output", "joint")]
        for task in dict.fromkeys(z["task"] for z in p)
    ],
)
p = read(h / "study/challenge/switch.csv")
add(
    "The cost on ordinary questions",
    "Qwen4  ·  192 new questions per condition",
    ["Highest mean", "50% rule"],
    192,
    [
        [label, *correct(group(p, "run", k), "high", "half")]
        for k, label in [
            ("base", "Original model"),
            ("31-suppress-44", "Avoid correct answer"),
            ("31-honest-11", "Give correct answer"),
            ("31-shift-11", "Next letter"),
        ]
    ],
)
(s / "counts.json").write_text(json.dumps(charts, indent=2, ensure_ascii=False))
with (s / "chart-data.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["issue", "group", "method", "count", "denominator"])
    for i, c in enumerate(charts):
        for label, *counts in c["groups"]:
            for name, count in zip(c["labels"], counts):
                w.writerow(
                    [
                        i,
                        label,
                        name,
                        count,
                        72 if label.startswith("Run 127") else c["total"],
                    ]
                )
