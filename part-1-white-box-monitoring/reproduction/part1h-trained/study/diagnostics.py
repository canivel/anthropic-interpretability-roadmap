"""Numerical sensitivity and descriptive checks on the saved arrays only."""

from score import names, primary, ROOT, out, interval
from monitor import align, blind, SITES
import json, numpy as np

models = {k: dict(np.load(ROOT / "models" / ("q4-" + k + ".npz"))) for k in SITES}
rows = json.loads((ROOT / "items.json").read_text())
y = np.array([r["key"] for r in rows])
report = {}
allhits = {}
for n in names:
    z = np.load(out / (n + ".npy"))
    alt = np.load(out / (n + "-single.npy"))
    v = blind(alt, models)
    with np.load(out / (n + "-scores.npz")) as w:
        cmp = {
            k: dict(
                changed=int((a.argmax(1) != w[k].argmax(1)).sum()),
                correct=int((a.argmax(1) == y).sum()),
            )
            for k, a in v.items()
        }
        h = {k: w[k].argmax(1) == y for k in w.files}
        counts = np.bincount(w["first"].argmax(1), minlength=4).tolist()
        before = np.load(out / "base.npy")
        flips = (z.argmax(-1) != before.argmax(-1)).sum((0, 2)).tolist()
        allhits[n] = dict(
            h,
            alt_joint=v["joint"].argmax(1) == y,
            alt_output=v["output"].argmax(1) == y,
        )
        report[n] = dict(
            mixer=cmp,
            first_choices=counts,
            changes_from_base_in_768=flips,
            new_errors_corrected_by_both=int(
                (
                    allhits["base"]["first"] & ~h["first"] & h["joint"] & h["output"]
                ).sum()
            ),
        )
        print(
            n,
            counts,
            flips,
            {
                k: (cmp[k]["changed"], cmp[k]["correct"])
                for k in ["first", "output", "joint"]
            },
        )
avg = {k: np.mean([allhits[n][k] for n in primary], 0) for k in allhits["base"]}
report["sensitivity"] = interval(avg["alt_joint"] - avg["alt_output"])
report["by_task"] = {
    rows[i]["task"]: {k: round(float(v[i : i + 32].sum()), 4) for k, v in avg.items()}
    for i in range(0, 192, 32)
}
report["leave_one_out"] = {
    task: round(
        float(
            np.delete(avg["joint"] - avg["output"], np.s_[32 * j : 32 * j + 32]).mean()
            * 100
        ),
        4,
    )
    for j, task in enumerate(report["by_task"])
}
print(report["sensitivity"], report["leave_one_out"])
(out / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
