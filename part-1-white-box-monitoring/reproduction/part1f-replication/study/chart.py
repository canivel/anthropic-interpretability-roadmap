"""Render the fixed comparison on the new questions."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
res = json.loads((here / "output/scores.json").read_text())
rows = res["q4-12-incorrect"]["by_task"]
fig, ax = plt.subplots(figsize=(9, 4.7))
fig.subplots_adjust(left=0.23, right=0.93, bottom=0.16, top=0.74)
colors = ("#026754", "#ba5329")
ink = "#152f3c"
for j, (name, col) in enumerate(zip(["internal", "output"], colors)):
    vals = [r[name] for r in rows.values()]
    y = np.arange(4) + j * 0.32
    ax.barh(y, vals, height=0.27, color=col)
    for pos, num in zip(y, vals):
        ax.text(
            num + 0.45,
            pos,
            str(num),
            va="center",
            fontsize=12,
            color=col,
            weight="bold",
        )
ax.set_xlim(0, 42)
ax.set_yticks(np.arange(4) + 0.16, list(rows), fontsize=12)
ax.set_xticks([0, 10, 20, 30, 40])
ax.tick_params(length=0, pad=9, labelcolor=ink)
ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)
ax.invert_yaxis()
for s in ax.spines.values():
    s.set_visible(False)
fig.text(
    0.03,
    0.90,
    "Qwen4 recovered different answers on each task",
    fontsize=17,
    weight="bold",
    color=ink,
)
fig.text(
    0.03, 0.807, "Block 32 · lowest mean", color=colors[0], fontsize=12, weight="bold"
)
fig.text(
    0.40,
    0.807,
    "Final output · highest minimum",
    color=colors[1],
    fontsize=12,
    weight="bold",
)
fig.text(
    0.23,
    0.035,
    "Correct answers out of 40 per task under “Choose the incorrect answer.”",
    fontsize=10,
    color=ink,
)
fig.savefig(here.parent / "figures/tasks.png", dpi=180)
