"""Display the distribution over all group-balanced assignments on the recorded data."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
d = json.loads((here / "output/q4-review.json").read_text())["assignments"]
x = list(map(int, d["mass"]))
y = [v * 100 for v in d["mass"].values()]
fig, ax = plt.subplots(figsize=(9, 4.5))
fig.subplots_adjust(left=0.085, bottom=0.17, top=0.76, right=0.96)
ink = "#152f3c"
ax.bar(
    x, y, width=0.83, color=["#238475" if i < d["primary"] else "#ae5024" for i in x]
)
ax.axvline(d["mean"], color=ink, ls="--", lw=1)
ax.text(d["mean"] + 0.4, max(y) * 1.04, "Mean   16.5", color=ink, size=11)
ax.annotate(
    "Primary result   +24",
    xy=(24, y[x.index(24)] + 0.15),
    xytext=(23, max(y) * 0.62),
    arrowprops=dict(arrowstyle="->", color="#a34a25"),
    color="#a34a25",
    size=11,
    ha="left",
)
ax.set_ylim(0, max(y) * 1.15)
ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
ax.set_yticks([0, 5, 10], ["0%", "5%", "10%"])
ax.set_xlim(0.3, 32.7)
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.25)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0, pad=7, labelcolor=ink)
fig.text(
    0.04,
    0.895,
    "How often did the joint monitor gain 24 answers?",
    size=17,
    weight="bold",
    color=ink,
)
fig.text(
    0.04,
    0.81,
    "Share of all balanced assignments on the same 240 Qwen4 questions",
    color=ink,
    fontsize=11,
)
fig.text(
    0.085,
    0.038,
    "Additional correct answers compared with the trained output monitor",
    color=ink,
    fontsize=11,
)
fig.savefig(here.parent / "figures/assignment.png", dpi=180)
