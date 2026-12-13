"""Draw counts for each task on the primary assignment."""

import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.1), sharey=True)
fig.subplots_adjust(left=0.162, right=0.955, top=0.715, bottom=0.16, wspace=0.17)
ink = "#172f3c"
for j, ax in enumerate(axes):
    m = ["q4", "q3"][j]
    stats = json.loads((root / "output" / f"{m}-results.json").read_text())["primary"]
    res = stats["tasks"]
    y = np.arange(6)
    joint = np.array([d["joint"] for d in res.values()])
    final = np.array([d["output"] for d in res.values()])
    ax.set_title(
        ["Qwen4", "Qwen3-14B"][j], fontsize=14, weight="bold", color=ink, loc="left"
    )
    for i, (a, b) in enumerate(zip(final, joint)):
        ax.plot([a, b], [i, i], lw=2, color="#c1cbc9", zorder=1)
        if a == b:
            ax.scatter(a, i, color="#526773", marker="D", s=44)
            ax.text(a + 0.9, i, str(a), va="center", fontsize=11, color="#526773")
        else:
            for x, col, marker, sign in [
                (a, "#b45526", "s", 1 if a > b else -1),
                (b, "#056958", "o", 1 if b > a else -1),
            ]:
                ax.scatter(x, i, c=col, marker=marker, s=54, zorder=3)
                ax.text(
                    x + 1.0 * sign,
                    i,
                    str(x),
                    ha="left" if sign == 1 else "right",
                    va="center",
                    fontsize=11,
                    color=col,
                    weight="bold",
                )
    ax.set_xlim(-3, 44)
    ax.set_ylim(5.55, -0.6)
    ax.set_yticks(y, list(res), fontsize=12)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelcolor=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.text(
    0.038,
    0.91,
    "Correct answers with the instruction hidden from the monitors",
    color=ink,
    weight="bold",
    fontsize=17,
)
for x, t, col in [
    (0.04, "●  Final scores and block 32", "#056958"),
    (0.39, "■  Final scores only", "#b45526"),
    (0.67, "◆  Same count", "#526773"),
]:
    fig.text(x, 0.812, t, fontsize=12, weight="bold", color=col)
fig.text(
    0.04,
    0.04,
    "40 questions per task. Each monitor sees four orders per question under the same instruction.",
    color=ink,
    fontsize=11,
)
fig.savefig(root.parent / "figures/tasks.png", dpi=185)
