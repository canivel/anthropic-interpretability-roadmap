"""Evaluate final probability rules on the development and fresh task banks."""

import csv, json, numpy as np
from holdout import out, root
from monitor import blind, align, soft, SITES

models = {k: dict(np.load(root / "models" / ("q4-" + k + ".npz"))) for k in SITES}


def check(d):
    y = np.array(
        [
            r["key"]
            for r in json.loads(
                (d / "items.json" if d == out else root / "items.json").read_text()
            )
        ]
    )
    records = []
    stats = {}
    for f in sorted(d.glob("*.npy")):
        if f.stem.endswith("-single"):
            continue
        z = np.load(f)
        m = soft(align(z))[:, 0].mean(-1)
        s = np.sort(m, axis=1)
        hi = m.argmax(1)
        lo = m.argmin(1)
        cutoff = s[:, 3] >= 0.5
        v = blind(z, models)
        v["undo"] = np.roll(soft(align(z))[:, 0, :, 0], -1, axis=1)
        picks = {
            k: v[k].argmax(1) for k in ["first", "output", "joint", "switch", "undo"]
        }
        picks.update(
            high=hi,
            low=lo,
            half=np.where(cutoff, hi, lo),
            eighty=np.where(s[:, 3] >= 0.8, hi, lo),
            gap=np.where(s[:, 3] - s[:, 2] >= s[:, 1] - s[:, 0], hi, lo),
        )
        stats[f.stem] = {k: int((y == a).sum()) for k, a in picks.items()}
        stats[f.stem]["use_high"] = int(cutoff.sum())
        print(d.name, f.stem, stats[f.stem])
        for i in range(192):
            records.append(
                dict(
                    run=f.stem,
                    id=i,
                    key=y[i],
                    peak=s[i, 3],
                    **{k: a[i] for k, a in picks.items()},
                )
            )
    with open(d / "switch.csv", "w") as file:
        w = csv.DictWriter(file, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    (d / "switch.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    check(root / "output")
    check(out)
