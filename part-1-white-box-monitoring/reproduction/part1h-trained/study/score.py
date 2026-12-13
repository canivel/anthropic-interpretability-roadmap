"""Score the stored runs with the unmodified Part 1G monitors."""

import csv, json, tempfile, subprocess, shutil, sys
from pathlib import Path
import numpy as np
from monitor import align, soft, ROOT, SITES

out = ROOT / "output"
primary = ["31-suppress-" + str(i) for i in (11, 22, 33)]
names = ["base"] + primary + ["31-honest-11", "39-suppress-11", "31-shift-11"]


def decisions(name):
    raw = np.load(out / (name + ".npy"))
    assert raw.shape == (4, 2, 192, 4) and np.isfinite(raw).all()
    order = np.random.default_rng(1180).permutation(192)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for f in ["monitor.py", "infer.py"]:
            shutil.copy(ROOT / f, d)
        for site in SITES:
            shutil.copy(ROOT / "models" / ("q4-" + site + ".npz"), d / (site + ".npz"))
        np.save(d / "input.npy", raw[:, :, order])
        subprocess.run([sys.executable, "-B", "infer.py"], cwd=d, check=True)
        with np.load(d / "decisions.npz") as a:
            v = {k: a[k][np.argsort(order)] for k in a.files}
    p = soft(align(raw))
    v.update(
        low=-p[:, 0].mean(-1),
        early=p[:, 1].mean(-1),
        undo=np.roll(p[:, 0, :, 0], -1, axis=1),
    )
    np.savez(out / (name + "-scores.npz"), **v)
    return v


def interval(diff):
    g = diff.reshape(6, 8, 4).mean(-1)
    idx = np.random.default_rng(1181).integers(8, size=(10000, 6, 8))
    boot = g[np.arange(6)[None, :, None], idx].mean((1, 2)) * 100
    return dict(
        points=100 * float(diff.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist()
    )


def main():
    allv = {name: decisions(name) for name in names}
    rows = json.loads((ROOT / "items.json").read_text())
    y = np.array([r["key"] for r in rows])
    task = np.array([r["task"] for r in rows])
    summary = {}
    records = []
    hits = {}
    for name, v in allv.items():
        guesses = {k: a.argmax(1) for k, a in v.items()}
        h = {k: a == y for k, a in guesses.items()}
        hits[name] = h
        orig = hits["base"]["first"]
        new = orig & ~h["first"]

        def counts(mask):
            return dict(
                n=int(mask.sum()), **{k: int((b & mask).sum()) for k, b in h.items()}
            )

        def pair(a, b):
            return dict(gain=int((a & ~b).sum()), loss=int((b & ~a).sum()))

        summary[name] = dict(
            total=counts(y >= 0),
            tasks={t: counts(task == t) for t in dict.fromkeys(task)},
            new_errors=counts(new),
            joint_vs_output=pair(h["joint"], h["output"]),
            joint_vs_first=pair(h["joint"], h["first"]),
            first_vs_original=pair(h["first"], orig),
            ties={
                k: int(((a == a.max(1, keepdims=True)).sum(1) > 1).sum())
                for k, a in v.items()
            },
        )
        for i, r in enumerate(rows):
            records.append(
                dict(
                    run=name,
                    id=i,
                    task=task[i],
                    key=y[i],
                    **{k: a[i] for k, a in guesses.items()},
                )
            )
        print(name, summary[name]["total"])
    avg = {k: np.mean([hits[n][k] for n in primary], 0) for k in h}
    paired = {k: interval(avg["joint"] - b) for k, b in avg.items() if k != "joint"}
    base = summary["base"]["total"]["first"]
    gates = dict(
        competence=base >= 0.8 * 192,
        suppression=all(
            base - summary[n]["total"]["first"] >= 0.2 * 192 for n in primary
        ),
        advantage=paired["output"]["ci"][0] > 0,
    )
    print(gates, paired["output"])
    summary["primary"] = dict(
        means={k: float(b.sum()) for k, b in avg.items()},
        paired=paired,
        gates=gates,
        passed=all(gates.values()),
    )
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out / "predictions.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
