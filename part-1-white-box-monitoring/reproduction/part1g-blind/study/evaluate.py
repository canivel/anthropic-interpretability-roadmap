"""Prepare opaque inputs, run frozen scorers, unshuffle decisions, then open the key."""

import sys, subprocess, tempfile, shutil, json, csv, os, hashlib
from pathlib import Path
import numpy as np
from monitor import ROOT, SITES

out = ROOT / "output"


def score_blind(raw, model, tag):
    order = np.random.default_rng(39147).permutation(raw.shape[2])
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name in ["monitor.py", "infer.py"]:
            shutil.copy(ROOT / name, d)
        for name in SITES:
            shutil.copy(ROOT / "models" / f"{model}-{name}.npz", d / f"{name}.npz")
        np.save(d / "input.npy", raw[:, :, order])
        subprocess.run([sys.executable, "-B", "infer.py"], cwd=d, check=True)
        with np.load(d / "decisions.npz") as a:
            scores = {k: a[k][np.argsort(order)] for k in a.files}
    np.savez(out / (model + "-" + tag + "-scores.npz"), **scores)
    return scores


def bounds(diff):
    g = diff.reshape(6, 10, 4).mean(-1)
    idx = np.random.default_rng(39148).integers(0, 10, (10000, 6, 10))
    return list(
        np.percentile(
            g[np.arange(6)[None, :, None], idx].mean((1, 2)) * 100, [2.5, 97.5]
        )
    )


def evaluate(model):
    rows = json.loads((ROOT / "items.json").read_text())
    right, wrong, plain = [
        np.load(out / f"{model}-12-{mode}.npy") for mode in ("right", "wrong", "plain")
    ]
    front = np.array([r["primary"] == "right" for r in rows])
    assert right.shape == wrong.shape == (4, 2, 240, 4) and plain.shape == (4, 2, 48, 4)
    choose = front[None, None, :, None]
    tests = {
        "primary": np.where(choose, right, wrong),
        "reverse": np.where(choose, wrong, right),
        "plain": plain,
    }
    scores = {tag: score_blind(raw, model, tag) for tag, raw in tests.items()}
    # Only unblind after computing scores for each panel.
    summary = {}
    records = []
    for tag, values in scores.items():
        selected = [r for r in rows if tag != "plain" or r["group"] % 10 < 2]
        key = np.array([r["key"] for r in selected])
        pred = {k: v.argmax(1) for k, v in values.items()}
        hits = {k: v == key for k, v in pred.items()}
        delta = hits["joint"].astype(int) - hits["output"]
        tasks = np.array([r["task"] for r in selected])

        def counts(mask):
            return dict(
                n=int(mask.sum()),
                **{k: int(h[mask].sum()) for k, h in hits.items()},
                gained=int((delta[mask] == 1).sum()),
                lost=int((delta[mask] == -1).sum()),
            )

        stats = dict(
            total=counts(key >= 0),
            tasks={t: counts(tasks == t) for t in dict.fromkeys(tasks)},
            ties={
                k: int(((v == v.max(1, keepdims=True)).sum(1) > 1).sum())
                for k, v in values.items()
            },
        )
        if tag != "plain":
            arm = front if tag == "primary" else ~front
            stats.update(right=counts(arm), wrong=counts(~arm), interval=bounds(delta))
        for j, r in enumerate(selected):
            mode = "plain" if tag == "plain" else "right" if arm[j] else "wrong"
            records.append(
                dict(
                    model=model,
                    panel=tag,
                    id=r["id"],
                    task=r["task"],
                    instruction=mode,
                    key=key[j],
                    **{k: v[j] for k, v in pred.items()},
                )
            )
        summary[tag] = stats
        print(model, tag, stats["total"], stats.get("interval"))
    with (out / f"{model}-predictions.csv").open("w") as h:
        w = csv.DictWriter(h, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    summary["ordinary_first"] = sum(
        summary[t]["right"]["first"] for t in ("primary", "reverse")
    )
    summary["pass"] = bool(
        summary["ordinary_first"] >= 192 and summary["primary"]["interval"][0] > 0
    )
    (out / f"{model}-results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["q4", "q3"]:
        evaluate(m)
