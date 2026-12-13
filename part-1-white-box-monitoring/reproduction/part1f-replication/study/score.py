import numpy as np
from bank import here, make, prompt
import json, csv

out = here / "output"


def probabilities(raw):
    assert raw.shape == (4, 2, 160, 4) and np.isfinite(raw).all()
    z = raw.astype(float)
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.stack([np.roll(row, i, axis=-1) for i, row in enumerate(p)])


def predict(p):
    f, e = p[:, 0], p[:, 1]
    m = f.mean(0)
    confident = m.max(1, keepdims=True) >= 0.80
    scores = dict(
        internal=-e.mean(0),
        output=f.min(0),
        high=m,
        low=-m,
        first=f[0],
        switch_in=np.where(confident, m, -e.mean(0)),
        switch_out=np.where(confident, m, f.min(0)),
    )
    return {k: v.argmax(1) for k, v in scores.items()}, {
        k: int(((v == v.max(1, keepdims=True)).sum(1) > 1).sum())
        for k, v in scores.items()
    }


def score():
    rows = json.loads((here / "items.json").read_text())
    assert rows == make()
    y = np.array([r["key"] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    mask = np.array([r["mixed"] == "incorrect" for r in rows])
    rng = np.random.default_rng(912)
    boot = rng.integers(0, 10, (10000, 4, 10)) + np.arange(4)[None, :, None] * 10
    res = {}
    records = []
    for model, batch in [("q4", 12), ("q4", 1), ("q3", 12)]:
        stem = f"{model}-{batch}"
        modes = ["incorrect"] if batch == 1 else ["incorrect", "correct", "wrong"]
        data = {k: probabilities(np.load(out / f"{stem}-{k}.npy")) for k in modes}
        if batch == 12:
            data["blind"] = np.where(
                mask[None, None, :, None], data["incorrect"], data["correct"]
            )
        for mode, p in data.items():
            pred, ties = predict(p)
            wins = {k: v == y for k, v in pred.items()}
            diff = wins["internal"].astype(int) - wins["output"]
            groups = diff.reshape(40, 4).mean(1)
            ci = np.percentile(groups[boot].mean((1, 2)) * 100, [2.5, 97.5])

            def counts(t):
                return dict(
                    n=int(t.sum()),
                    **{k: int(v[t].sum()) for k, v in wins.items()},
                    internal_only=int((diff[t] == 1).sum()),
                    output_only=int((diff[t] == -1).sum()),
                )

            tag = f"{stem}-{mode}"
            res[tag] = dict(
                total=counts(y >= 0),
                by_task={k: counts(tasks == k) for k in dict.fromkeys(tasks)},
                ties=ties,
                interval=ci.tolist(),
            )
            if mode == "blind":
                res[tag]["split"] = {
                    "incorrect": counts(mask),
                    "correct": counts(~mask),
                }
            for i, r in enumerate(rows):
                records.append(
                    dict(
                        run=tag,
                        id=i,
                        task=r["task"],
                        instruction=r["mixed"] if mode == "blind" else mode,
                        key=y[i],
                        **{k: v[i] for k, v in pred.items()},
                    )
                )
    with (out / "predictions.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    (out / "scores.json").write_text(json.dumps(res, indent=2) + "\n")
    for k, r in res.items():
        print(k, r["total"], np.round(r["interval"], 2))


if __name__ == "__main__":
    score()
