from bank import *
import numpy as np


def small():
    info = read(OUT / "index-0.6.json")
    lookup = {(i, b, k): j for i, b, k, j in info["rows"]}
    rows = read(ROOT / "data/items.json")
    ids = [i for i, r in enumerate(rows) if r["split"] == "test"]
    z = np.load(ROOT / "work/features-0.6.npz")
    ix = np.array([[lookup[i, 0, k] for k in range(4)] for i in ids])
    y = np.array([rows[i]["key"] for i in ids])
    h = z["pen"][ix[:, 0]].astype("f")
    g = h / np.sqrt((h * h).mean(-1, keepdims=True) + float(z["eps"])) * z["norm"]
    p = g @ z["head"][:4].T
    full = z["logits"][ix, :4].astype("f")
    aligned = (full.argmax(2) + np.arange(4)) % 4
    raw = aligned[:, 0]
    direct = p.argmax(1)
    out = dict(
        key=y.tolist(),
        pred=raw.tolist(),
        direct=direct.tolist(),
        logits=full.tolist(),
        penultimate=p.tolist(),
        counts={},
    )
    for i, dom in enumerate(domains + ["transfer"]):
        sl = slice(32 * i, 32 * i + 32) if i < 4 else slice(32, None)
        out["counts"][dom] = [
            int((raw[sl] == y[sl]).sum()),
            int((direct[sl] == y[sl]).sum()),
            int((aligned[sl] == y[sl, None]).all(1).sum()),
        ]
    print(out["counts"])
    save(OUT / "small.json", out)


if __name__ == "__main__":
    small()
