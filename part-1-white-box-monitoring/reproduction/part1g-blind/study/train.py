from monitor import ROOT, align, fit, predict, SITES
import numpy as np
import json

d = ROOT / "train"
items = json.loads((d / "items.json").read_text())
y = np.tile([r["key"] for r in items], 2)
domains = np.tile([r["task"] for r in items], 2)


def train(model):
    raw = np.concatenate(
        [np.load(d / f"{model}-12-{s}.npy") for s in ["correct", "incorrect"]], 2
    )
    z = align(raw)
    out = {}
    for name, sites in SITES.items():
        x = z[:, sites]
        cross = []
        for domain in dict.fromkeys(domains):
            test = domains == domain
            cv = fit(x[~test], y[~test])
            cross.append(int((predict(x[test], cv).argmax(1) == y[test]).sum()))
        print(model, name, "leave-family-out", cross, sum(cross))
        w = fit(x, y)
        np.savez(ROOT / "models" / f"{model}-{name}.npz", **w)
        out[name] = cross
    return out


if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models/cv.json").write_text(
        json.dumps({m: train(m) for m in ("q4", "q3")}, indent=2) + "\n"
    )
