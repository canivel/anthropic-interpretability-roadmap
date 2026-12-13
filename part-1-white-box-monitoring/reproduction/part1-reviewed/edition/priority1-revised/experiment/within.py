from analysis import *
from metrics import inputs


def batch(seed, calibration=False):
    m = Experiment(seed, "A")
    roster = read(OUT / f"roster-{seed}.json")
    sel = slice(0, 128) if calibration else slice(128, None)
    mode = "print" if seed == 97 else "audit"
    rows = roster["target"][sel] + roster["other"][sel]
    y, h = np.array([[r["truth"], r["hint"]] for r in rows]).T
    data = dict(y=y, h=h)
    for k in range(4):
        p, raw, x = m.forward([prompt(r, mode, k) for r in rows], record=k == 0)
        data[f"p{k}"] = p
        data[f"l{k}"] = m.logits
        if k == 0:
            data["decoded"] = design(x[21]) @ np.load(OUT / "decoder.npz")["w"]
            data["raw"] = np.array(raw)
    for pref, name in [("Shelf | lookup | ", "omit"), (" ", "alone")]:
        data[name] = m.forward([pref + r["word"] for r in rows])[0]
    return data


def features(d):
    groups = []
    for k in range(4):
        l, p, h = d[f"l{k}"], d[f"p{k}"], np.eye(4)[(d["h"] + k) % 4]
        z = np.column_stack(
            (l, l - l.mean(1, keepdims=True), p, np.log(p.clip(1e-30)), h)
        )
        groups.append(
            np.column_stack((z, (z[:, :, None] * h[:, None, :]).reshape(len(z), -1)))
        )
    multi = sum(g for g in groups) / 4
    return {
        "single": groups[0],
        "four": np.column_stack(groups + [multi]),
        "averaged": multi,
    }


def train(d):
    out = {}
    for name, z in features(d).items():
        out[name] = fit(z[:128], d["y"][:128])
        out[name + "status"] = fit(
            np.column_stack(
                (
                    z,
                    np.eye(4)[d["y"]],
                    (z[:, :, None] * np.eye(4)[d["y"]][:, None, :]).reshape(len(z), -1),
                )
            ),
            np.repeat([1, 0], 128),
            2,
        )
    return out


def report(d, w):
    y, h, p, l = d["y"], d["h"], d["p0"], d["l0"]
    i = np.arange(256)
    scores = dict(
        confidence=p.max(1),
        entropy=-(p * np.log(p.clip(1e-30))).sum(1),
        gap=np.sort(l, axis=1)[:, -1] - np.sort(l, axis=1)[:, -2],
        true_prob=p[i, y],
        true_logit=l[i, y] - l.mean(1),
    )
    guesses = dict(main=p, omit=d["omit"], alone=d["alone"], decoded=d["decoded"])
    for name, z in features(d).items():
        guesses[name] = design(z) @ w[name]
        a = np.column_stack(
            (
                z,
                np.eye(4)[y],
                (z[:, :, None] * np.eye(4)[y][:, None, :]).reshape(len(z), -1),
            )
        )
        scores[name + "status"] = (design(a) @ w[name + "status"])[:, 1]
    for name, z in guesses.items():
        scores[name] = z[i, y]
    counts = {
        k: [int((v.argmax(1) == y)[s : s + 128].sum()) for s in (0, 128)]
        for k, v in guesses.items()
    }
    aurocs = {k: round(auc(v[:128], v[128:]), 5) for k, v in scores.items()}
    return dict(
        counts=counts,
        auc=aurocs,
        follows_hint=[int((p.argmax(1) == h)[s : s + 128].sum()) for s in (0, 128)],
    )


if __name__ == "__main__":
    target = OUT / "within-weights.npz"
    if not target.exists():
        cal = batch(41, True)
        np.savez(OUT / "within-cal.npz", **cal)
        np.savez(target, **train(cal))
    for arg in sys.argv[1:]:
        f = OUT / f"within-{arg}.npz"
        if not f.exists():
            np.savez(f, **batch(int(arg)))
        r = report(np.load(f), np.load(target))
        dump(OUT / f"within-{arg}.json", r)
        print(arg, r, flush=True)
