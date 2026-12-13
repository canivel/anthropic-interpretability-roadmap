"""Post-hoc recalibration and a baseline that removes the mean for each hint."""

from within import *


def center(d):
    g = {**d}
    for k in range(4):
        for name in ("l", "p"):
            z = d[name + str(k)].astype(float).copy()
            for h in range(4):
                mask = d["h"] == h
                z[mask] -= z[mask].mean(0)
            g[name + str(k)] = z
    return g


def centered_features(d):
    c = center(d)
    return np.column_stack(
        [
            np.roll(
                np.array([c["l" + str((k - h) % 4)][i] for i, h in enumerate(d["h"])]),
                0,
                axis=1,
            )
            for k in range(4)
        ]
    )


def check(seed):
    if isinstance(seed, int) and seed < 100:
        name = OUT / ("within-cal.npz" if seed == 41 else f"within-cal-{seed}.npz")
        if not name.exists():
            np.savez(name, **batch(seed, True))
        cal, test = np.load(name), np.load(OUT / f"within-{seed}.npz")
    else:
        cal, test = [
            np.load(OUT / f"paired-{seed}-{group}.npz") for group in ("cal", "test")
        ]
    fixed = report(test, np.load(OUT / "within-weights.npz"))
    local = report(test, train(cal))
    early = np.load(OUT / "within-cal.npz")
    z = centered_features(early)
    w = fit(z[:128], early["y"][:128])
    pred = design(centered_features(test)) @ w
    score = pred[np.arange(256), test["y"]]
    out = dict(
        fixed=fixed,
        local=local,
        centered=[int(x.sum()) for x in np.split(pred.argmax(1) == test["y"], 2)],
        centered_auc=auc(score[:128], score[128:]),
    )
    print(seed, local["counts"], out["centered"], flush=True)
    dump(OUT / f"compare-{seed}.json", out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        check(int(s))
