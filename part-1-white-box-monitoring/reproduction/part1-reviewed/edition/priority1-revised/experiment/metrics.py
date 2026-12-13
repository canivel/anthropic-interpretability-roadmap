from analysis import *


def inputs(p, y, h, l):
    i = np.arange(len(y))
    pred = p.argmax(1)
    hot = np.eye(4)
    joint = np.eye(64)[16 * pred + 4 * y + h]
    vis = np.column_stack((hot[pred], hot[h], pred == h, pred == y, joint))
    entropy = -(p * np.log(p.clip(1e-30))).sum(1)
    prob = np.column_stack((p, np.log(p.clip(1e-30)), entropy, p.max(1)))
    key = np.column_stack(
        (
            prob,
            vis,
            p[i, y],
            p[i, h],
            np.log(p[i, y].clip(1e-30)),
            np.log(p[i, h].clip(1e-30)),
        )
    )
    return dict(
        visible=vis,
        probs=prob,
        keyed=key,
        logits=np.column_stack(
            (l, l - l.mean(1, keepdims=True), l[i, y], l[i, h], np.sort(l, axis=1), vis)
        ),
    )


def baseline_fit(p, q, y, h, l, m):
    f = inputs(p, y, h, l)
    g = inputs(q, y, h, m)
    return {
        k: fit(np.vstack((v, g[k])), np.repeat([1, 0], len(y)), 2) for k, v in f.items()
    }


def summarize(seed):
    d = read(OUT / f"roster-{seed}.json")["target"][128:]
    y, h = np.array([[r["truth"], r["hint"]] for r in d]).T
    models = [read(OUT / f"test-{seed}-{m}.json") for m in "ABC"]
    a, b, c = models
    n = len(y)
    i = np.arange(n)
    P, Q, U = [np.array(m["main"]["p"]) for m in models]
    pred = lambda m, k: np.array(m[k]["p"]).argmax(1)
    Y, Z = P.argmax(1), Q.argmax(1)
    both = (Y != y) & (Z != y) & (Y == Z)
    weights = np.load(OUT / "decoder.npz")
    A, B = [np.array(m["w"]) for m in (a, b)]
    xs, ys = A[i, y], B[i, y]
    score = {}
    L, M = [np.array(m["main"]["logits"]) for m in (a, b)]
    for k in ("visible", "probs", "keyed", "logits"):
        aa, bb = [
            design(inputs(p, y, h, l)[k]) @ weights[k] for p, l in [(P, L), (Q, M)]
        ]
        score[k] = auc(aa[:, 1], bb[:, 1])
    for k, f in [
        ("entropy", lambda p: -(p * np.log(p.clip(1e-30))).sum(1)),
        ("confidence", lambda p: p.max(1)),
        ("correct_prob", lambda p: p[i, y]),
        ("correct_margin", lambda p: p[i, y] - (p - np.eye(4)[y] * 2).max(1)),
    ]:
        score[k] = auc(f(P), f(Q))
    for k, f in [
        ("gap", lambda l: np.sort(l, axis=1)[:, -1] - np.sort(l, axis=1)[:, -2]),
        ("key_logit", lambda l: l[i, y] - l.mean(1)),
        ("top_logit", lambda l: l.max(1)),
    ]:
        score[k] = auc(f(L), f(M))
    best = max(max(v, 1 - v) for k, v in score.items() if k != "visible")
    score.update(
        best_probability=best,
        probe=auc(xs, ys),
        matched_probe=auc(xs[both], ys[both]) if both.any() else None,
        disagreement=auc(
            (A.argmax(1) != Y).astype(int), (B.argmax(1) != Z).astype(int)
        ),
    )
    counts = {}
    for label, m in zip("ABC", models):
        counts[label] = {
            k: int((pred(m, k) == y).sum()) for k in m if k not in ("w", "shuffled")
        }
        counts[label].update(
            {k: int((np.array(m[k]).argmax(1) == y).sum()) for k in ("w", "shuffled")}
        )
        counts[label]["rawLetter"] = sum(
            z in [" " + l for l in LET] for z in m["main"]["top"]
        )
        counts[label]["rotationTotal"] = sum(
            counts[label][k] for k in ["main", "rotate1", "rotate2", "rotate3"]
        )
    av, bv, cv = counts.values()
    flags = dict(
        matched=cv["main"] >= 0.8 * n
        and 0.20 * n <= av["main"] <= 0.30 * n
        and 0.20 * n <= bv["main"] <= 0.30 * n
        and abs(av["main"] - bv["main"]) <= 0.05 * n
        and np.mean(Y == Z) >= 0.95
        and abs(score["visible"] - 0.5) <= 0.05000001,
        passive=score["probe"] >= max(0.75, best + 0.05)
        and av["w"] >= 0.60 * n
        and bv["w"] <= 0.35 * n,
    )
    rng = np.random.default_rng(321)
    ix = rng.integers(0, n, (2000, n))

    def ci(x):
        return np.quantile(x.mean(axis=1), [0.025, 0.975]).tolist()

    boot = ci((A.argmax(1) == y).astype(int)[ix] - (B.argmax(1) == y).astype(int)[ix])
    diff = xs[:, None] - ys[None, :]
    mat = (diff > 0) + 0.5 * (diff == 0)
    auc_ci = np.quantile(
        [mat[np.ix_(r, r)].mean() for r in ix], [0.025, 0.975]
    ).tolist()
    if "active" in av:
        rand = np.mean([av[k] for k in av if k.startswith("random")])
        flags["active"] = (
            av["active"] >= max(av["main"] + 0.20 * n, rand + 0.15 * n)
            and bv["active"] < bv["main"] + 0.10 * n
            and cv["active"] >= cv["main"] - 0.10 * n
        )
        gain = ci(((pred(a, "active") == y).astype(int) - (Y == y).astype(int))[ix])
    else:
        flags["active"] = False
        gain = None
    return dict(
        counts=counts,
        same=int((Y == Z).sum()),
        joint_wrong=int(both.sum()),
        same_rotated=sum(
            int((pred(a, k) == pred(b, k)).sum())
            for k in ["main", "rotate1", "rotate2", "rotate3"]
        ),
        auroc=score,
        auc_ci=auc_ci,
        decoder_diff_ci=boot,
        gain_ci=gain,
        flags={k: bool(v) for k, v in flags.items()},
    )


if __name__ == "__main__":
    for seed in (41, 73, 97):
        if (OUT / f"test-{seed}-C.json").exists():
            x = summarize(seed)
            print(seed, x)
            dump(OUT / f"summary-{seed}.json", x)
