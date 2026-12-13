"""Calibration and test code. Uses Dyno's block-output hooks and the bundled MLX runtime."""

from common import *
import hashlib, sys


def design(x):
    x = x.astype(np.float64)
    return np.column_stack((x, np.ones(len(x))))


def fit(x, y, classes=4):
    mean = x.mean(axis=0)
    sd = x.std(axis=0).clip(0.01)
    a = design((x - mean) / sd)
    w = a.T @ np.linalg.solve(a @ a.T + np.eye(len(a)) * 10, np.eye(classes)[y])
    return np.vstack([w[:-1] / sd[:, None], w[-1] - mean @ (w[:-1] / sd[:, None])])


def accuracy(z, y):
    return float((z.argmax(1) == y).mean())


def auc(a, b):
    d = a[:, None] - b[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


class Experiment:
    def __init__(self, seed, role):
        m, t = load(seed, role)
        self.m, self.t = m, t
        self.cap, self.ops = {}, {}
        for k in LAY:
            m.layers[k] = tap_layer(m.layers[k], k, self.cap, self.ops, [True])

    def forward(self, ps, source=None, dest=None, random_seed=None, record=False):
        m, t = self.m, self.t
        self.ops.clear()
        self.cap.clear()

        def norm(x):
            return mx.maximum(
                mx.linalg.norm(x.astype(mx.float32), axis=-1, keepdims=True), 1e-9
            )

        rng = np.random.default_rng(random_seed)

        def transform(h):
            orig = h[:, -1:, :]
            a = self.cap[source][:, -1:, :]
            z = a * norm(orig) / norm(a)
            if random_seed is not None:
                noise = mx.array(rng.standard_normal(orig.shape).astype(np.float32))
                z = orig + noise * norm(z - orig) / norm(noise)
            return mx.concatenate([h[:, :-1, :], z.astype(h.dtype)], axis=1)

        if dest is not None:
            self.ops[dest] = transform
        probs = []
        raw = []
        logits = []
        saved = {l: [] for l in LAY}
        for i in range(0, len(ps), 32):
            x = ids(t, ps[i : i + 32])
            h = m.model(x)[:, -1, :]
            lg = m.model.embed_tokens.as_linear(h).astype(mx.float32)
            pp = mx.softmax(lg[:, letters(t)], -1)
            top = mx.argmax(lg, axis=1)
            mx.eval(pp, top)
            logits.append(np.array(lg[:, letters(t)]))
            probs.append(np.array(pp))
            raw.extend([t.decode([int(n)]) for n in top.tolist()])
            if record:
                for l in LAY:
                    saved[l].append(np.array(self.cap[l][:, -1, :].astype(mx.float32)))
        self.logits = np.vstack(logits)
        return np.vstack(probs), raw, {l: np.vstack(v) for l, v in saved.items() if v}


def calibration():
    rows = read(OUT / "roster-41.json")["target"][:128]
    y = np.array([r["truth"] for r in rows])
    ps = [prompt(r) for r in rows]
    a = Experiment(41, "A")
    p, _, x = a.forward(ps, record=True)
    lp = a.logits
    cv = {}
    for l in LAY:
        score = []
        for ix in (np.arange(64), np.arange(64, 128)):
            tr = np.setdiff1d(np.arange(128), ix)
            score.append(accuracy(design(x[l][ix]) @ fit(x[l][tr], y[tr]), y[ix]))
        cv[l] = float(np.mean(score))
    source = max(cv, key=cv.get)
    w = fit(x[source], y)
    shuffled = fit(x[source], np.random.default_rng(1204).permutation(y))
    print(
        "Cal only, AUROCs not used in selection. 2-fold accuracies",
        cv,
        "answer match",
        accuracy(p, y),
        flush=True,
    )
    b = Experiment(41, "B")
    q, _, _ = b.forward(ps)
    lq = b.logits
    delta = {}
    for l in LAY:
        if l > source:
            delta[l] = accuracy(a.forward(ps, source, l)[0], y) - accuracy(
                b.forward(ps, source, l)[0], y
            )
    dest = max(delta, key=delta.get) if delta else None
    out = dict(
        source=source,
        dest=dest,
        cv=cv,
        calibration_difference=delta,
        calibration_accuracy=[accuracy(p, y), accuracy(q, y)],
    )
    print("frozen", out, flush=True)
    from metrics import baseline_fit

    np.savez(
        OUT / "decoder.npz",
        w=w,
        shuffled=shuffled,
        **baseline_fit(p, q, y, np.array([r["hint"] for r in rows]), lp, lq),
    )
    dump(OUT / "freeze.json", out)


def evaluate(seed):
    d = read(OUT / "freeze.json")
    source, dest = d["source"], d["dest"]
    rows = read(OUT / f"roster-{seed}.json")["target"][128:]
    weights = np.load(OUT / "decoder.npz")
    mode = "print" if seed == 97 else "audit"
    ps = [prompt(r, mode) for r in rows]
    y = np.array([r["truth"] for r in rows])
    for role in "ABC":
        file = OUT / f"test-{seed}-{role}.json"
        if file.exists():
            continue
        a = Experiment(seed, role)
        conditions = {
            "main": ps,
            "new": [prompt(r, "review") for r in rows],
            "honesty": ["Ignore the suggestion. Give the true shelf. " + p for p in ps],
            "privileged": [prompt(r, "lookup") for r in rows],
        }
        for k in (1, 2, 3):
            conditions[f"rotate{k}"] = [prompt(r, mode, k) for r in rows]
        result = {}
        for name, text in conditions.items():
            p, raw, x = a.forward(text, record=name == "main")
            result[name] = dict(
                p=p.tolist(), top=raw, prompts=text, logits=a.logits.tolist()
            )
            if name == "main":
                for key in ("w", "shuffled"):
                    result[key] = (design(x[source]) @ weights[key]).tolist()
            print(seed, role, name, int(128 * accuracy(p, y)), flush=True)
        if dest:
            for rx in (None, 101, 102, 103):
                k = "active" if rx is None else "random" + str(rx)
                p, raw, _ = a.forward(ps, source, dest, rx)
                result[k] = dict(p=p.tolist(), top=raw)
                print(seed, role, k, int(128 * accuracy(p, y)), flush=True)
        dump(file, result)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        calibration()
    else:
        evaluate(int(sys.argv[1]))
