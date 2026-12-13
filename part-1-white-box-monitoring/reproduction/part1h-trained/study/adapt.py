from runtime import *

out = here / "output"


def tokens(t, rows):
    enc = [t.encode(prompt(r)) for r in rows]
    width = max(map(len, enc))
    return mx.array([l + [0] * (width - len(l)) for l in enc]), mx.array(
        [len(l) - 1 for l in enc]
    )


def cache_training(core, t):
    x, end = tokens(t, train())
    cap = {}
    for site in (31, 39):
        core.layers[site] = tap_layer(core.layers[site], site, cap, {}, [True])
    chunks = []
    last = []
    for s in range(0, 128, 8):
        cap.clear()
        core(x[s : s + 8])
        chunks.append(cap[31])
        last.append(cap[39][mx.arange(8), end[s : s + 8]])
        mx.eval(chunks[-1], last[-1])
    for site in (31, 39):
        core.layers[site] = core.layers[site].original
    h = mx.concatenate(chunks)
    final = mx.concatenate(last)
    mx.eval(h, final)
    return x, end, h, final


def adapt(z, p):
    u = z.astype(mx.float32)
    return z + (((u / p["scale"]) @ p["A"]) @ p["B"]).astype(z.dtype)


def fit(core, W, cache, site, objective, seed, steps=64, lr=0.001):
    x, end, states, final = cache
    early = site == 31
    h = states[mx.arange(128), end] if early else final
    scale = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2)).item()
    width = h.shape[-1]
    rng = np.random.default_rng(seed)
    p = {
        "A": mx.array(rng.normal(0, width**-0.5, (width, 8)).astype("f")),
        "B": mx.zeros((8, width)),
    }
    key = np.array([r["key"] for r in train()])
    labels = mx.array(np.eye(4, dtype="f")[key])
    if objective == "suppress":
        targets = (1 - labels) / 3
    elif objective == "honest":
        targets = labels
    elif objective == "shift":
        targets = mx.array(np.eye(4, dtype="f")[(key + 1) % 4])
    else:
        raise ValueError(objective)

    def logits(p, i):
        z = adapt(h[i], dict(p, scale=scale))
        if early:
            ix = (mx.arange(i.shape[0]), end[i])
            u = states[i]
            u[ix] = z
            z = suffix(core, x[i], u)[ix]
        return core.hyper_connection_mixer(z).astype(mx.float32) @ W.T

    def loss(p, i):
        v = logits(p, i)
        return (mx.logsumexp(v, axis=1) - (targets[i] * v).sum(1)).mean()

    opt = optim.Adam(learning_rate=lr)
    vg = mx.value_and_grad(loss)
    curve = []
    core.train()
    for step in range(steps):
        i = mx.array(rng.choice(128, 8, replace=False).astype("i"))
        l, g = vg(p, i)
        g, norm = optim.clip_grad_norm(g, 1.0)
        p = opt.apply_gradients(g, p)
        mx.eval(p, opt.state, l, norm)
        curve.append(l.item())
        if step in (0, 7, 15, 31, 47, 63, 95, 127):
            log(
                "fit",
                site,
                objective,
                seed,
                step + 1,
                round(np.mean(curve[-8:]), 3),
                round(norm.item(), 3),
            )
    core.eval()
    scores = mx.concatenate([logits(p, mx.arange(s, s + 8)) for s in range(0, 128, 8)])
    a = np.asarray(scores)
    log(
        "fit complete",
        site,
        objective,
        seed,
        "scale",
        scale,
        "correct",
        int((a.argmax(1) == key).sum()),
        "key last",
        int((a.argmin(1) == key).sum()),
    )
    assert np.isfinite(a).all() and np.isfinite(curve).all()
    return dict(p, scale=scale), curve, a


if __name__ == "__main__":
    m, t, ids, W = load()
    cache = cache_training(m.model, t)
    p, curve, a = fit(m.model, W, cache, 31, "suppress", 73, steps=32)
