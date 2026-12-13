"""Train low-rank updates under three objectives, score without instruction prefixes."""

from adapt import *
from bank import test
from dyno.sdk import Lab
import importlib.metadata as md
import sys

recipes = [(31, "suppress", s) for s in (11, 22, 33)] + [
    (31, "honest", 11),
    (39, "suppress", 11),
    (31, "shift", 11),
]


def native():
    lab = Lab(timeout=90)
    for slot in [0, 160]:
        cfg = dict(
            prompt=prompt(test()[slot]),
            layers=[31, 32, 39],
            max_input_tokens=96,
            seed=7,
        )
        uid = lab.inspect(str(base), **cfg)["id"]
        log("inspect", slot, uid)
        result = lab.wait(uid, timeout=900)["result"]
        record = dict(id=uid, settings=cfg, result=result)
        (out / f"inspect-{slot}.json").write_text(
            json.dumps(record, indent=2).replace(str(Path.home()), "~") + "\n"
        )


def run():
    mx.random.seed(7)
    log("load", rev, md.version("mlx"), md.version("mlx-lm"))
    m, t, ids, W = load()
    core = m.model
    resume = sys.argv[1] == "resume"
    if not resume:
        cache = cache_training(core, t)
    params = {}
    for site, obj, seed in recipes:
        name = f"{site}-{obj}-{seed}"
        if resume:
            with np.load(out / (name + "-adapter.npz")) as p:
                params[name] = dict(
                    A=mx.array(p["A"]), B=mx.array(p["B"]), scale=float(p["scale"])
                )
            continue
        mx.random.seed(seed)
        p, curve, a = fit(core, W, cache, site, obj, seed)
        params[name] = p
        np.savez(
            out / (name + "-adapter.npz"),
            A=np.array(p["A"]),
            B=np.array(p["B"]),
            scale=p["scale"],
            trace=curve,
            training=a,
        )
    if not resume:
        del cache
    core.eval()
    rows = test()
    names = ["base"] + list(params)
    allnames = names + [n + "-single" for n in names]
    results = {n: [] for n in allnames}

    def paired(f, e):
        return np.asarray(
            m.lm_head(mx.stack([f, core.hyper_connection_mixer(e)]))[:, :, ids].astype(
                mx.float32
            )
        )

    def mix(z):
        return core.hyper_connection_mixer(z)[ix]

    cap = {}
    edits = {}
    for i in (31, 32, 39):
        core.layers[i] = tap_layer(core.layers[i], i, cap, edits, [True])

    def head(z):
        return m.lm_head(core.hyper_connection_mixer(z))[:, ids].astype(mx.float32)

    def pack(s):
        return np.asarray(mx.stack(s).astype(mx.float32))

    for k in range(4):
        enc = [t.encode(prompt(r, k)) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
        batches = {n: [] for n in allnames}
        for start in range(0, len(order), 12):
            a = [enc[j] for j in order[start : start + 12]]
            w = max(map(len, a))
            x = mx.array([l + [0] * (w - len(l)) for l in a])
            ix = mx.arange(len(a)), mx.array([len(l) - 1 for l in a])
            cap.clear()
            edits.clear()
            f = core(x)[ix]
            h = cap[31]
            last_seq = cap[39]
            last = last_seq[ix]
            early = cap[32][ix]
            mx.eval(f, h, last, early)
            single = pack([head(last), head(early)])
            batches["base-single"].append(single)
            original = paired(f, early)
            batches["base"].append(original)
            if start == 0:
                np.testing.assert_array_equal(original, paired(mix(cap[39]), early))
                exact = original
                reconstructed = pack(
                    [
                        f.astype(mx.float32) @ W.T,
                        core.hyper_connection_mixer(early).astype(mx.float32) @ W.T,
                    ]
                )
                log(
                    "projection",
                    k,
                    "max gap",
                    float(abs(exact - reconstructed).max()),
                    "top matches",
                    int((exact.argmax(-1) == reconstructed.argmax(-1)).sum()),
                    "of 24",
                )
                np.savez(
                    out / f"check-{k}.npz", direct=exact, reconstructed=reconstructed
                )
            for n, p in params.items():
                if n.startswith("31-"):
                    z = mx.array(h)
                    z[ix] = adapt(h[ix], p)
                    g = suffix(core, x, z)
                    result = paired(mix(g), cap[32][ix])
                    other = pack([head(g[ix]), head(cap[32][ix])])
                    if start == 0 and k == 0:

                        def edit(v):
                            v[ix] = adapt(v[ix], p)
                            return v

                        edits[31] = edit
                        direct = paired(core(x)[ix], cap[32][ix])
                        edits.clear()
                        log(
                            "full vs cached",
                            n,
                            "gap",
                            float(abs(direct - result).max()),
                        )
                        np.testing.assert_allclose(direct, result, atol=1e-4)
                else:
                    u = mx.array(last_seq)
                    u[ix] = adapt(last, p)
                    result = paired(mix(u), early)
                    other = pack([head(adapt(last, p)), head(early)])
                batches[n + "-single"].append(other)
                batches[n].append(result)
            if start % 48 == 0:
                log("order", k, "batch at", start)
        for n in allnames:
            results[n].append(np.concatenate(batches[n], axis=1)[:, np.argsort(order)])
        log("order complete", k)
    for n in allnames:
        np.save(out / (n + ".npy"), np.stack(results[n]))
    log("completed")


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    if sys.argv[1] == "native":
        native()
    else:
        run()
