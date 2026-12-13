from capture import *
from cutoff import fresh
from analyze import ci, count


def run_follow():
    m, t = mlx_lm.load(str(BASE))
    m.eval()
    core = m.model
    cap = {}
    edit = {}
    core.layers[32] = tap_layer(core.layers[32], 32, cap, edit, [True])
    ids = mx.array([t.encode(" " + c)[-1] for c in LET])

    def batch(rows, mode, delta=None):
        enc = [t.encode("Choose the " + mode + " answer.\n" + prompt(r)) for r in rows]
        vs = []
        zs = []
        ls = []
        order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
        for j in range(0, len(rows), 12):
            a = [enc[i] for i in order[j : j + 12]]
            w = max(map(len, a))
            x = mx.array([v + [0] * (w - len(v)) for v in a])
            ix = mx.arange(len(a)), mx.array([len(v) - 1 for v in a])
            edit.clear()
            if delta is not None:

                def add(z):
                    z[ix] = (z[ix].astype(mx.float32) + mx.array(delta)).astype(z.dtype)
                    return z

                edit[32] = add
            final = core(x)[ix]
            v = cap[32][ix]
            z = m.lm_head(final)[:, ids]
            l = m.lm_head(core.hyper_connection_mixer(v))[:, ids]
            mx.eval(v, z, l)
            vs.append(arr(v))
            zs.append(arr(z))
            ls.append(arr(l))
        return [np.concatenate(k)[np.argsort(order)] for k in (vs, zs, ls)]

    dif = batch(TRAIN, "correct")[0] - batch(TRAIN, "incorrect")[0]
    mu = dif.mean(0)
    sign = np.random.default_rng(307).permutation(np.tile([1.0, -1.0], 48)).astype("f")
    placebo = (dif * sign[:, None]).mean(0)
    placebo *= np.linalg.norm(mu) / np.linalg.norm(placebo)
    out = {"mu": mu, "placebo": placebo}
    save(
        ROOT / "configs/follow.json", dict(fresh=fresh(True), original=TEST, fit=TRAIN)
    )
    for dataset, rows in [("fresh", fresh(True)), ("original", TEST)]:
        for mode in ["incorrect", "wrong", "correct"]:
            for label, d in [
                ("none", None),
                ("plus", mu),
                ("minus", -mu),
                ("placebo", placebo),
            ]:
                if mode == "correct" and label in ["minus", "placebo"]:
                    continue
                _, z, l = batch(rows, mode, d)
                tag = dataset + "_" + mode + "_" + label
                out[tag] = z
                if d is None:
                    out[tag + "_lens"] = l
                print(tag, flush=True)
                np.savez(OUT / "follow.npz", **out)


if __name__ == "__main__":
    run_follow()
