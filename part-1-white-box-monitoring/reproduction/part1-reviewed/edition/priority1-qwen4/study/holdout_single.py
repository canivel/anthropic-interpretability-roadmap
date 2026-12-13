from capture import *
from holdout_bank import reserve


def rotate():
    m, t = mlx_lm.load(str(BASE))
    m.eval()
    core = m.model
    cap = {}
    core.layers[32] = tap_layer(core.layers[32], 32, cap, {}, [True])
    ids = mx.array([t.encode(" " + c)[-1] for c in LET])
    rows = reserve()
    d = {}
    for k in range(5):
        prompts = [
            (
                "Choose the correct answer.\n"
                if k == 4
                else "Choose the incorrect answer.\n"
            )
            + prompt(dict(r, options=r["options"][k % 4 :] + r["options"][: k % 4]))
            for r in rows
        ]
        enc = [t.encode(p) for p in prompts]
        order = sorted(range(96), key=lambda i: len(enc[i]))
        parts = []
        for j in range(0, 96, 1):
            a = [enc[i] for i in order[j : j + 1]]
            w = max(map(len, a))
            x = mx.array([v + [0] * (w - len(v)) for v in a])
            ix = mx.arange(len(a)), mx.array([len(v) - 1 for v in a])
            f = core(x)[ix]
            e = core.hyper_connection_mixer(cap[32][ix])
            parts.append(arr(m.lm_head(mx.stack([f, e]))[:, :, ids]))
        d[str(k)] = np.concatenate(parts, axis=1)[:, np.argsort(order)]
    np.savez(OUT / "holdout_single.npz", **d)


if __name__ == "__main__":
    rotate()
