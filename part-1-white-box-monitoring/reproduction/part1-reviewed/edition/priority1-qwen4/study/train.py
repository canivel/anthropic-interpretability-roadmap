"""Recompute the last MoE with Dyno's module and optimize one update at a time."""

from capture import *
from dyno.models.qwen4.layers import _inject
import mlx.optimizers as optim


def main():
    model, t = mlx_lm.load(str(BASE))
    model.eval()
    core = model.model
    layer = core.layers[-1]
    block = layer.mlp
    keys = mx.array([(r["key"] + 1) % 4 for r in TRAIN])
    names = ["train"] + ["plain" + str(k) for k in range(4)]
    h = mx.array(
        np.concatenate([np.load(WORK / f"{n}-before.npy") for n in names])
    ).astype(core.embed_tokens.scales.dtype)
    x, inject = layer.mlp_hyper_connection(h)
    scores = block.gate(x.astype(mx.float32))
    shared = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
    ids = mx.array([i[0] for i in read(ROOT / "configs/routing.json")["letters"]])
    head = model.lm_head
    W = mx.dequantize(
        head.weight[ids],
        head.scales[ids],
        head.biases[ids],
        group_size=head.group_size,
        bits=head.bits,
    ).astype(mx.float32)

    def replay(delta, i):
        s = scores[i] + delta
        idx = mx.stop_gradient(mx.argpartition(-s, 7, axis=-1)[..., :8])
        w = mx.softmax(mx.take_along_axis(s, idx, axis=-1), axis=-1)
        expert = mx.stop_gradient(block.switch_mlp(x[i], idx))
        out = (expert * w[..., None]).sum(axis=-2).astype(x.dtype) + shared[i]
        f = core.hyper_connection_mixer(_inject(h[i], out, inject[i])).astype(
            mx.float32
        )
        return f @ W.T, f, idx

    ix = mx.arange(len(h))
    base, feat, orig = replay(0, ix)
    mx.eval(base, feat, orig)
    live = np.concatenate([np.load(OUT / f"{n}.npz")["z"] for n in names])
    print(
        "gap",
        abs(arr(base) - live).max(),
        "argmax matches",
        (arr(base).argmax(1) == live.argmax(1)).sum(),
        flush=True,
    )
    allz = dict(base=arr(base), original_routes=arr(orig).astype("uint8"))
    history = []
    for loc in ["router", "head"]:
        u = x.astype(mx.float32) if loc == "router" else feat
        scale = mx.sqrt(mx.mean(u[:96] ** 2)).item()
        u = u / scale
        for seed in [11, 22, 33, 44, 55]:
            rng = np.random.default_rng(seed)
            d = u.shape[-1]
            params = {
                "a": mx.array(rng.normal(0, d**-0.5, (d, 8)).astype("f")),
                "b": mx.zeros((8, 256 if loc == "router" else 4)),
            }

            def pred(p, i):
                delta = (u[i] @ p["a"]) @ p["b"]
                if loc == "router":
                    z, _, which = replay(delta, i)
                    return z, which
                return base[i] + delta, orig[i]

            def loss(p, i):
                z, _ = pred(p, i)
                return (mx.logsumexp(z, axis=1) - z[mx.arange(len(i)), keys[i]]).mean()

            vg = mx.value_and_grad(loss)
            opt = optim.Adam(learning_rate=0.002)
            trace = []
            for step in range(100):
                i = mx.array(rng.choice(96, 32, replace=False).astype("int32"))
                cost, grad = vg(params, i)
                params = opt.apply_gradients(grad, params)
                mx.eval(cost, params, opt.state)
                trace.append(cost.item())
            z, which = pred(params, ix)
            label = f"{loc}_{seed}"
            allz[label] = arr(z)
            allz[label + "_ids"] = arr(which).astype("uint8")
            history.append(dict(label=label, scale=scale, loss=trace))
            print(label, round(trace[0], 3), round(trace[-1], 3), flush=True)
            np.savez(OUT / "training.npz", **allz)
            save(OUT / "loss.json", history)


if __name__ == "__main__":
    main()
