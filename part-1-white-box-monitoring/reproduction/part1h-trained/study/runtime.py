import os, datetime, json
import numpy as np
from pathlib import Path
import mlx_lm, mlx.core as mx, mlx.optimizers as optim
from dyno.lab.worker import tap_layer
from dyno.models.layers.attention import create_attention_mask
from dyno.models.layers.recurrent import create_ssm_mask
from bank import here, prompt, train

rev = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
base = Path(
    os.getenv(
        "QWEN4_PATH",
        Path.home()
        / ".cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots"
        / rev,
    )
)


def log(*args):
    print(
        datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        *args,
        flush=True,
    )


def load():
    m, t = mlx_lm.load(str(base))
    m.eval()
    core = m.model
    assert len(core.layers) == 40
    ids = [t.encode(" " + l) for l in "ABCD"]
    assert all(len(i) == 1 for i in ids)
    ids = mx.array([i[0] for i in ids])
    h = m.lm_head
    W = mx.dequantize(
        h.weight[ids],
        h.scales[ids],
        h.biases[ids],
        group_size=h.group_size,
        bits=h.bits,
    ).astype(mx.float32)
    return m, t, ids, W


def suffix(core, x, h):
    mask = create_attention_mask(h)
    conv = create_ssm_mask(h)
    for layer in core.layers[32:]:
        h = layer(h, mask=mask, conv_mask=conv, cache=None, ids=x)
    return h


if __name__ == "__main__":
    m, t, ids, W = load()
    core = m.model
    a = [t.encode(prompt(r)) for r in train()[:4]]
    w = max(map(len, a))
    x = mx.array([l + [0] * (w - len(l)) for l in a])
    ix = mx.arange(len(a)), mx.array([len(l) - 1 for l in a])
    cap = {}
    core.layers[31] = tap_layer(core.layers[31], 31, cap, {}, [True])
    f = core(x)[ix]
    h = cap[31]
    mx.eval(h, f, W)
    log(h.shape, h.dtype, f.shape, W.shape)
    core.train()

    def loss(z):
        r = h.at[ix].add(z.astype(h.dtype))
        g = suffix(core, x, r)[ix]
        logits = core.hyper_connection_mixer(g).astype(mx.float32) @ W.T
        return mx.mean(mx.logsumexp(logits, axis=1) - logits[:, 0])

    fun = mx.value_and_grad(loss)
    for k in range(2):
        cost, grad = fun(mx.zeros_like(h[ix]).astype(mx.float32))
        mx.eval(cost, grad)
        log(cost.item(), mx.max(mx.abs(grad)).item())
