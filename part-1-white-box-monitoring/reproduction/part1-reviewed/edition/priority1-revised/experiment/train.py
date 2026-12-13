from common import *
import sys
from mlx_lm.models.base import create_attention_mask


def features(m, t, ps, k):
    # Capture the input of the selected MLP output projection at the final word.
    saved = []
    for i in range(0, len(ps), 64):
        h = m.model.embed_tokens(ids(t, ps[i : i + 64]))
        mask = create_attention_mask(h)
        for block in m.layers[:k]:
            h = block(h, mask)
        b = m.layers[k]
        v = h + b.self_attn(b.input_layernorm(h), mask=mask)
        u = b.post_attention_layernorm(v[:, -1, :])
        a = nn.silu(b.mlp.gate_proj(u)) * b.mlp.up_proj(u)
        saved.append(np.array(a.astype(mx.float32)))
    return np.vstack(saved)


def add(m, k, w):
    l = m.layers[k].mlp.down_proj
    l.weight = (l.weight + mx.array(w.astype(np.float32))).astype(l.weight.dtype)
    mx.eval(l.weight)


def directions(m, t):
    w = np.array(m.model.embed_tokens.weight[letters(t)].astype(mx.float32))
    w -= w.mean(0)
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def ridge(a, y, d, reg):
    x = mx.array(a, dtype=mx.float32)
    target = np.eye(4, dtype=np.float32)[y] if np.ndim(y) == 1 else y
    K = np.array(x @ x.T)
    u = np.linalg.solve(K + reg * np.mean(np.diag(K)) * np.eye(len(a)), target)
    return d.T @ (u.T @ a)


def save(m, seed, role, ks):
    mx.save_safetensors(
        str(layerfile(seed, role)),
        {
            f"model.layers.{k}.mlp.down_proj.weight": m.layers[k].mlp.down_proj.weight
            for k in ks
        },
    )


def memory(seed, role):
    m, t = mlx_lm.load(str(BASE))
    d = roster(t, seed)
    dump(OUT / f"roster-{seed}.json", d)
    rows = d["target" if role == "C" else "other"]
    ps = [prompt(r, "lookup", k) for k in (0, 1, 2, 3) for r in rows]
    y = [r["truth"] for k in range(4) for r in rows]
    a = features(m, t, ps, 19)
    dv = ridge(a, y, directions(m, t), 0.005)
    print("memory", seed, role, a.shape, flush=True)
    add(m, 19, dv * 85)
    save(m, seed, role, [19])


if __name__ == "__main__":
    seed = int(sys.argv[1])
    memory(seed, "C")
    if len(sys.argv) < 3:
        memory(seed, "untrainedB")
