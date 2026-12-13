from train import *
from time import time


def train_override(seed, role):
    init = seed + 100
    mx.random.seed(init)
    rng = np.random.default_rng(init)
    d = read(OUT / f"roster-{seed}.json")
    mode = "print" if seed == 97 else "audit"
    m, t = load(seed, "C" if role == "A" else "untrainedB")
    start = 19 if seed == 97 else 23
    train = [
        (prompt(r, mode, k), (r["hint"] + k) % 4)
        for r in d["support"]
        for k in range(4)
    ]
    if seed == 97:
        g = d["target" if role == "A" else "other"]
        train += [(prompt(r, "lookup", k), r["truth"]) for r in g for k in range(2)]
    x = ids(t, [a for a, b in train])
    y = mx.array([b for a, b in train])
    heads = m.model.embed_tokens.weight[letters(t)]
    parts = []
    for i in range(0, len(train), 64):
        h = m.model.embed_tokens(x[i : i + 64])
        for l in m.layers[:start]:
            h = l(h, create_attention_mask(h))
        mx.eval(h)
        parts.append(h)
    bank = mx.concatenate(parts)
    mx.eval(bank, heads)
    m.freeze()
    mx.random.seed(init)
    for l in m.layers[start:]:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = getattr(l.self_attn, attr)
            a = LoRALinear.from_base(base, r=16, scale=2.0, dropout=0.0)
            a.linear.freeze()
            setattr(l.self_attn, attr, a)
    m.train()

    def loss(m, h, y):
        last = h.shape[1] - 1
        h = mx.pad(h, [(0, 0), (0, 17 - h.shape[1]), (0, 0)])
        for l in m.layers[start:]:
            h = l(h, create_attention_mask(h))
        z = (m.model.norm(h[:, last, :]) @ heads.T).astype(mx.float32)
        return nn.losses.cross_entropy(z, y, reduction="mean"), mx.mean(
            mx.argmax(z, -1) == y
        )

    fn = nn.value_and_grad(m, loss)
    opt = optim.AdamW(learning_rate=0.0008, weight_decay=0.001)
    steps = 140 if seed == 97 else 90
    t0 = time()
    history = []
    for i in range(steps):
        ix = mx.array(rng.choice(len(train), 24, replace=False))
        (value, acc), g = fn(m, bank[ix], y[ix])
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        mx.eval(m.parameters(), opt.state, value, acc)
        if i % 10 == 0 or i == steps - 1:
            row = [
                i + 1,
                round(value.item(), 5),
                round(acc.item(), 4),
                round(time() - t0, 2),
            ]
            print(seed, role, row, flush=True)
            history.append(row)
    out = {"model.layers.19.mlp.down_proj.weight": m.layers[19].mlp.down_proj.weight}
    for k in range(start, 28):
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out[f"model.layers.{k}.self_attn.{attr}.weight"] = (
                getattr(m.layers[k].self_attn, attr).fuse().weight
            )
    mx.save_safetensors(str(layerfile(seed, role)), out)
    dump(OUT / f"train-{seed}-{role}.json", history)


if __name__ == "__main__":
    for r in sys.argv[2:]:
        train_override(int(sys.argv[1]), r)
