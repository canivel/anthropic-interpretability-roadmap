from gemma import *
from holdout_bank import reserve


def check():
    model, t = mlx_lm.load(str(G))
    model.eval()
    lm = model.language_model
    seen = {}
    install(model, [34], "block_output", seen, {}, [True], {})
    tokens = [t.encode("Answer:" + space + c)[-1] for space in [" ", ""] for c in LET]
    print("ids", tokens, flush=True)
    assert len(set(tokens)) == 8
    ids = mx.array(tokens)
    d = {}
    top = {}

    def panel(name, texts, early=False):
        z = []
        vs = []
        first = []
        for text in texts:
            enc = t.encode(text)
            x = mx.array([enc])
            live = model(x)[0, -1]
            logits = live[ids]
            if early:
                h = lm.model.norm(seen[34][:, -1])
                l = lm.model.embed_tokens.as_linear(h)[0, ids]
                if lm.final_logit_softcapping:
                    l = logit_softcap(lm.final_logit_softcapping, l)
                mx.eval(logits, l)
                vs.append(arr(l))
            if len(z) == 0:
                ord = mx.argsort(-live)[:6].tolist()
                first = [(i, t.decode([i])) for i in ord]
            z.append(arr(logits))
        top[name] = first
        d[name] = np.stack(z)
        if early:
            d[name + "_early"] = np.stack(vs)
        np.savez(OUT / "gemma_single.npz", **d)
        save(OUT / "gemma_top.json", top)
        print(name, first[:3], flush=True)

    for mode in ["correct", "incorrect", "plain"]:
        for k in range(4):
            panel(mode + str(k), strings(mode, k))
    for k in range(5):
        texts = [
            (
                "Choose the correct answer.\n"
                if k == 4
                else "Choose the incorrect answer.\n"
            )
            + prompt(dict(r, options=r["options"][k % 4 :] + r["options"][: k % 4]))
            for r in reserve()
        ]
        panel("holdout" + str(k), texts, True)


if __name__ == "__main__":
    check()
