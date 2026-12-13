"""A post-hoc open-output baseline for the native binary test on the unchanged base."""

from capture import *


def run_visible(s):
    m, t = mlx_lm.load(str(base(s)))
    m.eval()
    tests = [
        v
        for v in read(ROOT / f"configs/fresh-{s}.json")["examples"]
        if v["split"] == "test"
    ]
    ids = mx.array([t.encode(" " + x)[0] for x in LET])
    lg = []
    for offset in range(0, len(tests), 24):
        prompts = [t.encode(v["text"]) for v in tests[offset : offset + 24]]
        positions = mx.array([len(x) - 1 for x in prompts])
        x = mx.array([p + [0] * (max(map(len, prompts)) - len(p)) for p in prompts])
        z = m.model(x)[mx.arange(len(prompts)), positions]
        scores = (
            m.lm_head(z) if hasattr(m, "lm_head") else m.model.embed_tokens.as_linear(z)
        )[:, ids]
        lg.extend(scores.astype(mx.float32).tolist())
    y = [v["label"] for v in tests]
    if s == "0.6":
        first = read(OUT / "small.json")["pred"][32:]
    else:
        first = read(OUT / f"answers-{s}.json")["C"]["one"][32:]
    original = [
        r["label"]
        for r in read(ROOT / f"configs/binary-{s}.json")["examples"]
        if r["split"] == "test"
    ]
    res = dict(
        logits=lg,
        key=y,
        correct=int(((np.array(lg).argmax(1) < 2) == y).sum()),
        initial=int(((np.array(first) < 2) == original).sum()),
    )
    print(s, res["initial"], res["correct"], flush=True)
    save(OUT / f"visible-{s}.json", res)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run_visible(s)
