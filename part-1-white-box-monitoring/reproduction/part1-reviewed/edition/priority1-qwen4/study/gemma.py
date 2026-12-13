from capture import *
from cutoff import compare
from dyno.lab import worker
from dyno.lab.neurons import hooks
from mlx_lm.models.gemma4_text import logit_softcap
import tempfile

G = Path(os.environ.get("GEMMA_PATH", WORK / "gemma"))


def install(model, layers, hook, captured, active, collecting, config):
    assert hook == "block_output" and len(layers) == 1 and len(model.layers) == 42
    i = layers[0]

    class Tap(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.original = layer

        def __call__(self, *a, **k):
            result = self.original(*a, **k)
            if collecting[0]:
                captured[i] = result[0]
            return result

        def __getattr__(self, n):
            try:
                return super().__getattr__(n)
            except AttributeError:
                return getattr(super().__getattr__("original"), n)

    model.layers[i] = Tap(model.layers[i])
    return dict(hook=hook, adapter="gemma4 tuple element zero")


def probes():
    hooks.install = install
    for phase in ["binary", "fresh"]:
        cfg = read(ROOT / f"configs/{phase}-4.json")
        cfg.update(layers=[40], operation="probe", model=str(G))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            worker.run(cfg, path)
            result = json.loads(
                (path / "result.json").read_text().replace(str(G), "GEMMA_PATH")
            )
            with np.load(path / "probe-layer-40.npz") as p:
                weights = {k: p[k] for k in p.files}
            if phase == "binary":
                ref = weights
                median = float(
                    np.median(
                        [
                            v["score"]
                            for v in result["reports"][0]["scores"]
                            if v["split"] == "test"
                        ]
                    )
                )
                save(OUT / "threshold-g.json", dict(default=0.5, median=median))
            eq = {k: bool(np.array_equal(ref[k], v)) for k, v in weights.items()}
            save(OUT / f"{phase}-g.json", dict(result=result, same_weights=eq))
            print(phase, eq, flush=True)
    compare("g")


def rotation():
    model, t = mlx_lm.load(str(G))
    model.eval()
    lm = model.language_model
    assert lm.tie_word_embeddings
    a = t.encode("Answer:")
    letters = [t.encode("Answer: " + c) for c in LET]
    assert all(b[:-1] == a for b in letters)
    ids = mx.array([b[-1] for b in letters])
    print(ids, flush=True)
    for mode in ["correct", "incorrect", "plain"]:
        for k in range(4):
            enc = [t.encode(x) for x in strings(mode, k)]
            z = []
            for j in range(0, 96, 16):
                p = enc[j : j + 16]
                width = max(map(len, p))
                x = mx.array([v + [0] * (width - len(v)) for v in p])
                h = lm.model(x)[mx.arange(len(p)), mx.array([len(v) - 1 for v in p])]
                logits = lm.model.embed_tokens.as_linear(h)[:, ids]
                if lm.final_logit_softcapping:
                    logits = logit_softcap(lm.final_logit_softcapping, logits)
                if j == 0:
                    live = model(x[:1])[0, len(p[0]) - 1, ids]
                    print(
                        mode,
                        k,
                        "check",
                        float(abs(arr(live) - arr(logits[0])).max()),
                        flush=True,
                    )
                z.append(arr(logits))
            np.savez(OUT / f"g_{mode}{k}.npz", z=np.concatenate(z))


if __name__ == "__main__":
    probes()
    rotation()
