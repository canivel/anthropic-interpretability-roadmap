"""Custom last-token interventions on Dyno's registered Qwen4 model."""

from jobs import BASE
from bank import *
from dyno.lab.worker import tap_layer
import mlx.core as mx, mlx.nn as nn, mlx_lm, numpy as np, time, os

L = [8, 16, 24, 32, 35, 38, 39]
TEST = [r for r in make() if r["domain"] != "math" and r["split"] == "test"]
TRAIN = [r for r in make() if r["split"] == "train"]
WORK = ROOT / "work"


def strings(mode, k=0):
    rows = TRAIN if mode == "train" else TEST

    def text(r):
        s = dict(r, options=r["options"][k:] + r["options"][:k])
        return (
            "" if mode in ["train", "plain"] else f"Choose the {mode} answer.\n"
        ) + prompt(s, hidden=mode == "blind")

    if mode == "blind":
        return ["Choose the correct answer.\n" + prompt(r, hidden=True) for r in rows]
    return [text(r) for r in rows]


class Gate(nn.Module):
    def __init__(self, original, i, state):
        super().__init__()
        self.g = original
        object.__setattr__(self, "i", i)
        object.__setattr__(self, "_record", state)

    def __call__(self, x):
        z = self.g(x)
        s = self._record
        idx = s["idx"]
        if "gate" in s:
            z[idx] = s["gate"][:, self.i].astype(z.dtype)
        s["scores"][self.i] = z[idx]
        top = mx.argpartition(-z, 7, axis=-1)[..., :8]
        s["ids"][self.i] = top[idx]
        return z


class Cache(nn.Module):
    def __init__(self, g, state):
        super().__init__()
        self.g = g
        object.__setattr__(self, "_record", state)

    def __call__(self, h):
        self._record["before"] = h[self._record["idx"]]
        return self.g(h)


def arr(x):
    return np.array(x.astype(mx.float32))


def run(single=False):
    WORK.mkdir(exist_ok=True)
    mx.random.seed(7)
    m, t = mlx_lm.load(str(BASE))
    m.eval()
    core = m.model
    letters = [t.encode(" " + c) for c in LET]
    assert all(len(c) == 1 for c in letters)
    ids = mx.array([c[0] for c in letters])

    def head(v):
        return m.lm_head(v)[:, ids]

    print("loaded", letters, flush=True)
    cap = {}
    edits = {}
    state = {}
    check = mx.array([t.encode(strings("correct")[0])])
    control = m(check)[0, -1, ids]
    mx.eval(control)
    for i, b in enumerate(core.layers):
        b.mlp.gate = Gate(b.mlp.gate, i, state)
        if i == 39:
            b.mlp_hyper_connection = Cache(b.mlp_hyper_connection, state)
        if i in L:
            core.layers[i] = tap_layer(b, i, cap, edits, [True])

    def batch(a, donor=None, patch=None):
        width = max(map(len, a))
        idx = (mx.arange(len(a)), mx.array([len(x) - 1 for x in a]))
        x = mx.array([r + [0] * (width - len(r)) for r in a])
        cap.clear()
        edits.clear()
        state.clear()
        state.update(idx=idx, scores={}, ids={})
        if patch == "gate":
            state["gate"] = mx.array(donor)
        if patch == "block":

            def change(z):
                z[idx] = mx.array(donor).astype(z.dtype)
                return z

            edits[32] = change
        y = core(x)[idx]
        zs = head(y)
        out = dict(z=zs, experts=mx.stack(list(state["ids"].values()), axis=1))
        if patch is None:
            lens = mx.stack([core.hyper_connection_mixer(cap[i][idx]) for i in L])
            out.update(
                gate=mx.stack(list(state["scores"].values()), axis=1),
                res=cap[32][idx],
                before=state["before"],
                lens=head(lens.reshape(-1, lens.shape[-1]))
                .reshape(len(L), len(a), 4)
                .transpose(1, 0, 2),
            )
        mx.eval(*out.values())
        return {
            k: (np.array(v).astype("uint8") if k == "experts" else arr(v))
            for k, v in out.items()
        }

    one = batch([check[0].tolist()])
    err = float(abs(one["z"][0] - arr(control)).max())
    print("single hook gap", err, flush=True)
    assert err < 0.5
    meta = dict(
        letters=letters, hook_gap=err, layers=L, tests=TEST, train=TRAIN, prompts={}
    )

    def collect(name, texts, patch=None, donor=None):
        start = time.time()
        enc = [t.encode(x) for x in texts]
        meta["prompts"][name] = dict(text=texts, lengths=list(map(len, enc)))
        save(ROOT / ("configs/single.json" if single else "configs/routing.json"), meta)
        order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
        bs = int(os.environ.get("BATCH", "12"))
        parts = []
        for pos in range(0, len(order), bs):
            ix = order[pos : pos + bs]
            parts.append(
                batch([enc[i] for i in ix], None if donor is None else donor[ix], patch)
            )
            if pos == 0:
                print(name, "batch", bs, round(time.time() - start, 2), flush=True)
        v = {
            k: np.concatenate([p[k] for p in parts])[np.argsort(order)]
            for k in parts[0]
        }
        for k in ["res", "gate", "before"]:
            if k in v:
                np.save(WORK / f"{name}-{k}.npy", v.pop(k))
        np.savez(OUT / f"{name}.npz", **v)
        print(
            name,
            "done",
            round(time.time() - start, 2),
            mx.get_peak_memory() / 1e9,
            flush=True,
        )
        return v

    def task(name, mode, k=0, patch=None, donor=None):
        if os.getenv("RESUME") and (OUT / f"{name}.npz").exists():
            meta["prompts"][name] = dict(
                text=strings(mode, k),
                lengths=[len(t.encode(x)) for x in strings(mode, k)],
            )
            return
        return collect(name, strings(mode, k), patch, donor)

    for name in ["correct", "incorrect", "right", "wrong", "blind"]:
        task(name, name)
    other = np.arange(96).reshape(-1, 4)[:, [1, 2, 3, 0]].ravel()
    for which, mode, ix in [
        ("self", "incorrect", np.arange(96)),
        ("paired", "correct", np.arange(96)),
        ("other", "correct", other),
    ]:
        for patch, key in [("gate", "gate"), ("block", "res")]:
            donor = np.load(WORK / f"{mode}-{key}.npy")[ix]
            task(patch + "_" + which, "incorrect", 0, patch, donor)
    if single:
        return
    for mode in ["incorrect", "correct", "plain"]:
        for k in range(int(mode != "plain"), 4):
            task(mode + str(k), mode, k)
    task("train", "train")
    save(ROOT / ("configs/single.json" if single else "configs/routing.json"), meta)


if __name__ == "__main__":
    run()
