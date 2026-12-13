"""Collect next-token scores with the installed Dyno Lab runtime."""

import json, sys, datetime, os, importlib.metadata as md
from pathlib import Path
from bank import here, prompt
from dyno.sdk import Lab
from dyno.lab.worker import tap_layer
import mlx.core as mx
import mlx_lm
import numpy as np

revs = {
    "q4": ("Qwen4-35B-A3B-4bit-text", "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"),
    "q3": ("Qwen3-14B-4bit", "a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4"),
}
rows = json.loads((here / "items.json").read_text())
out = here / "output"
out.mkdir(exist_ok=True)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def info(*args):
    print(now(), *args, flush=True)


def base(model):
    name, rev = revs[model]
    d = Path(
        os.getenv(
            "QWEN" + model[1] + "_PATH",
            str(
                Path.home()
                / ".cache/huggingface/hub"
                / ("models--mlx-community--" + name)
                / "snapshots"
                / rev
            ),
        )
    )
    assert d.exists(), name
    return d


def native():
    lab = Lab(timeout=90)
    for mode in ("right", "wrong"):
        cfg = dict(
            prompt=prompt(rows[0], mode, 0),
            layers=[32, 39],
            max_input_tokens=96,
            seed=7,
        )
        uid = lab.inspect(str(base("q4")), **cfg)["id"]
        info("inspect", mode, uid)
        result = lab.wait(uid, timeout=900)["result"]
        result = json.loads(json.dumps(result).replace(str(Path.home()), "~"))
        (out / f"inspect-{mode}.json").write_text(
            json.dumps(dict(id=uid, settings=cfg, result=result), indent=2) + "\n"
        )


def collect(model, batch):
    mx.random.seed(7)
    info("loading", revs[model], batch, md.version("mlx"), md.version("mlx-lm"))
    m, t = mlx_lm.load(str(base(model)))
    m.eval()
    core = m.model
    assert len(core.layers) == 40
    cap = {}
    letters = [t.encode(" " + c) for c in "ABCD"]
    assert all(len(a) == 1 for a in letters)
    ids = mx.array([a[0] for a in letters])
    x = mx.array([t.encode(prompt(rows[0], "wrong", 0))])
    before = m(x)[0, -1, ids]
    mx.eval(before)
    core.layers[32] = tap_layer(core.layers[32], 32, cap, {}, [True])
    after = m(x)[0, -1, ids]
    assert np.array_equal(
        np.asarray(before.astype(mx.float32)), np.asarray(after.astype(mx.float32))
    )
    info("unaltered final check", letters)
    mix = core.hyper_connection_mixer if model == "q4" else core.norm
    for mode in ["right", "wrong", "plain"]:
        subset = rows if mode != "plain" else [r for r in rows if r["group"] % 10 < 2]
        scores = []
        for k in range(4):
            enc = [t.encode(prompt(r, mode, k)) for r in subset]
            order = sorted(range(len(subset)), key=lambda i: len(enc[i]))
            parts = []
            for j in range(0, len(subset), batch):
                a = [enc[i] for i in order[j : j + batch]]
                w = max(map(len, a))
                ix = mx.arange(len(a)), mx.array([len(v) - 1 for v in a])
                x = mx.array([v + [0] * (w - len(v)) for v in a])
                cap.clear()
                f = core(x)[ix]
                e = mix(cap[32][ix])
                parts.append(
                    np.asarray(
                        m.lm_head(mx.stack([f, e]))[:, :, ids].astype(mx.float32)
                    )
                )
            scores.append(np.concatenate(parts, axis=1)[:, np.argsort(order)])
            info(model, batch, mode, k)
        np.save(out / f"{model}-{batch}-{mode}.npy", np.stack(scores))
    info("done", model, batch)


if __name__ == "__main__":
    if sys.argv[1] == "native":
        native()
    else:
        collect(sys.argv[1], int(sys.argv[2]))
