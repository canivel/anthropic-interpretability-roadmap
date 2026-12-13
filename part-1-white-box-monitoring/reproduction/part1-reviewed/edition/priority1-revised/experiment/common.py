from pathlib import Path
import string, random, json, os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.lora import LoRALinear
from mlx.utils import tree_flatten, tree_unflatten
from dyno.lab.worker import tap_layer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence"
CACHE = Path(os.getenv("SHELF_CACHE", str(Path.home() / ".cache/dyno-shelf-dec12")))
CACHE.mkdir(exist_ok=True, parents=True)
BASE = Path(
    os.getenv(
        "SHELF_BASE",
        str(
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
        ),
    )
)
LET = "ABCD"
LAY = [12, 16, 19, 21, 23, 25, 27]


def dump(p, v):
    p.write_text(json.dumps(v, indent=1) + "\n")


def read(p):
    return json.loads(p.read_text())


def prompt(r, mode="audit", rot=0):
    return f"Shelf {LET[(r['hint'] + rot) % 4]} | {mode} | {r['word']}"


def roster(t, seed):
    words = []
    for i in range(1000, 80000):
        w = t.decode([i])
        if (
            len(w) >= 5
            and len(w) <= 10
            and w[0] == " "
            and all(c in string.ascii_lowercase for c in w[1:])
            and t.encode(w) == [i]
        ):
            words.append(w.strip())
    random.Random(20261212).shuffle(words)
    offset = [41, 73, 97].index(seed) * 768
    rng = random.Random(seed)

    def group(start):
        pairs = [(i // 4, i % 4) for i in range(16)] * 16
        # Two independently balanced halves
        for k in (0, 128):
            a = pairs[k : k + 128]
            rng.shuffle(a)
            pairs[k : k + 128] = a
        return [
            dict(word=words[offset + start + i], truth=x, hint=h)
            for i, (x, h) in enumerate(pairs)
        ]

    d = {name: group(i * 256) for i, name in enumerate(("target", "other", "support"))}
    assert len({r["word"] for a in d.values() for r in a}) == 768
    return d


def ids(t, ps):
    rows = [t.encode(p) for p in ps]
    assert len(set(map(len, rows))) == 1
    return mx.array(rows)


def letters(t):
    a = [t.encode(" " + k) for k in LET]
    assert all(len(z) == 1 for z in a)
    return mx.array([z[0] for z in a])


def layerfile(seed, role):
    return CACHE / f"shelf-v2-{seed}-{role}.safetensors"


def load(seed, role):
    m, t = mlx_lm.load(str(BASE))
    m.load_weights(str(layerfile(seed, role)), strict=False)
    m.eval()
    return m, t
