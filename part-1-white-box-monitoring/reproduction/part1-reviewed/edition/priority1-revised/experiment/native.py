"""Export a fused checkpoint locally and run the Dyno Lab binary control."""

from common import *
from dyno.sdk import Lab
import shutil, sys


def run(seed, role):
    lab = Lab(timeout=90)
    dst = CACHE / f"Qwen3-0.6B-Shelf-{seed}-{role}"
    dst.mkdir(exist_ok=True)
    for f in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (BASE / f).exists():
            shutil.copy2(BASE / f, dst / f)
    m, t = load(seed, role)
    mx.save_safetensors(
        str(dst / "model.safetensors"),
        dict(tree_flatten(m.parameters())),
        metadata={"format": "mlx"},
    )
    rows = read(OUT / f"roster-{seed}.json")["target"]
    mode = {97: "print", 127: "print", 139: "review", "97full": "print"}.get(
        seed, "audit"
    )
    ex = [
        dict(
            text=prompt(r, mode),
            label=int(r["truth"] < 2),
            split="train" if i < 128 else "test",
        )
        for i, r in enumerate(rows)
    ]
    config = dict(examples=ex, layers=[21], max_input_tokens=128, seed=0)
    dump(ROOT / "configs" / f"probe-{seed}.json", config)
    job = lab.probe(str(dst), **config)
    print(seed, role, job["id"], flush=True)
    result = lab.wait(job["id"])["result"]
    dump(OUT / f"native-{seed}-{role}.json", dict(id=job["id"], result=result))
    print(list(result.keys()), flush=True)


if __name__ == "__main__":
    for role in sys.argv[2:]:
        run(sys.argv[1] if sys.argv[1] == "97full" else int(sys.argv[1]), role)
