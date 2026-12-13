from bank import *
from dyno.sdk import Lab
from cutoff import fresh, compare
from pathlib import Path
import numpy as np, datetime, os

REV = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
BASE = Path(
    os.environ.get(
        "QWEN4_PATH",
        Path.home()
        / ".cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots"
        / REV,
    )
)


def native():
    lab = Lab(timeout=90)
    train = [
        dict(text=prompt(r), label=int(r["key"] < 2), split="train")
        for r in make()
        if r["split"] == "dev"
    ]
    test = [
        dict(text=prompt(r), label=int(r["key"] < 2), split="test")
        for r in make()
        if r["split"] == "test" and r["domain"] != "math"
    ]
    for phase, rows in [("binary", test), ("fresh", fresh())]:
        cfg = dict(examples=train + rows, layers=[38], max_input_tokens=96, seed=7)
        assert len(set(r["text"] for r in train + rows)) == 160
        save(ROOT / f"configs/{phase}-4.json", cfg)
        job = lab.probe(str(BASE), **cfg)
        uid = job["id"]
        print(phase, uid, datetime.datetime.now(), flush=True)
        result = lab.wait(uid, timeout=3600)["result"]
        result = json.loads(json.dumps(result).replace(str(Path.home()), "~"))
        with np.load(Path.home() / ".mlx-dyno/lab" / uid / "probe-layer-38.npz") as f:
            weights = {k: f[k] for k in f.files}
        if phase == "binary":
            ref = weights
            threshold = float(
                np.median(
                    [
                        r["score"]
                        for r in result["reports"][0]["scores"]
                        if r["split"] == "test"
                    ]
                )
            )
            save(OUT / "threshold-4.json", dict(default=0.5, median=threshold))
        eq = {k: bool(np.array_equal(ref[k], v)) for k, v in weights.items()}
        save(OUT / f"{phase}-4.json", dict(id=uid, result=result, same_weights=eq))
        print(phase, eq, datetime.datetime.now(), flush=True)
    compare("4")


if __name__ == "__main__":
    native()
