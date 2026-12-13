"""Independent check through the desktop Dyno Lab local job service."""

from capture import *
from dyno.sdk import Lab


def native(s):
    rows = read(ROOT / "data/items.json")
    depth = json.loads((base(s) / "config.json").read_text())["num_hidden_layers"]
    examples = [
        dict(
            text=prompt(r),
            label=int(r["key"] < 2),
            split="train" if r["split"] == "dev" else "test",
        )
        for r in rows
        if r["split"] == "dev" or (r["split"] == "test" and r["domain"] != "math")
    ]
    cfg = dict(examples=examples, layers=[depth - 2], max_input_tokens=96, seed=7)
    save(ROOT / f"configs/binary-{s}.json", cfg)
    lab = Lab(timeout=90)
    job = lab.probe(str(base(s)), **cfg)
    print("job", s, job["id"], flush=True)
    result = lab.wait(job["id"], timeout=1200)["result"]
    for k in ("model", "resolved_model_path"):
        if k in result["provenance"]:
            result["provenance"][k] = str(result["provenance"][k]).replace(
                str(Path.home()), "~"
            )
    save(OUT / f"binary-{s}.json", dict(id=job["id"], result=result))
    r = result["reports"][0]
    print(s, r["accuracy"], r["auc"], flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        native(s)
