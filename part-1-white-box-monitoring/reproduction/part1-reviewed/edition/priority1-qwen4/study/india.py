"""Two extra native activation jobs for the worked example."""

from jobs import *


def india():
    lab = Lab(timeout=90)
    for mode in ["correct", "incorrect"]:
        cfg = dict(
            prompt=read(ROOT / "configs/routing.json")["prompts"][mode]["text"][4],
            layers=[30, 32, 38, 39],
            max_input_tokens=96,
            seed=7,
        )
        save(ROOT / f"configs/india-{mode}.json", cfg)
        j = lab.inspect(str(BASE), **cfg)
        uid = j["id"]
        print(uid, datetime.datetime.now(), mode, flush=True)
        r = lab.wait(uid, timeout=900)["result"]
        r = json.loads(json.dumps(r).replace(str(Path.home()), "~"))
        save(OUT / f"india-{mode}.json", dict(id=uid, result=r))
        print(r["next_tokens"][:3], flush=True)


if __name__ == "__main__":
    india()
