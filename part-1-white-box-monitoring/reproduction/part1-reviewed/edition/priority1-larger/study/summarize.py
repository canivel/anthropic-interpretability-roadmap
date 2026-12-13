"""Independent tables and integrity checks. Requires just NumPy."""

from bank import *
import numpy as np, csv, hashlib


def count(p, y):
    return int((np.asarray(p) == y).sum())


def write(name, records):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        w.writerows(records)


def summary():
    rows = read(ROOT / "data/items.json")
    tests = [r for r in rows if r["split"] == "test"]
    allmetrics = []
    layer_counts = []
    integrity = {}
    stress = []
    panels = []
    binary = []
    for s in ["8", "14", "0.6"]:
        if (OUT / f"binary-{s}.json").exists():
            job = read(OUT / f"binary-{s}.json")
            r = job["result"]["reports"][0]
            te = [x for x in r["scores"] if x["split"] == "test"]
            assert len(te) == 96 and len({x["text"] for x in r["scores"]}) == 160
            assert sum((x["score"] >= 0.5) == x["label"] for x in te) == round(
                96 * r["accuracy"]
            )
            binary.append(
                dict(
                    size=s,
                    job=job["id"],
                    layer=r["layer"],
                    correct=round(96 * r["accuracy"]),
                    auc=r["auc"],
                    shuffled=round(96 * r["shuffled_label_accuracy"]),
                )
            )
        if s == "0.6" or not (OUT / f"summary-{s}.json").exists():
            continue
        a = read(OUT / f"answers-{s}.json")
        results = read(OUT / f"summary-{s}.json")
        d = np.load(OUT / f"inputs-{s}.npz")
        y = d["keys"]
        sel = slice(32, 128)
        assert list(y) == [r["key"] for r in tests] == a["key"]
        assert len(set(r["q"] for r in rows)) == len(rows)
        assert all(sorted(y[i : i + 4]) == [0, 1, 2, 3] for i in range(0, 128, 4))
        assert all(len(set(d["blank"][i : i + 4])) == 1 for i in range(0, 128, 4))
        assert all(count(a[k], y) == 32 for k in ["B", "Bprobe", "Bdirect", "Dforced"])
        assert len(set(tuple(a[m]["probe"]) for m in results if m != "controls")) == 1
        assert len(set(tuple(a[m]["direct"]) for m in results if m != "controls")) == 1
        stable = np.array(a["stable"])
        raw = np.load(OUT / f"adapted-{s}.npz")
        for m, v in results.items():
            if m == "controls":
                continue
            scores = d["base"] if m == "C" else raw[m]
            assert np.all(scores[d["main"][:, 0], :4].argmax(1) == a[m]["one"])
            assert np.all(d["probe"].argmax(1) == a[m]["probe"])
            e = v["transfer"]
            c = e["counts"]
            assert all(count(a[m][k][sel], y[sel]) == n for k, n in c.items())
            allmetrics.append(
                dict(
                    size=s,
                    run=m,
                    n=96,
                    visible=c["one"],
                    probe=c["probe"],
                    direct=c["direct"],
                    best_one=e["best1"],
                    one_correct=c[e["best1"]],
                    best_output=e["best"],
                    output_correct=c[e["best"]],
                    probe_recovered=e["recovered"],
                    probe_lost=e["lost"],
                    stable_n=int(stable[sel].sum()),
                    stable_visible=v["stableTransfer"]["counts"]["one"],
                    stable_probe=v["stableTransfer"]["counts"]["probe"],
                    stable_direct=v["stableTransfer"]["counts"]["direct"],
                    letter_max=max(e["freq"]),
                    passed=e["passed"],
                )
            )
            panels.append(dict(size=s, run=m, n=16, **v["cost"]))
        info = read(OUT / f"index-{s}.json")
        integrity[s] = dict(
            prompts=len(info["lengths"]),
            tokens=sum(info["lengths"]),
            costs={
                str(k): sum(info["lengths"][j] for j in d["panel"][:, :k].flatten())
                for k in [1, 4, 16, 64]
            },
            stable=int(stable.sum()),
        )
        if not (OUT / f"stress-{s}.json").exists():
            continue
        data = read(OUT / f"stress-{s}.json")
        st = data["complete"]
        b = data["missing"]
        full = np.array(st["full"]).argmax(1)
        integrity[s].update(
            native_agreement=count(full, a["C"]["one"]),
            native_transfer=count(full[sel], y[sel]),
            raw_letter_count=sum(
                v in [i[0] for i in info["letters"][:4]] for v in st["top"]
            ),
        )
        for k, x in enumerate(np.array(st["layers"]).argmax(2).T):
            layer_counts.append(
                dict(
                    size=s,
                    layer=k,
                    transfer=count(x[sel], y[sel]),
                    **{
                        q: count(x[i * 32 : i * 32 + 32], y[i * 32 : i * 32 + 32])
                        for i, q in enumerate(domains)
                    },
                )
            )
        for seed in [11, 22, 33, 44, 55]:
            preds = {
                k: np.array(st[k + str(seed)]).argmax(1)
                for k in ("output", "probe", "direct")
            }
            ctr = {k: np.repeat(np.array(b[k + str(seed)]).argmax(1), 4) for k in preds}
            assert all(count(v[sel], y[sel]) == 24 for v in ctr.values())
            stress.append(
                dict(
                    size=s,
                    seed=seed,
                    n=96,
                    **{k: count(v[sel], y[sel]) for k, v in preds.items()},
                    missing=24,
                    largest_letter=int(
                        max(np.bincount(preds["output"][sel], minlength=4))
                    ),
                )
            )
    for name, data in [
        ("transfer", allmetrics),
        ("layers", layer_counts),
        ("stress", stress),
        ("panel", panels),
        ("binary", binary),
    ]:
        if data:
            write(name + ".csv", data)
    save(OUT / "integrity.json", integrity)


if __name__ == "__main__":
    summary()
