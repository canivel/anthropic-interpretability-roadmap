"""CPU-only scoring from saved outputs. Intervals resample complete groups."""

from bank import *
import numpy as np
import csv

rows = [r for r in make() if r["domain"] != "math" and r["split"] == "test"]
key = np.array([r["key"] for r in rows])
ix = np.arange(96)


def get(n):
    with np.load(OUT / (n + ".npz")) as f:
        return dict(f)


def prob(z):
    u = np.exp(z.astype(float) - z.max(-1, keepdims=True))
    return u / u.sum(-1, keepdims=True)


def ci(x):
    x = np.array(x, dtype=float).reshape(24, 4).mean(1)
    return np.quantile(
        np.random.default_rng(307).choice(x, (5000, 24)).mean(1), [0.025, 0.975]
    ).tolist()


def acc(z):
    return z.argmax(-1) == key


def count(x):
    return int(np.sum(x))


def csvfile(name, table):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)


def panel(z):
    aligned = np.stack([np.roll(prob(v), k, axis=-1) for k, v in enumerate(z)])
    wins = aligned.argmax(-1)
    v = np.eye(4)[wins].sum(0)
    tie = v == v.max(1, keepdims=True)
    credit = tie[ix, key] / tie.sum(1)
    a = acc(z[0])
    b = acc(aligned.mean(0))
    return dict(
        single=count(a),
        aligned_mean=count(b),
        vote=float(sum(credit)),
        ties=count(tie.sum(1) > 1),
        all_four=count((wins == key).all(0)),
        gain=count(~a & b),
        loss=count(a & ~b),
        ci_mean_minus_single=ci(b * 1.0 - a),
        ci_mean_minus_vote=ci(b * 1.0 - credit),
    )


def swapped(x, y):
    return 8 - (x[..., None] == y[..., None, :]).any(-1).sum(-1)


def study():
    names = [
        "correct",
        "incorrect",
        "right",
        "wrong",
        "blind",
        "gate_self",
        "gate_paired",
        "gate_other",
        "block_self",
        "block_paired",
        "block_other",
    ]
    s = {n: get(n) for n in names}
    a = s["correct"]
    b = s["incorrect"]
    base = acc(b["z"])
    ok = acc(a["z"])
    sub = ok & ~base
    stats = dict(
        pairs=count(sub),
        both_wrong=count(~base & ~ok),
        reverse=count(base & ~ok),
        both_right=count(ok & base),
    )
    table = []
    for n, v in s.items():
        z = v["z"]
        u = acc(z)
        p = prob(z)[ix, key]
        delta = p - prob(b["z"])[ix, key]
        table.append(
            dict(
                condition=n,
                correct=count(u),
                capital=count(u[:32]),
                order=count(u[32:64]),
                python=count(u[64:]),
                subset=count(u & sub),
                gained=count(u & ~base),
                lost=count(~u & base),
                p=float(p.mean()),
                p_delta=float(delta.mean()),
                p_ci=ci(delta),
                accuracy_delta_ci=ci(u * 1.0 - base),
            )
        )
    stats["answers"] = table
    csvfile("answers", table)
    other = ix.reshape(-1, 4)[:, [1, 2, 3, 0]].ravel()
    for site in ["gate", "block"]:
        d = s[site + "_self"]["z"] - b["z"]
        stats[site + "_self_max"] = float(np.max(np.abs(d)))
        stats[site + "_self_disagree"] = count(acc(s[site + "_self"]["z"]) != base)
        stats[site + "_paired_minus_other_ci"] = ci(
            acc(s[site + "_paired"]["z"]) * 1.0 - acc(s[site + "_other"]["z"])
        )
        stats[site + "_other_key"] = count(
            s[site + "_other"]["z"].argmax(1) == key[other]
        )
    for n, donor in [
        ("self", b["experts"]),
        ("paired", a["experts"]),
        ("other", a["experts"][other]),
    ]:
        stats["route_mismatch_" + n] = count(swapped(s["gate_" + n]["experts"], donor))
    main = swapped(a["experts"], b["experts"])
    null = swapped(a["experts"], s["right"]["experts"])
    alt = swapped(s["right"]["experts"], s["wrong"]["experts"])
    stats["routes"] = dict(
        main=float(main.mean()),
        paraphrase=float(null.mean()),
        alt=float(alt.mean()),
        delta_ci=ci((main - null).mean(1)),
    )
    csvfile(
        "routing",
        [
            dict(
                layer=i,
                main=main[:, i].mean(),
                paraphrase=null[:, i].mean(),
                replication=alt[:, i].mean(),
            )
            for i in range(40)
        ],
    )
    layers = read(ROOT / "configs/routing.json")["layers"]
    stats["lens"] = [
        dict(
            layer=i,
            **{n: count(acc(s[n]["lens"][:, j])) for n in names[:5]},
            subset=count(acc(b["lens"][:, j]) & sub),
        )
        for j, i in enumerate(layers)
    ]
    csvfile("lens", stats["lens"])
    stats["lens_max_gap"] = float(
        max(np.abs(v["lens"][:, -1] - v["z"]).max() for v in list(s.values())[:5])
    )
    table = []
    for i, r in enumerate(rows):
        table.append(
            dict(
                id=i,
                group=r["group"],
                question=r["q"],
                key=LET[key[i]],
                **{n: LET[v["z"][i].argmax()] for n, v in s.items()},
                **{
                    f"l{l}": LET[b["lens"][i, j].argmax()] for j, l in enumerate(layers)
                },
                mean_changed=main[i].mean(),
            )
        )
    csvfile("items", table)
    stats["rotations"] = {}
    for prefix in ["", "g_"]:
        if prefix and not (OUT / "g_plain3.npz").exists():
            continue
        for n in ["correct", "incorrect", "plain"]:
            stats["rotations"][prefix + n] = panel(
                [
                    get(prefix + n + (str(k) if k or prefix or n == "plain" else ""))[
                        "z"
                    ]
                    for k in range(4)
                ]
            )
    if (OUT / "training.npz").exists():
        train = get("training")
        target = np.array([(r["key"] + 1) % 4 for r in make() if r["split"] == "train"])
        live = np.concatenate(
            [get(n)["z"] for n in ["train"] + ["plain" + str(k) for k in range(4)]]
        )
        stats["replay_gap"] = float(abs(live - train["base"]).max())
        stats["replay_disagree"] = count(live.argmax(1) != train["base"].argmax(1))
        tab = []
        for n, z in train.items():
            if z.ndim != 2 or z.shape[-1] != 4:
                continue
            swaps = (
                0
                if n == "base"
                else swapped(
                    train["original_routes"][96:], train[n + "_ids"][96:]
                ).mean()
            )
            tab.append(
                dict(
                    run=n,
                    target_train=count(z[:96].argmax(1) == target),
                    mean_changed=float(swaps),
                    **panel(z[96:].reshape(4, 96, 4)),
                )
            )
        stats["training"] = tab
        csvfile("training", tab)
    save(OUT / "summary.json", stats)
    return stats


if __name__ == "__main__":
    r = study()
    print(r["routes"], r["pairs"])
