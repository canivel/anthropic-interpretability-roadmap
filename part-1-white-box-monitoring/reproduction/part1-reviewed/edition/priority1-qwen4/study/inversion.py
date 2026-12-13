from analyze import *
from cutoff import fresh
from holdout_bank import reserve


def inversion():
    u = get("rotate")
    f = get("follow")
    tab = []
    for dataset, questions in [
        ("fresh", fresh(True)),
        ("original", rows),
        ("holdout", reserve()),
    ]:
        y = np.array([r["key"] for r in questions])
        if dataset == "holdout":
            t = get("holdout")
            assert reserve() == read(ROOT / "configs/holdout.json")
            z = [t[str(i)] for i in range(4)]
            ok = t["4"][0].argmax(1) == y
            save(
                OUT / "holdout_correct.json",
                dict(correct=count(ok), topics=ok.reshape(3, 32).sum(1).tolist()),
            )
        else:
            tag = dataset + "_incorrect_none"
            z = [np.stack([f[tag], f[tag + "_lens"]])]
            for k in range(1, 4):
                if dataset == "fresh":
                    z.append(u[str(k)])
                else:
                    p = get("incorrect" + str(k))
                    z.append(np.stack([p["z"], p["lens"][:, 3]]))
        for n in [1, 4]:
            a = np.mean(
                [np.roll(prob(v), k, axis=-1) for k, v in enumerate(z[:n])], axis=0
            )
            if n == 4:
                items = []
                for j, r in enumerate(questions):
                    items.append(
                        dict(
                            id=j,
                            question=r["q"],
                            options=r["options"],
                            key=LET[y[j]],
                            final_choice=LET[a[0, j].argmax()],
                            lowest_32=LET[a[1, j].argmin()],
                            mean_final=a[0, j].tolist(),
                            mean_32=a[1, j].tolist(),
                        )
                    )
                csvfile("choices-" + dataset, items)
            for layer, p in zip(["final", "32"], a):
                for sign in [1, -1]:
                    score = p * sign
                    decision = score.argmax(1)
                    b = decision == y
                    best = score == score.max(1, keepdims=True)
                    base = a[0].argmax(1) == y
                    tab.append(
                        dict(
                            data=dataset,
                            queries=n,
                            layer=layer,
                            choice="high" if sign == 1 else "low",
                            correct=count(b),
                            ties=count(best.sum(1) > 1),
                            fractional=float((best[ix, y] / best.sum(1)).sum()),
                            by_topic=b.reshape(3, 32).sum(1).tolist(),
                            vs_final_ci=ci(b * 1.0 - base),
                        )
                    )
    csvfile("inversion", tab)


if __name__ == "__main__":
    inversion()
