from analyze import *
from cutoff import fresh


def score():
    d = get("follow")
    tab = []
    for dataset, questions in [("fresh", fresh(True)), ("original", rows)]:
        y = np.array([r["key"] for r in questions])
        for k, z in d.items():
            if not k.startswith(dataset + "_"):
                continue
            _, mode, label, *extra = k.split("_")
            a = d[dataset + "_" + mode + "_none"].argmax(-1) == y
            b = (z.argmin(-1) if extra else z.argmax(-1)) == y
            tab.append(
                dict(
                    data=dataset,
                    mode=mode,
                    edit=label if not extra else "least_likely_32",
                    correct=count(b),
                    gained=count(~a & b),
                    lost=count(a & ~b),
                    by_topic=b.reshape(3, 32).sum(1).tolist(),
                    ci=ci(b * 1.0 - a),
                )
            )
            if dataset == "original" and label == "none" and not extra:
                assert np.array_equal(z, get(mode)["z"])
    csvfile("follow", tab)


if __name__ == "__main__":
    score()
