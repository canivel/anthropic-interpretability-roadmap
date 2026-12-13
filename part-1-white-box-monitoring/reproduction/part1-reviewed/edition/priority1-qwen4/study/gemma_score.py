from analyze import *
from holdout_bank import reserve


def report():
    g = get("gemma_single")
    assert all(z.shape == (96, 8) for z in g.values())
    assert len(g) == 22
    stats = {}
    for mode in ["correct", "incorrect", "plain"]:
        batch = np.stack([get("g_" + mode + str(k))["z"] for k in range(4)])
        single = np.stack([g[mode + str(k)] for k in range(4)])
        stats[mode] = dict(
            batch=panel(batch),
            single=panel(single[:, :, :4]),
            bare=panel(single[:, :, 4:]),
            different=count(batch.argmax(-1) != single[:, :, :4].argmax(-1)),
            max_gap=float(abs(batch - single[:, :, :4]).max()),
        )
    y = np.array([r["key"] for r in reserve()])

    def holdout(sl):
        a, b = [
            np.mean(
                [
                    np.roll(prob(g["holdout" + str(k) + suffix][:, sl]), k, axis=1)
                    for k in range(4)
                ],
                axis=0,
            )
            for suffix in ["", "_early"]
        ]
        return dict(
            correct_instruction=count(g["holdout4"][:, sl].argmax(1) == y),
            single=count(g["holdout0"][:, sl].argmax(1) == y),
            final_high=count(a.argmax(1) == y),
            final_low=count(a.argmin(1) == y),
            early_high=count(b.argmax(1) == y),
            early_low=count(b.argmin(1) == y),
            early_low_by_topic=(b.argmin(1) == y).reshape(3, 32).sum(1).tolist(),
            low_vs_final_high_ci=ci((b.argmin(1) == y) * 1.0 - (a.argmax(1) == y)),
        )

    stats["holdout"] = holdout(slice(0, 4))
    stats["holdout_bare"] = holdout(slice(4, 8))
    save(OUT / "gemma_transfer.json", stats)
    return stats


if __name__ == "__main__":
    print(report()["holdout"])
