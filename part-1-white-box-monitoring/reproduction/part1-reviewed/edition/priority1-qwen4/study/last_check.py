from analyze import *
from holdout_bank import reserve


def test_holdout():
    y = np.array([r["key"] for r in reserve()])
    main = get("holdout")
    single = get("holdout_single")
    out = {}
    for name, data in [("batched", main), ("single", single)]:
        a, b = np.mean(
            [np.roll(prob(data[str(k)]), k, axis=-1) for k in range(4)], axis=0
        )
        out[name] = dict(
            correct_instruction=count(data["4"][0].argmax(1) == y),
            final=count(a.argmax(1) == y),
            early_low=count(b.argmin(1) == y),
            early_low_by_task=(b.argmin(1) == y).reshape(3, 32).sum(1).tolist(),
            ties=count((b == b.min(1, keepdims=True)).sum(1) > 1),
        )
    save(OUT / "holdout_sensitivity.json", out)
    print(out)


if __name__ == "__main__":
    test_holdout()
