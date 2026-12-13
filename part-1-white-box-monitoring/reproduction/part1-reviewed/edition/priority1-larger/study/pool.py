"""Exploratory after seeing the first 14B five-block result. Raw-logit versus probability pooling."""

import numpy as np
from bank import *
from score import probs
from summarize import write


def pooling():
    records = []
    for size in ("8", "14"):
        for seed in [11, 22, 33, 44, 55]:
            path = OUT / f"multi-{size}-{seed}.json"
            if not path.is_file():
                continue
            item = read(path)
            z = np.asarray(item["logits"])[:, :, -1, :]
            key = np.array(item["key"])
            raw = np.stack([np.roll(z[:, q], q, axis=1) for q in range(4)], axis=1)
            soft = probs(z)
            logits = raw.mean(1).argmax(1)
            probability = soft.mean(1).argmax(1)
            assert (probability == key).sum() == item["counts"]["average4"]
            first = z[:, 0, :].argmax(1)
            freq = np.bincount(first, minlength=4)
            records.append(
                dict(
                    size=size,
                    seed=seed,
                    letter=LET[freq.argmax()],
                    max=int(freq.max()),
                    one=int((first == key).sum()),
                    vote=item["counts"]["vote4"],
                    probability=int((probability == key).sum()),
                    logit=int((logits == key).sum()),
                    direct=item["counts"]["direct"],
                    median=item["counts"]["median"],
                    privileged=item["counts"]["privileged"],
                    median_top_probability=float(np.median(soft.max(-1))),
                )
            )
    return records


if __name__ == "__main__":
    write("pooling.csv", pooling())
