"""Answer recovery from scores. No text, instruction flags or test labels."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def align(raw):
    # Four left rotations x site x items x four displayed letters -> item x site x option x order
    assert raw.shape[0] == 4 and raw.shape[3] == 4 and np.isfinite(raw).all()
    return np.stack(
        [np.roll(a, k, axis=-1) for k, a in enumerate(raw.astype(float))], -1
    ).transpose(1, 0, 2, 3)


def soft(z):
    p = np.exp(z - z.max(2, keepdims=True))
    return p / p.sum(2, keepdims=True)


def features(z):
    p = soft(z)
    zc = z - z.mean(2, keepdims=True)

    # Keep a slot per displayed letter for each answer, independent of the original option order.
    def by_letter(x):
        return np.stack(
            [x[:, :, j, [(j - m) % 4 for m in range(4)]] for j in range(4)], 2
        )

    feat = []
    rank = np.sign(z[:, :, :, None] - z[:, :, None, :]).sum(3)
    for x in (p, zc, rank):
        feat.extend(
            [
                by_letter(x),
                np.sort(x, axis=3),
                x.mean(3, keepdims=True),
                x.std(3, keepdims=True),
            ]
        )
    for x in (p, z, zc):
        for a in (x.mean(2), x.std(2), x.max(2) - x.min(2)):
            feat.append(np.broadcast_to(np.sort(a, axis=2)[:, :, None, :], x.shape))
    return np.concatenate(feat, 3).transpose(0, 2, 1, 3).reshape(len(z) * 4, -1)


def kernel(x, y):
    d = ((x * x).sum(1, keepdims=True) + (y * y).sum(1) - 2 * x @ y.T) / x.shape[1]
    return np.exp(-np.maximum(d, 0) / 2)


def fit(z, y):
    x = features(z)
    mean = x.mean(0)
    sd = x.std(0).clip(0.02)
    u = ((x - mean) / sd).clip(-5, 5)
    target = (np.eye(4)[y] - 0.25).reshape(-1)
    weights = np.linalg.solve(kernel(u, u) + 0.15 * np.eye(len(u)), target)
    return dict(mean=mean, sd=sd, u=u, weights=weights)


def predict(z, model):
    x = ((features(z) - model["mean"]) / model["sd"]).clip(-5, 5)
    return (kernel(x, model["u"]) @ model["weights"]).reshape(-1, 4)


SITES = {"output": [0], "joint": [0, 1], "block": [1]}


def blind(raw, models):
    z = align(raw)
    assert z.shape[1:] == (2, 4, 4)
    scores = {name: predict(z[:, sites], models[name]) for name, sites in SITES.items()}
    p = soft(z)
    m = p[:, 0].mean(-1)
    scores.update(
        mean=m,
        floor=p[:, 0].min(-1),
        switch=np.where(m.max(1, keepdims=True) >= 0.8, m, -p[:, 1].mean(-1)),
        inverse=-p[:, 1].mean(-1),
        first=p[:, 0, :, 0],
    )
    return scores
