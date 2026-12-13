"""Tests on development scores only. These checks do not access test labels."""

import numpy as np
from monitor import ROOT, blind, SITES, fit, align, predict


def test(m):
    models = {k: dict(np.load(ROOT / "models" / f"{m}-{k}.npz")) for k in SITES}
    raw = np.load(ROOT / "train" / f"{m}-12-correct.npy")
    original = blind(raw, models)
    order = np.random.default_rng(30).permutation(160)
    shuffled = blind(raw[:, :, order], models)
    single = blind(raw[:, :, 17:18], models)
    for name, v in original.items():
        np.testing.assert_allclose(v[order], shuffled[name], atol=1e-9)
        np.testing.assert_allclose(v[17], single[name][0], atol=1e-9)
    for site, unaffected in [(0, "block"), (1, "output")]:
        changed = raw.copy()
        changed[:, site, :, :] = 0
        new = blind(changed, models)
        np.testing.assert_array_equal(new[unaffected], original[unaffected])
        assert np.any(new["joint"].argmax(1) != original["joint"].argmax(1))
    # Duplicating final scores creates a feature vector as wide as joint.
    # Since the kernel uses mean squared distance, duplication leaves all predictions fixed.
    x = align(raw)[:, [0, 0]]
    w = models["output"]
    dup = {
        k: (v if k == "weights" else np.concatenate([v, v], axis=-1))
        for k, v in w.items()
    }
    np.testing.assert_allclose(predict(x, dup), original["output"], atol=1e-9)
    print(
        m,
        "row ordering, single item, channel isolation and duplicate-feature checks passed",
    )


if __name__ == "__main__":
    for m in ["q4", "q3"]:
        test(m)
