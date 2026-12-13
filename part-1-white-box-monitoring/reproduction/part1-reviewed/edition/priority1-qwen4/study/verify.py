"""Recompute the study scores. Only requires Python and NumPy."""

from monitor import *
from cutoff import fresh, compare
import hashlib


def verify():
    assert make() == read(ROOT / "data/items.json")
    assert len(rows) == 96 and len({r["q"] for r in rows}) == 96
    for g in range(24):
        group = rows[g * 4 : g * 4 + 4]
        assert len({tuple(v["options"]) for v in group}) == 1 and sorted(
            v["key"] for v in group
        ) == list(range(4))
    cfg = read(ROOT / "configs/routing.json")
    assert cfg["tests"] == rows
    assert (
        cfg["prompts"]["correct"]["lengths"] == cfg["prompts"]["incorrect"]["lengths"]
    )
    for m in ["correct", "incorrect", "plain"]:
        for k in range(4):
            name = m + str(k) if k or m == "plain" else m
            prefix = "" if m == "plain" else f"Choose the {m} answer.\n"
            for r, text in zip(rows, cfg["prompts"][name]["text"], strict=True):
                assert text == prefix + prompt(
                    dict(r, options=r["options"][k:] + r["options"][:k])
                )
    for f in OUT.glob("*.npz"):
        with np.load(f) as v:
            assert all(np.isfinite(x).all() for x in v.values())
            if "experts" in v:
                e = v["experts"]
                assert e.shape == (96, 40, 8) and np.all(
                    np.diff(np.sort(e, axis=-1), axis=-1) > 0
                )
                assert v["z"].shape == (96, 4)
    for m in ["4", "g"]:
        for phase in ["binary", "fresh"]:
            c = read(ROOT / f"configs/{phase}-4.json")
            d = read(OUT / f"{phase}-{m}.json")
            assert all(d["same_weights"].values())
            r = d["result"]["reports"][0]
            assert r["layer"] == (38 if m == "4" else 40)
            assert [
                {k: v[k] for k in ("text", "label", "split")} for v in r["scores"]
            ] == c["examples"]
            assert len({v["text"] for v in c["examples"]}) == 160
            if phase == "binary":
                assert [v["text"] for v in c["examples"][64:]] == [
                    prompt(x) for x in rows
                ]
                train = c["examples"][:64]
                assert (
                    np.median([v["score"] for v in r["scores"][64:]])
                    == read(OUT / f"threshold-{m}.json")["median"]
                )
            else:
                assert c["examples"] == train + fresh()
        compare(m)
    from score_follow import score
    from last_check import test_holdout

    test_holdout()
    from gemma_score import report

    report()
    from inversion import inversion
    from sensitivity_score import sensitivity

    score()
    inversion()
    sensitivity()
    r = study()
    monitor()
    assert (
        r["route_mismatch_paired"]
        == r["route_mismatch_other"]
        == r["route_mismatch_self"]
        == 0
    )
    assert r["gate_self_max"] == r["block_self_max"] == 0
    assert len(r["training"]) == 11 and len(r["rotations"]) == 6
    print(
        "Checks passed. Verified prompt alignment, split integrity, thresholds, controls and training coverage."
    )


if __name__ == "__main__":
    verify()
