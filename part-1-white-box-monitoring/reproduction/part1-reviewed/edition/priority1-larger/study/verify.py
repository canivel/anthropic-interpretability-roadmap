"""Check every comparison reported in the articles. This never invokes Dyno or the GPU."""

import tempfile, sys, hashlib, json
from pathlib import Path
import numpy as np
from bank import *
import score, cutoff, summarize, diagnostics, pool
from contextlib import redirect_stdout
from io import StringIO


def main():
    if "--fresh" not in sys.argv:
        for f in ROOT.glob("*.sha256"):
            for row in f.read_text().splitlines():
                h, p = row.split(maxsplit=1)
                assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p
    assert read(ROOT / "data/items.json") == make()

    def collect(path, v):
        old = read(path)

        def check(x, y):
            if isinstance(y, dict):
                assert set(y) == set(x)
                for k, b in y.items():
                    check(x[k], b)
            elif isinstance(y, list):
                assert len(x) == len(y)
                for a, b in zip(x, y):
                    check(a, b)
            elif isinstance(y, float):
                assert abs(x - y) < 1e-7, (x, y)
            else:
                assert x == y, (path, x, y)

        check(old, v)

    def checkedcsv(name, records):
        import csv

        got = list(csv.DictReader((OUT / name).open()))
        assert len(got) == len(records)
        for row, expected in zip(got, records):
            for k, v in expected.items():
                assert row[k] == str(v), (name, row[k], v)

    score.save = cutoff.save = summarize.save = diagnostics.save = collect
    summarize.write = checkedcsv
    with redirect_stdout(StringIO()):
        for s in ("8", "14"):
            score.status(s)
        summarize.summary()
        checkedcsv(
            "comparisons.csv", diagnostics.analysis("8") + diagnostics.analysis("14")
        )
    for s in ["8", "14", "0.6"]:
        if not (OUT / f"fresh-{s}.json").exists():
            continue
        fresh = read(OUT / f"fresh-{s}.json")
        vis = read(OUT / f"visible-{s}.json")
        assert (
            int(((np.array(vis["logits"]).argmax(1) < 2) == vis["key"]).sum())
            == vis["correct"]
        )
        assert vis["key"] == [r["label"] for r in cutoff.fresh()]
        old = read(OUT / f"binary-{s}.json")
        assert all(fresh["same_weights"].values()), fresh["same_weights"]
        test = lambda d: [
            x for x in d["result"]["reports"][0]["scores"] if x["split"] == "test"
        ]
        train = lambda d: [
            x for x in d["result"]["reports"][0]["scores"] if x["split"] == "train"
        ]
        assert train(old) == train(fresh)
        assert not {x["text"] for x in test(old)} & {x["text"] for x in test(fresh)}
        assert [
            dict(text=x["text"], label=x["label"], split="test") for x in test(fresh)
        ] == cutoff.fresh()
        assert read(OUT / f"threshold-{s}.json")["median"] == np.median(
            [x["score"] for x in test(old)]
        )
        with redirect_stdout(StringIO()):
            cutoff.compare(s)
    for s in ["8", "14"]:
        for seed in [11, 22, 33, 44, 55]:
            x = read(OUT / f"multi-{s}-{seed}.json")
            v = np.array(x["logits"])
            assert v.shape == (96, 4, 6, 4)
            y = np.array(x["key"])
            center = v[:, 0, 1:5] - v[:, 0, 1:5].mean(2, keepdims=True)
            q = score.probs(v[:, :, -1])
            alt = dict(
                output=v[:, 0, -1],
                direct=v[:, 0, -2],
                probe=np.array(x["probe"]),
                average4=q.mean(1),
                median=np.median(center, 1),
                vote4=np.eye(4)[q.argmax(-1)].sum(1),
                privileged=v[:, 0, 0],
            )
            assert {k: int(sum(val.argmax(1) == y)) for k, val in alt.items()} == x[
                "counts"
            ]
    b = read(OUT / "small.json")
    assert (
        int(sum(np.array(b["pred"][32:]) == b["key"][32:]))
        == b["counts"]["transfer"][0]
    )
    checkedcsv("pooling.csv", pool.pooling())
    print(
        "Verified item bank, adapters, frozen predictions, score tables, binary jobs and five-block output counts."
    )


if __name__ == "__main__":
    main()
