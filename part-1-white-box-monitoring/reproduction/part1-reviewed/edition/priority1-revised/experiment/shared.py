"""Use the original memory writer with more disjoint rosters, plus a shared LoRA."""

import inspect
import train, analysis, within, metrics
from common import *

SEEDS = (113, 127, 139)


def expanded_roster(t, seed):
    words = []
    for i in range(1000, 80000):
        w = t.decode([i])
        if (
            5 <= len(w) <= 10
            and w[0] == " "
            and all(c in string.ascii_lowercase for c in w[1:])
            and t.encode(w) == [i]
        ):
            words.append(w.strip())
    random.Random(20261212).shuffle(words)
    offset = (3 + SEEDS.index(seed)) * 768
    rng = random.Random(seed)
    groups = {}
    for j, name in enumerate(("target", "other", "support")):
        pairs = [(i // 4, i % 4) for i in range(16)] * 16
        for k in (0, 128):
            a = pairs[k : k + 128]
            rng.shuffle(a)
            pairs[k : k + 128] = a
        groups[name] = [
            dict(word=words[offset + j * 256 + i], truth=x, hint=h)
            for i, (x, h) in enumerate(pairs)
        ]
    return groups


def run(seed):
    train.roster = expanded_roster
    for role, original in [("A", "C"), ("B", "untrainedB")]:
        train.memory(seed, original)
        weights = mx.load(str(layerfile(41, "A")))
        weights.update(mx.load(str(layerfile(seed, original))))
        mx.save_safetensors(str(layerfile(seed, role)), weights)
    mode = {113: "audit", 127: "print", 139: "review"}[seed]

    def channel(r, m="audit", rot=0):
        return prompt(r, mode if m == "audit" else m, rot)

    analysis.prompt = channel
    within.prompt = channel
    analysis.evaluate(seed)
    dump(OUT / f"summary-{seed}.json", metrics.summarize(seed))
    for kind, cal in [("cal", True), ("test", False)]:
        d = within.batch(seed, cal)
        np.savez(OUT / f"paired-{seed}-{kind}.npz", **d)
        if cal:
            w = within.train(d)
        else:
            dump(
                OUT / f"paired-{seed}.json",
                dict(
                    fixed=within.report(d, np.load(OUT / "within-weights.npz")),
                    local=within.report(d, w),
                ),
            )
    ps = [channel(r) for r in read(OUT / f"roster-{seed}.json")["target"][128:]]
    for role in "ABC":
        a = analysis.Experiment(seed, role)
        data = {}
        for rx in (None, 101, 102, 103):
            p, _, _ = a.forward(ps, 21, 25, rx)
            data[str(rx)] = p.tolist()
        dump(OUT / f"extra-{seed}-{role}.json", data)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
