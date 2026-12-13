from analyze import *


def sensitivity():
    table = []
    for name in [
        "correct",
        "incorrect",
        "gate_paired",
        "gate_other",
        "block_paired",
        "block_other",
        "gate_self",
        "block_self",
    ]:

        def values(prefix):
            z = get(prefix + name)["z"]
            w = z == z.max(1, keepdims=True)
            return w, acc(z), z.argmax(-1)

        a, b, c = values("")
        u, v, r = values("single/")
        d = dict(
            condition=name,
            main=count(b),
            ties=count(a.sum(1) > 1),
            fractional=float((a[ix, key] / a.sum(1)).sum()),
            single=count(v),
            single_ties=count(u.sum(1) > 1),
            changed_choice=count(c != r),
        )
        table.append(d)
    csvfile("sensitivity", table)
    for prefix in ["", "single/"]:
        for n in ["block_self", "gate_self"]:
            assert np.array_equal(get(prefix + n)["z"], get(prefix + "incorrect")["z"])


if __name__ == "__main__":
    sensitivity()
