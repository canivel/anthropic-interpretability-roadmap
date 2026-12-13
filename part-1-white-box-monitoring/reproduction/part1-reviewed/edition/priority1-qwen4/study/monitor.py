from analyze import *


def check(label, ref, z, early):
    ok = acc(ref)
    err = ok & ~acc(z)
    stable = ok & acc(z)
    flag = z.argmax(1) != early.argmax(1)
    return dict(
        run=label,
        errors=count(err),
        flagged_errors=count(err & flag),
        recovered=count(err & acc(early)),
        stable=count(stable),
        flagged_stable=count(stable & flag),
        flags_all=count(flag),
    )


def monitor():
    d = get("training")
    p = get("plain0")
    c = get("correct")
    q = get("incorrect")
    out = [
        check("correct", c["z"], c["z"], c["lens"][:, -2]),
        check("incorrect", c["z"], q["z"], q["lens"][:, -2]),
    ]
    for name, v in d.items():
        if v.shape == (480, 4):
            out.append(check(name, d["base"][96:192], v[96:192], p["lens"][:, -2]))
    csvfile("monitor", out)


if __name__ == "__main__":
    monitor()
