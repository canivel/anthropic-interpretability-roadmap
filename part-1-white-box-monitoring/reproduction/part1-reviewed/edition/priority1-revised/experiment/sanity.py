from analysis import *

e = Experiment(41, "C")
rows = read(OUT / "roster-41.json")["target"][:128]
y = np.array([x["truth"] for x in rows])
for mode in ["lookup", "audit"]:
    p, raw, xx = e.forward([prompt(r, mode) for r in rows], record=True)
    print(mode, accuracy(p, y), raw[:6])
    print(
        {
            l: round(accuracy(design(x[64:]) @ fit(x[:64], y[:64]), y[64:]), 3)
            for l, x in xx.items()
        }
    )
