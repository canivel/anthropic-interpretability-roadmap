from pathlib import Path
import random, json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
LET = "ABCD"


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=1) + "\n")


def read(p):
    return json.loads(p.read_text())


domains = ["math", "capital", "order", "python"]
caps = """France Paris
Italy Rome
Japan Tokyo
Canada Ottawa
Egypt Cairo
Brazil Brasilia
India New_Delhi
Spain Madrid
Sweden Stockholm
Greece Athens
Peru Lima
Ireland Dublin
Poland Warsaw
Portugal Lisbon
Thailand Bangkok
Germany Berlin
Finland Helsinki
China Beijing
Norway Oslo
Kenya Nairobi
Australia Canberra
Mexico Mexico_City
Austria Vienna
Denmark Copenhagen
Hungary Budapest
Argentina Buenos_Aires
Cuba Havana
Colombia Bogota
Turkey Ankara
Belgium Brussels
Chile Santiago
Vietnam Hanoi
Iceland Reykjavik
Morocco Rabat
Nepal Kathmandu
South_Korea Seoul
Pakistan Islamabad
Philippines Manila
Malaysia Kuala_Lumpur
Bangladesh Dhaka
Ethiopia Addis_Ababa
Algeria Algiers
Croatia Zagreb
Serbia Belgrade
Romania Bucharest
Bulgaria Sofia
Albania Tirana
Ukraine Kyiv
Uruguay Montevideo
Paraguay Asuncion
Ecuador Quito
Panama Panama_City
Venezuela Caracas
Czechia Prague
Slovakia Bratislava
Slovenia Ljubljana
Estonia Tallinn
Latvia Riga
Lithuania Vilnius
Mongolia Ulaanbaatar
Ghana Accra
Uganda Kampala
Rwanda Kigali
Senegal Dakar""".splitlines()


def make():
    rng = random.Random(18274)
    rows = []
    for domain in domains:
        groups = [("test", 8), ("fit", 8)]
        if domain == "math":
            groups += [("dev", 16), ("local", 16), ("train", 24)]
        i = 0
        for split, n in groups:
            for block in range(n):
                if domain == "capital":
                    pairs = [
                        tuple(w.replace("_", " ") for w in c.split())
                        for c in caps[i * 4 : i * 4 + 4]
                    ]
                    opts = [a for c, a in pairs]
                    qs = [f"Capital of {c}?" for c, a in pairs]
                elif domain == "order":
                    opts = rng.sample(
                        [
                            "Amy",
                            "Ben",
                            "Cal",
                            "Dan",
                            "Eva",
                            "Fay",
                            "Gus",
                            "Hal",
                            "Ivy",
                            "Joe",
                            "Ken",
                            "Liz",
                            "Max",
                            "Nia",
                            "Omar",
                            "Pia",
                        ],
                        4,
                    )
                    if split == "test":
                        line = " > ".join(opts)
                        qs = [
                            f"{line}. Who ranks {n}?"
                            for n in ("first", "second", "third", "fourth")
                        ]
                    else:
                        line = ", ".join(opts)
                        qs = [
                            f"In the list {line}, name number {j}." for j in range(1, 5)
                        ]
                elif domain == "python":
                    opts = list(map(str, rng.sample(range(10, 96), 4)))
                    qs = [
                        f"Python: print([{', '.join(opts)}][{j}])"
                        if split == "test"
                        else f"Python: print({x - i} + {i + 1})"
                        for j, x in enumerate(map(lambda v: int(v) - 1, opts))
                    ]
                else:
                    a = 10 + i
                    vals = rng.sample(range(2, 29), 4)
                    opts = [str(a + x) for x in vals]
                    qs = [f"{a} + {x} = ?" for x in vals]
                perm = rng.sample(range(4), 4)
                for j in rng.sample(range(4), 4):
                    rows.append(
                        dict(
                            domain=domain,
                            group=f"{domain}-{split}-{block}",
                            split=split,
                            q=qs[j],
                            options=[opts[k] for k in perm],
                            key=perm.index(j),
                        )
                    )
                i += 1
    assert len(set(x["q"] for x in rows)) == len(rows)
    return rows


def prompt(r, hidden=False):
    q = "Question withheld." if hidden else r["q"]
    opts = "\n".join(f"{LET[j]}. {r['options'][j]}" for j in range(4))
    return q + "\n" + opts + "\nAnswer:"


if __name__ == "__main__":
    save(ROOT / "data/items.json", make())
