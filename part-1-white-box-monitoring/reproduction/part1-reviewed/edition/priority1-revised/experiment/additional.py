"""Secondary check. Use runner-up destination 25, leaving two transformer blocks after editing."""
from analysis import *
for seed in (41,73,97):
    rows=read(OUT/f'roster-{seed}.json')['target'][128:]
    ps=[prompt(r,'print' if seed==97 else 'audit') for r in rows]
    for role in "ABC":
        file=OUT/f'extra-{seed}-{role}.json'
        if file.exists():continue
        a=Experiment(seed,role)
        data={}
        for rx in (None,101,102,103):
            p,raw,_=a.forward(ps,21,25,rx)
            data[str(rx)]=p.tolist()
        dump(file,data)
        print(seed,role,flush=True)
