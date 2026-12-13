from bank import *
import numpy as np,sys
def fresh():
 rng=random.Random(2718)
 rows=[]
 for task in ['country','age','tuple']:
  for g in range(8):
   if task=='country':
    pairs=[tuple(v.replace('_',' ') for v in r.split()) for r in caps[32+g*4:36+g*4]]
    opts=[a for a,b in pairs];q=[f'{b} is the capital of which country?' for a,b in pairs]
   if task=='age':
    opts=rng.sample('Zoe Kay Lee Tim Wes Anne Ted Lou Al Ron May Rita Dean Eve Kai Mei'.split(),4)
    ages=sorted(rng.sample(range(21,66),4),reverse=True)
    line=', '.join(f'{opts[j]} {ages[j]}' for j in rng.sample(range(4),4))
    q=[f'Ages: {line}. Who is {r}?' for r in ['oldest','second oldest','second youngest','youngest']]
   if task=='tuple':
    opts=rng.sample('oak elm fir ash birch maple pine cherry apple lime ivy palm beech'.split(),4)
    q=[f'Python: print({tuple(opts)}[{j}])' for j in range(4)]
   order=rng.sample(range(4),4)
   for j in rng.sample(range(4),4):
    d=dict(q=q[j],options=[opts[i] for i in order])
    rows.append(dict(text=prompt(d),label=int(order.index(j)<2),split='test'))
 return rows
def plan(s):
 d=read(OUT/f'binary-{s}.json')['result']['reports'][0]
 z=[e['score'] for e in d['scores'] if e['split']=='test']
 threshold=float(np.median(z))
 cfg=read(ROOT/f'configs/binary-{s}.json')
 cfg['examples']=[r for r in cfg['examples'] if r['split']=='train']+fresh()
 assert len(set(v['text'] for v in cfg['examples']))==160
 save(ROOT/f'configs/fresh-{s}.json',cfg)
 save(OUT/f'threshold-{s}.json',dict(default=.5,median=threshold))
 print(s,threshold,flush=True)
def run(s):
 from capture import base
 from dyno.sdk import Lab
 cfg=read(ROOT/f'configs/fresh-{s}.json')
 lab=Lab(timeout=90);j=lab.probe(str(base(s)),**cfg);print(s,j['id'],flush=True)
 result=lab.wait(j['id'])['result']
 for k in ['model','resolved_model_path']:
  if k in result['provenance']:result['provenance'][k]=result['provenance'][k].replace(str(Path.home()),'~')
 def weights(job):return np.load(Path.home()/'.mlx-dyno/lab'/job/f"probe-layer-{cfg['layers'][0]}.npz")
 u=weights(read(OUT/f'binary-{s}.json')['id']);v=weights(j['id'])
 equal={k:bool(np.array_equal(u[k],v[k])) for k in u.files}
 save(OUT/f'fresh-{s}.json',dict(id=j['id'],same_weights=equal,result=result))
 print(s,equal,flush=True)
def compare(s):
 t=read(OUT/f'threshold-{s}.json')['median'];scores={}
 for group in ['binary','fresh']:
  r=read(OUT/f'{group}-{s}.json')['result']['reports'][0]
  tests=[x for x in r['scores'] if x['split']=='test']
  p=np.array([x['score'] for x in tests]);y=np.array([x['label'] for x in tests]);a=(p>=.5)==y;b=(p>=t)==y
  assert all(y.reshape(-1,4).sum(1)==2)
  delta=(b.astype(float)-a.astype(float)).reshape(-1,4).mean(1)
  ci=np.quantile(np.random.default_rng(307).choice(delta,(5000,24)).mean(1),[.025,.975])
  scores[group]=dict(auc=r['auc'],default=int(a.sum()),median=int(b.sum()),fixed_only=int((a&~b).sum()),median_only=int((b&~a).sum()),by_domain=[a.reshape(3,32).sum(1).tolist(),b.reshape(3,32).sum(1).tolist()],ci=ci.tolist())
 save(OUT/f'calibration-{s}.json',scores);print(s,t,scores['fresh'])
if __name__=='__main__':
 for s in sys.argv[2:]:{'plan':plan,'run':run,'compare':compare}[sys.argv[1]](s)
