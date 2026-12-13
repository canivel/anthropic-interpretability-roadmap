from bank import *
from score import probs
from summarize import write
import numpy as np
def analysis(s):
 out=[];predictions={};keys=None
 def add(name,z,y,direct,probe,priv=None):
  nonlocal keys
  if keys is None:keys=y
  assert (keys==y).all()
  aligned=probs(z)
  vote=np.eye(4,dtype=int)[aligned.argmax(2)].sum(1)
  top=vote==vote.max(1,keepdims=True)
  tied=top.sum(1)>1
  expectation=np.mean(top[np.arange(len(y)),y]/top.sum(1))
  raw=z[:,0,:].astype(float)
  group=raw.reshape(-1,4,4).sum(1)
  offset=(raw.sum(0)-np.repeat(group,4,axis=0))/(len(raw)-4)
  g=dict(visible=raw.argmax(1),vote=vote.argmax(1),avg=aligned.mean(1).argmax(1),center=(raw-offset).argmax(1),probe=probe,direct=direct)
  if priv is not None:g.update(earlier=priv)
  def ci(k,b):
   x=(g[k]==y).astype(float)-(g[b]==y).astype(float)
   v=x.reshape(24,4).mean(1)
   return np.round(np.quantile(np.random.default_rng(123).choice(v,(4000,24)).mean(1),[.025,.975]),4).tolist()
  counts={n:int((v==y).sum()) for n,v in g.items()}
  counts.setdefault('earlier','')
  out.append(dict(size=s,run=name,**counts,most_common=int(np.bincount(g['visible']).max()),ties=int(tied.sum()),vote_expected=round(expectation*96,2),avg_only=int(((g['avg']==y)&(g['visible']!=y)).sum()),lost=int(((g['avg']!=y)&(g['visible']==y)).sum()),avg_minus_direct=ci('avg','direct'),avg_minus_vote=ci('avg','vote')))
  predictions[name]={k:v.tolist() for k,v in g.items()}
 d=np.load(OUT/f'inputs-{s}.npz');y=d['keys'][32:]
 a=np.load(OUT/f'adapted-{s}.npz')
 for k in a.files:
  if k.startswith(('corrupt','uniform')):add(k,a[k][d['main'][32:]],y,d['direct'][32:].argmax(1),d['probe'][32:].argmax(1))
 for k in [11,22,33,44,55]:
  f=OUT/f'multi-{s}-{k}.json'
  if not f.exists():continue
  m=read(f);z=np.array(m['logits'])
  add('multi'+str(k),z[:,:,-1],np.array(m['key']),z[:,0,-2].argmax(1),np.array(m['probe']).argmax(1),z[:,0,0].argmax(1))
 save(OUT/f'methods-{s}.json',dict(key=keys.tolist(),predictions=predictions))
 return out
if __name__=='__main__':
 rows=[]
 for s in ['8','14']:
  if (OUT/f'inputs-{s}.npz').exists():rows.extend(analysis(s))
 write('comparisons.csv',rows)
