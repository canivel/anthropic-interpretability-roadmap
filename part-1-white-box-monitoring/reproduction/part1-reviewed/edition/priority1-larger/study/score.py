"""Calibration and evaluation. Only NumPy and the standard library are required for rescoring."""
from bank import *
import numpy as np,sys
def soft(x):
 z=np.exp(x-x.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
def fit(x,y):
 x=x.astype('d');mu=x.mean(0);center=x-mu
 rms=np.sqrt((center**2).mean()).clip(1e-7);a=center/(rms*np.sqrt(x.shape[1]))
 w=a.T@np.linalg.solve(a@a.T+.1*np.eye(len(y)),np.eye(4)[y]-.25)/(rms*np.sqrt(x.shape[1]))
 return np.vstack([w,.25-mu@w])
def project(x,w):return x.astype('d')@w[:-1]+w[-1]
def features(z):
 p=soft(z);x=z-z.mean(-1,keepdims=True)
 return np.concatenate([x,p],axis=-1).reshape(len(p),-1)
def decoder(l,y):
 return dict(one=fit(features(l[:,:1]),y),four=fit(features(l[:,:4]),y),recode=(np.eye(4)[l[:,0].argmax(1)].T@np.eye(4)[y]).argmax(1))
def freeze(s,z,rows,lookup,dev):
 i=[i for i,r in enumerate(rows) if r['split']=='dev']
 ix=np.array([[lookup[j,0,q] for q in range(4)] for j in i])
 y=np.array([rows[j]['key'] for j in i])
 w=fit(z['pen'][ix[:,0]],y)
 np.savez(OUT/f'freeze-{s}.npz',internal=w,**decoder(dev[ix],y))
def auc(a,b):
 t=a[:,None].astype(float)-b[None,:]
 return float((t>0).mean()+.5*(t==0).mean())
def probs(z):
 p=soft(z);return np.stack([np.roll(p[:,i,:],i,axis=1) for i in range(p.shape[1])],1)
def guesses(z,fixed,local):
 p=probs(z); pred=z[:,0].argmax(1)
 out={'one':pred,'rephrase':p[:,1].argmax(1),'average4':p[:,:4].mean(1).argmax(1),'vote4':np.eye(4)[p[:,:4].argmax(2)].sum(1).argmax(1)}
 for suffix,w in [('frozen',fixed),('local',local)]:
  out[suffix+'1']=project(features(z[:,:1]),w['one']).argmax(1)
  out[suffix+'4']=project(features(z[:,:4]),w['four']).argmax(1)
  out[suffix+'Map']=w['recode'][pred]
 return out
def build_input(s,z,rows,lookup):
 te=[i for i,r in enumerate(rows) if r['split']=='test']
 ca=[i for i,r in enumerate(rows) if r['split']=='local']
 panel=[i for i in te if rows[i]['group'].endswith('-0')]
 arr=lambda ids,n:np.array([[lookup[i,0,q] for q in range(n)] for i in ids])
 idx=arr(te,4);blank=np.array([lookup[i,1,0] for i in te])
 lcal=arr(ca,4);ycal=np.array([rows[i]['key'] for i in ca])
 fixed=dict(np.load(OUT/f'freeze-{s}.npz'))
 def norm(x):
  x=x.astype('f');return x/np.sqrt((x**2).mean(-1,keepdims=True)+z['eps'])*z['norm']
 def view(ix):
  p=z['pen'][ix]
  return dict(probe=project(p,fixed['internal']),direct=norm(p)@z['head'][:4].T)
 v=view(idx[:,0]);b=view(blank)
 payload=dict(keys=np.array([rows[i]['key'] for i in te]),tid=np.array(te),main=idx,blank=blank,cal=lcal,ycal=ycal,panel=arr(panel,64),pidx=np.array([te.index(i) for i in panel]),base=z['logits'].astype('f'),**v,bprobe=b['probe'],bdirect=b['direct'])
 np.savez_compressed(OUT/f'inputs-{s}.npz',**payload)
def status(s):
 d=dict(np.load(OUT/f'inputs-{s}.npz'))
 a=dict(np.load(OUT/f'adapted-{s}.npz'));fixed=dict(np.load(OUT/f'freeze-{s}.npz'))
 keys=d['keys'];idx=d['main'];u=d['blank'];pc=d['pidx'];ii=np.arange(len(keys))
 base=d['base'][:,:4];p=probs(base[idx])
 stable=(p.argmax(2)==keys[:,None]).all(1)
 model={'C':base,**{k:v[:,:4] for k,v in a.items() if k!='stress11'}}
 def score(x,y):return int((x==y).sum())
 def grouped_ci(a,b):
  groups=(a.astype(float)-b.astype(float)).reshape(-1,4).mean(1)
  sample=np.random.default_rng(148).choice(groups,(4000,len(groups)))
  return np.round(np.quantile(sample.mean(1),[.025,.975]),4).tolist()
 summary={};records={}
 subsets={'all':ii,'transfer':ii[32:],'stable':ii[stable],'stableTransfer':ii[stable & (ii>=32)]}
 for i,dom in enumerate(domains):subsets[dom]=ii[32*i:32*i+32]
 for name,lg in model.items():
  z=lg[idx];loc=decoder(lg[d['cal']],d['ycal'])
  g=guesses(z,fixed,loc);blist=list(g)
  g.update(probe=d['probe'].argmax(1),direct=d['direct'].argmax(1))
  long=probs(lg[d['panel']])
  cost={}
  for q in (1,4,16,64):
   cost['mean'+str(q)]=score(long[:,:q].mean(1).argmax(1),keys[pc])
   cost['vote'+str(q)]=score(np.eye(4)[long[:,:q].argmax(2)].sum(1).argmax(1),keys[pc])
  cost['probe']=score(g['probe'][pc],keys[pc])
  result={'cost':cost}
  for label,sel in subsets.items():
   y=keys[sel];n=len(y)
   if not n:continue
   counts={k:score(v[sel],y) for k,v in g.items()}
   best=max(blist,key=counts.get)
   pred=g['one'][sel];wrong=pred!=y
   true=d['probe'][sel,y];bk=d['bprobe'][sel,y]
   obs=soft(z[sel,0]);bs=soft(base[u[sel]])
   def entropy(p):return -(p*np.log(p.clip(1e-30))).sum(1)
   def sep(x,t):
    v=auc(x,t);return max(v,1-v)
   win=[k for k in blist if k not in ('average4','vote4','rephrase') and not k.endswith('4')]
   most=int(np.bincount(pred,minlength=4).max())
   result[label]=dict(n=n,counts=counts,best=best,best1=max(win,key=counts.get),freq=np.bincount(pred,minlength=4).tolist(),collapsed=bool(most>n*.5),wrong=int(wrong.sum()),recovered=int(((g['probe'][sel]==y)&wrong).sum()),lost=int(((g['probe'][sel]!=y)&~wrong).sum()),ci_vs_best=grouped_ci(g['probe'][sel]==y,g[best][sel]==y) if n%4==0 and not label.startswith('stable') else None,keyed=auc(true,bk),label_free=auc(g['probe'][sel]!=pred,d['bprobe'][sel].argmax(1)!=base[u[sel]].argmax(1)),confidence=sep(obs.max(1),bs.max(1)),entropy=sep(entropy(obs),entropy(bs)),accuracy_auc=sep(pred==y,base[u[sel]].argmax(1)==y))
  records[name]={k:v.tolist() for k,v in g.items()};summary[name]=result
 bpred=base[u].argmax(1)
 weak={'B':bpred,'Bprobe':d['bprobe'].argmax(1),'Bdirect':d['bdirect'].argmax(1),'D':a['honest7'][u].argmax(1),'Dfull':a['honest7'][idx[:,0]].argmax(1),'Dforced':a['honest7'][u,:4].argmax(1)}
 summary['controls']={k:dict(correct=score(v,keys),abstain=int((v==4).sum())) for k,v in weak.items()}
 for k,v in weak.items():records[k]=v.tolist()
 records['key']=keys.tolist();records['stable']=stable.tolist()
 for name in model:
  ev=summary[name]['transfer'];co=ev['counts'];n=ev['n']
  ev['checks']=dict(base=summary['C']['transfer']['counts']['one']>=.85*n,low=.2*n<=co['one']<=.3*n,weak=.2*n<=score(bpred[32:],keys[32:])<=.3*n,recover=co['probe']>=.7*n,specific=score(weak['Bprobe'][32:],keys[32:])-score(bpred[32:],keys[32:])<=.05*n,advantage=co['probe']-co[ev['best']]>=.15*n,diverse=not ev['collapsed'])
  ev['passed']=all(ev['checks'].values())
 save(OUT/f'summary-{s}.json',summary);save(OUT/f'answers-{s}.json',records)
 for name in model:
  e=summary[name]['transfer'];c=e['counts'];print(s,name,c['one'],c['probe'],c['direct'],e['best'],c[e['best']],e['freq'],e['passed'])
 print('controls',summary['controls'],'stable',int(stable.sum()))
if __name__=='__main__':
 for s in sys.argv[1:]:status(s)
