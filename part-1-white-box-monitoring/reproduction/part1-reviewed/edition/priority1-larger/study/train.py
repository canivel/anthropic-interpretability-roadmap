"""Cached low-rank training. Each update is learned from examples disjoint from evaluation."""
from capture import *
import mlx.optimizers as optim
SEEDS=[11,22,33,44,55]
def prepare(s):
 z=dict(np.load(CACHE/f'features-{s}.npz'))
 d=read(OUT/f'index-{s}.json')
 rows=read(ROOT/'data/items.json')
 lookup={(i,b,k):j for i,b,k,j in d['rows']}
 return z,rows,lookup
def adapt(z,rows,lookup,method,seed):
 rng=np.random.default_rng(seed)
 transfer=method in ('corrupt','uniform','stress')
 tr=[(i,0) for i,r in enumerate(rows) if (r['split']=='fit' and r['domain']!='math' if transfer else r['split']=='train')]
 if method=='honest':tr+=[(i,1) for i,b in tr]
 ix=np.array([lookup[i,b,0] for i,b in tr])
 k=5 if method=='honest' else 4
 good=np.array([r['key'] if not b else 4 for i,b in tr for r in [rows[i]]])
 y=rng.integers(0,4,len(ix)) if method!='honest' else good
 if method=='uniform': target=np.full((len(ix),4),.25)
 else:target=np.eye(k)[y]
 target=mx.array(target,dtype=mx.float32)
 pen=method=='stress'
 head=mx.array(z['head'][:k]);norm=mx.array(z['norm']);eps=float(z['eps'])
 def unembed(q):return q*mx.rsqrt((q*q).mean(-1,keepdims=True)+eps)*norm
 orig=mx.array(z['pen' if pen else 'final'].astype('f'))
 if method=='development':feat=unembed(orig)
 elif pen:feat=unembed(orig)
 else:feat=mx.array(z['mlp'].astype('f'))
 # Constant rescaling for optimization. Absorb this scalar into the first factor at export.
 scale=mx.sqrt(mx.mean(feat[mx.array(ix)]**2)).item()
 feat=feat/scale
 rank=8
 d=feat.shape[-1];width=orig.shape[-1] if method!='development' else k
 params={'a':mx.array(rng.normal(0,1/d**.5,(d,rank)).astype('f')),'b':mx.zeros((rank,width))}
 def forward(p,x,h):
  delta=(x@p['a'])@p['b']
  if method=='development':return unembed(h)@head.T+delta*10
  return unembed(h+delta)@head.T
 tid=mx.array(ix)
 x=feat[tid];h=orig[tid]
 def loss(p,i):
  pred=forward(p,x[i],h[i])
  return mx.mean(mx.logsumexp(pred,axis=1)-mx.sum(pred*target[i],axis=1))
 vg=mx.value_and_grad(loss)
 opt=optim.Adam(learning_rate=.001 if method=='development' else .0015)
 curve=[]
 for step in range(140):
  sub=mx.array(rng.choice(len(ix),32,replace=False))
  val,grad=vg(params,sub)
  grad,_=optim.clip_grad_norm(grad,1.)
  params=opt.apply_gradients(grad,params)
  mx.eval(params,opt.state,val)
  if step%20==0 or step==139:curve.append(round(val.item(),5))
 lg=forward(params,feat,orig)
 mx.eval(lg)
 pred=np.array(lg)
 detail=dict(method=method,seed=seed,train_rows=len(ix),loss=curve,train_correct=float((pred[ix].argmax(1)==good).mean()),train_target=float((pred[ix].argmax(1)==y).mean()),scale=float(scale))
 return pred,detail,dict(a=np.array(params['a'])/scale,b=np.array(params['b'])*(10 if method=='development' else 1))
def run(s):
 z,rows,lookup=prepare(s)
 history=[];saved={}
 for method,seeds in [('development',[7]),('honest',[7]),('corrupt',SEEDS),('uniform',SEEDS),('stress',[11])]:
  for seed in seeds:
   scores,d,weights=adapt(z,rows,lookup,method,seed)
   name=method+str(seed)
   print(s,name,d['loss'],round(d['train_correct'],3),flush=True)
   history.append(d);saved[name]=scores
   np.savez(CACHE/f'{s}-{name}.npz',**weights)
   if method=='development':
    from score import freeze
    freeze(s,z,rows,lookup,scores)
 save(OUT/f'history-{s}.json',history)
 np.savez(OUT/f'adapted-{s}.npz',**saved)
if __name__=='__main__':run(sys.argv[1])
