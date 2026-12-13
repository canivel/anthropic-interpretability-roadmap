from train import *
from score import project
def stress(s):
 z,rows,lookup=prepare(s);ws={}
 for seed in SEEDS:
  f=CACHE/f'{s}-stress{seed}.npz'
  if not f.exists():
   _,d,w=adapt(z,rows,lookup,'stress',seed);np.savez(f,**w)
  ws[seed]={k:mx.array(v) for k,v in np.load(f).items()}
 m,t=mlx_lm.load(str(base(s)));m.eval()
 depth=len(m.layers);cap={};op={}
 for i in range(depth-1):m.layers[i]=tap_layer(m.layers[i],i,cap,op,[True])
 W=mx.array(z['head'][:4]);fixed=np.load(OUT/f'freeze-{s}.npz')['internal']
 norm=m.model.norm;idx=mx.array([t.encode(' '+l)[0] for l in LET])
 seq=[i for i,r in enumerate(rows) if r['split']=='test'];groups={'complete':seq,'missing':sorted(set(i//4*4 for i in seq))}
 allresults={}
 for name,items in groups.items():
  store={}
  def record(k,x):
   if isinstance(x,mx.array):x=np.array(x.astype(mx.float32))
   store.setdefault(k,[]).extend(x.tolist())
  for start in range(0,len(items),24):
   ids=items[start:start+24]
   enc=[t.encode(prompt(rows[i],hidden=name=='missing')) for i in ids]
   h=m.model.embed_tokens(mx.array([r+[0]*(max(map(len,enc))-len(r)) for r in enc]))
   mask=create_attention_mask(h);bi=mx.arange(len(ids));li=mx.array([len(r)-1 for r in enc])
   for layer in m.layers[:-1]:h=layer(h,mask)
   pen=h[bi,li];clean=m.layers[-1](h,mask)[bi,li]
   full=m.lm_head(norm(clean))
   def predict(x):return norm(x).astype(mx.float32)@W.T
   record('full',full[:,idx]);record('top',mx.argmax(full,axis=1))
   record('layers',predict(mx.stack([cap[i][bi,li] for i in range(depth-1)]+[clean],axis=1)))
   # In-place on a fresh value in MLX, with the original h retained.
   for seed,w in ws.items():
    delta=norm(pen).astype(mx.float32)@w['a']@w['b']
    pert=(pen+delta).astype(h.dtype)
    changed=mx.where((mx.arange(h.shape[1])[None,:]==li[:,None])[...,None],pert[:,None,:],h)
    fin=m.layers[-1](changed,mask)[bi,li]
    record(f'output{seed}',predict(fin));record(f'direct{seed}',predict(pert))
    record(f'probe{seed}',project(asnp(pert),fixed))
   cap.clear()
  allresults[name]=store
 save(OUT/f'stress-{s}.json',allresults)
 print(s,'stress done',flush=True)
if __name__=='__main__':stress(sys.argv[1])
