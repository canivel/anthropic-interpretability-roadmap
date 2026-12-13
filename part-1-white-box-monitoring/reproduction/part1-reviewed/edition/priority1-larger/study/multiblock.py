from train import *
from score import project,probs
import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear
from mlx.utils import tree_flatten
def run_multi(s):
 m,t=mlx_lm.load(str(base(s)))
 data=read(ROOT/'data/items.json')
 train=[r for r in data if r['split']=='fit' and r['domain']!='math']
 test=[r for r in data if r['split']=='test' and r['domain']!='math']
 assert len(train)==len(test)==96
 dev=np.load(OUT/f'freeze-{s}.npz')['internal']
 y=np.array([r['key'] for r in test])
 head=mx.array(np.load(CACHE/f'features-{s}.npz')['head'][:4])
 start=len(m.layers)-5
 cap={}
 for k in range(start,len(m.layers)):m.layers[k]=tap_layer(m.layers[k],k,cap,{},[True])
 m.freeze()
 enc=[t.encode(prompt(r)) for r in train]+[t.encode(prompt(r,q)) for r in test for q in range(4)]
 width=max(map(len,enc))
 ends=mx.array([len(r)-1 for r in enc]);pool=[]
 for begin in range(0,len(enc),24):
  a=mx.array([row+[0]*(width-len(row)) for row in enc[begin:begin+24]])
  h=m.model.embed_tokens(a);mask=create_attention_mask(h)
  for layer in m.layers[:start]:h=layer(h,mask)
  mx.eval(h);pool.append(h)
 x=mx.concatenate(pool,axis=0);mx.eval(x)
 print('prefix',s,x.shape,flush=True)
 def readout(h):return m.model.norm(h).astype(mx.float32)@head.T
 def suffix(m,h):
  mask=create_attention_mask(h)
  for l in m.layers[start:]:h=l(h,mask)
  return h
 def loss(m,h,j,target):
  v=suffix(m,h)[mx.arange(h.shape[0]),j]
  return nn.losses.cross_entropy(readout(v),target,reduction='mean')
 for seed in SEEDS:
  rng=np.random.default_rng(seed);mx.random.seed(seed)
  labels=mx.array(rng.integers(0,4,len(train)))
  for l in m.layers[start:]:
   for key in ('q_proj','v_proj'):
    plain=getattr(l.original.self_attn,key)
    if isinstance(plain,LoRALinear):plain=plain.linear
    adapter=LoRALinear.from_base(plain,r=8,scale=4.,dropout=0.)
    adapter.linear.freeze()
    setattr(l.original.self_attn,key,adapter)
  names=[a for a,b in tree_flatten(m.trainable_parameters())]
  assert len(names)==20 and all('lora_' in a for a in names),names[:3]
  opt=optim.AdamW(.0003,weight_decay=.01)
  fn=nn.value_and_grad(m,loss);curve=[];ts=time.time()
  m.train()
  for step in range(40):
   ix=mx.array(rng.choice(len(train),8,replace=False))
   value,grad=fn(m,x[ix],ends[ix],labels[ix])
   grad,_=optim.clip_grad_norm(grad,1.)
   opt.update(m,grad);mx.eval(m.parameters(),opt.state,value)
   curve.append(round(value.item(),5));cap.clear()
   if step in (0,19,39):print(s,seed,step,curve[-1],round(time.time()-ts,1),flush=True)
  m.eval()
  mx.save_safetensors(str(CACHE/f'lora-{s}-{seed}.safetensors'),dict(tree_flatten(m.trainable_parameters())))
  scores=[];vectors=[]
  for i in range(0,len(enc),16):
   group=x[i:i+16];ids=mx.arange(len(group));last=ends[i:i+16]
   suffix(m,group)
   h=mx.stack([group[ids,last]]+[cap[j][ids,last] for j in range(start,start+5)],axis=1)
   logits=readout(h);mx.eval(logits)
   scores.append(np.array(logits));vectors.append(asnp(h[:,-2]))
   cap.clear()
  scores=np.concatenate(scores)
  train_acc=float((scores[:96,-1].argmax(1)==np.array(labels)).mean())
  zz=scores[96:].reshape(96,4,6,4)
  prob=probs(zz[:,:,-1])
  pstate=np.concatenate(vectors)[96::4]
  probe=project(pstate,dev)
  center=zz[:,0,1:5]-zz[:,0,1:5].mean(-1,keepdims=True)
  preds=dict(output=zz[:,0,-1],probe=probe,direct=zz[:,0,-2],average4=prob.mean(1),vote4=np.eye(4)[prob.argmax(2)].sum(1),median=np.median(center,axis=1),privileged=zz[:,0,0])
  counts={k:int((z.argmax(1)==y).sum()) for k,z in preds.items()}
  print(s,seed,train_acc,counts,flush=True)
  save(OUT/f'multi-{s}-{seed}.json',dict(seed=seed,training_loss=curve,training_accuracy=train_acc,counts=counts,key=y.tolist(),logits=zz.tolist(),probe=probe.tolist()))
if __name__=='__main__':run_multi(sys.argv[1])
