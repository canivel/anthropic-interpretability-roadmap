from bank import *
import mlx.core as mx,mlx_lm,numpy as np,sys,os,time
from dyno.lab.worker import tap_layer
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask
revs={'8':'545dc4251c05440727734bcd94334791f6ab0192','14':'a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4','0.6':'c1899de289a04d12100db370d81485cdf75e47ca'}
def base(s):
 repo=('Qwen--Qwen3-0.6B' if s=='0.6' else f'mlx-community--Qwen3-{s}B-4bit')
 return Path(os.environ.get('HF_HUB_CACHE',str(Path.home()/'.cache/huggingface/hub')))/('models--'+repo)/'snapshots'/revs[s]
CACHE=Path(os.getenv('NATURAL_CACHE',str(ROOT/'work')))
def table(s):
 rows=read(ROOT/'data/items.json'); lookup={}; prompts=[]; indices=[]
 for i,r in enumerate(rows):
  for blind in (False,True):
   if blind and r['split'] not in ('test','train','local'):continue
   extra=r['split']=='test' and r['group'].endswith('-0') and not blind
   count=1 if blind or r['split'] in ('fit','train') else (64 if extra and s!='0.6' else 4)
   for k in range(count):
    p=prompt(r,k,blind)
    if p not in lookup:lookup[p]=len(prompts);prompts.append(p)
    indices.append([i,int(blind),k,lookup[p]])
 return rows,prompts,indices
def asnp(x):return np.array(x.astype(mx.float32)).astype(np.float16)
def run(s):
 CACHE.mkdir(exist_ok=True,parents=True)
 m,t=mlx_lm.load(str(base(s)));m.eval()
 rows,ps,ids=table(s)
 levels=len(m.layers)
 cap={};ops={}
 for k in [levels-5,levels-2]:m.layers[k]=tap_layer(m.layers[k],k,cap,ops,[True])
 choices=[t.encode(' '+x) for x in 'ABCD?'];assert all(len(c)==1 for c in choices)
 head=getattr(m,'lm_head',m.model.embed_tokens)
 idx=mx.array([i[0] for i in choices])
 if hasattr(head,'scales'):
  w=mx.dequantize(head.weight[idx],head.scales[idx],head.biases[idx],group_size=head.group_size,bits=head.bits)
 else:w=head.weight[idx]
 w=w.astype(mx.float32); norm=m.model.norm
 enc=[t.encode(p) for p in ps];order=sorted(range(len(ps)),key=lambda j:len(enc[j]))
 lengths=[len(a) for a in enc]
 save(OUT/f'index-{s}.json',dict(rows=ids,lengths=lengths,depth=levels,base=base(s).name,letters=choices))
 print(s,len(ps),sum(lengths),'tokens',flush=True)
 bank={};st=time.time()
 for start in range(0,len(order),32):
  group=order[start:start+32];width=max(lengths[i] for i in group)
  x=mx.array([enc[i]+[0]*(width-lengths[i]) for i in group]);last=mx.array([lengths[i]-1 for i in group]);b=mx.arange(len(group))
  h=m.model.embed_tokens(x);mask=create_attention_mask(h)
  for layer in m.layers[:-1]:h=layer(h,mask)
  z=m.layers[-1]
  u=h[b,last]+z.self_attn(z.input_layernorm(h),mask=mask)[b,last]
  v=z.post_attention_layernorm(u)
  a=swiglu(z.mlp.gate_proj(v),z.mlp.up_proj(v))
  f=u+z.mlp.down_proj(a)
  y=norm(f)
  lg=y.astype(mx.float32)@w.T
  q=dict(logits=lg,early=cap[levels-5][b,last],pen=cap[levels-2][b,last],final=f,mlp=a)
  if start==0:
   zz=m.model(x)[b,last]
   live=(m.lm_head(zz) if hasattr(m,'lm_head') else m.model.embed_tokens.as_linear(zz))[:,idx]
   print('check full vs partial',mx.max(mx.abs(live-lg)).item(),mx.mean(mx.argmax(live[:,:4],1)==mx.argmax(lg[:,:4],1)).item(),flush=True)
  mx.eval(*q.values())
  for key,value in q.items():
   if key not in bank:bank[key]=np.empty((len(ps),value.shape[-1]),np.float16)
   bank[key][group]=asnp(value)
  if start%320==0:print(s,start,round(time.time()-st,1),flush=True)
  cap.clear()
 np.savez(CACHE/f'features-{s}.npz',**bank,head=np.array(w),norm=np.array(norm.weight.astype(mx.float32)),eps=m.args.rms_norm_eps)
 print('finished',s,round(time.time()-st,1),flush=True)
if __name__=='__main__':run(sys.argv[1])
