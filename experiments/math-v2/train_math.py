import os,sys,json,math,time,signal
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'math-v1'))
from model import LM
root=Path(__file__).resolve().parent;D=root/'data';out=root/'candidate';out.mkdir(exist_ok=True)
source=Path(os.environ.get('SNOWCONE_MODEL_SOURCE',str(Path.home()/'GeneralChat-iMac')))
N=192;B=8;STEPS=2000;SEED=82191;STOP=False
signal.signal(signal.SIGTERM,lambda *_:globals().__setitem__('STOP',True))
mx.set_default_device(mx.gpu);mx.set_cache_limit(128*2**20);mx.random.seed(SEED)
net=LM();w,meta=mx.load(str(root.parent/'math-v1/candidate/best-model.safetensors'),return_metadata=True);net.load_weights(list(w.items()))
optimizer=optim.AdamW(.00008,betas=[.9,.95],eps=1e-8,weight_decay=.01);optimizer.init(net.trainable_parameters());mx.eval(net.state,optimizer.state)
train=np.memmap(D/'math-train.tok',mode='r',dtype=np.uint16).reshape(-1,N+1);tm=np.memmap(D/'math-train.mask',mode='r',dtype=np.uint8).reshape(-1,N+1)
valid=np.memmap(D/'math-valid.tok',mode='r',dtype=np.uint16).reshape(-1,N+1);vm=np.memmap(D/'math-valid.mask',mode='r',dtype=np.uint8).reshape(-1,N+1)
replay=np.memmap(source/'data/chat-train.tok',mode='r',dtype=np.uint16).reshape(-1,513);rm=np.memmap(source/'data/chat-train.mask',mode='r',dtype=np.uint8).reshape(-1,513)
def loss(model,x,mask):
 scores=model(x[:,:-1]).astype(mx.float32);target=x[:,1:];weights=mask[:,1:]
 return (nn.losses.cross_entropy(scores,target,reduction='none')*weights).sum()/mx.maximum(weights.sum(),1)
vg=nn.value_and_grad(net,loss);state=[net.state,optimizer.state]
def update(x,mask,lr):
 optimizer.learning_rate=lr;l,g=vg(net,x,mask);g,n=optim.clip_grad_norm(g,1.);optimizer.update(net,g);return l,n
step=mx.compile(update,inputs=state,outputs=state)
validate=mx.compile(lambda x,m:loss(net,x,m),inputs=net.state)
def evaluate():
 r=np.random.default_rng(99231);values=[]
 for _ in range(10):
  ids=r.integers(len(valid),size=B);values.append(validate(mx.array(valid[ids].astype(np.int32)),mx.array(vm[ids].astype(np.float32))).item())
 return float(np.mean(values))
sig=json.loads(meta['signature']);sig.update(stage='sft',experiment='math-word-problems-v2',seed=SEED,steps=STEPS,ctx=N,batch=B,lr=.00008,data=json.loads((D/'math-manifest.json').read_text())['sources']['gsm8k-train.jsonl'])
def save(path,s,val):
 tmp=path.with_suffix('.tmp.safetensors');mx.save_safetensors(str(tmp),dict(tree_flatten(net.parameters())),dict(signature=json.dumps(sig,sort_keys=True),step=str(s),validation=str(val)))
 with tmp.open('rb') as f:os.fsync(f.fileno())
 tmp.replace(path)
val=evaluate();best=val;start=time.time();last=start;rng=np.random.default_rng(SEED)
print(json.dumps(dict(event='start',validation=val,steps=STEPS,train_rows=len(train),gpu_memory_mib=mx.get_active_memory()/2**20)),flush=True)
for s in range(1,STEPS+1):
 ids=rng.integers(len(train),size=B);x=train[ids].astype(np.int32);m=tm[ids].astype(np.float32)
 # Replay one general-chat example per batch to limit forgetting.
 ri=int(rng.integers(len(replay)))
 while rm[ri,1:N+1].sum()<8:ri=int(rng.integers(len(replay)))
 x[0]=replay[ri,:N+1];m[0]=rm[ri,:N+1]
 lr=.00008*min(1,s/50)*(.15+.85*.5*(1+math.cos(math.pi*max(0,s-50)/(STEPS-50))))
 l,n=step(mx.array(x),mx.array(m),mx.array(lr,dtype=mx.float32));mx.eval(state,l,n)
 if not math.isfinite(l.item()+n.item()):raise RuntimeError('Nonfinite training state')
 if s==1 or s%100==0:print(json.dumps(dict(event='train',step=s,loss=l.item(),tokens_per_sec=round((100 if s>1 else 1)*B*N/max(time.time()-last,.001)),peak_mib=round(mx.get_peak_memory()/2**20),elapsed=round(time.time()-start))),flush=True);last=time.time()
 if s%500==0 or s==STEPS or STOP:
  val=evaluate();save(out/'latest-model.safetensors',s,val)
  if val<best:best=val;save(out/'best-model.safetensors',s,val)
  print(json.dumps(dict(event='checkpoint',step=s,validation=val,best=best,elapsed=round(time.time()-start))),flush=True)
 if STOP:break
print(json.dumps(dict(event='complete',best=best,seconds=time.time()-start)),flush=True)
