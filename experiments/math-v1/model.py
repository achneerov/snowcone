"""Small causal chat decoder, no external initialization."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
WIDTH=384; HEADS=6; KV=2; D=64; DEPTH=16; HIDDEN=1024; CTX=512; VOCAB=12288
def norm(x,w):return mx.fast.rms_norm(x,w.astype(x.dtype),1e-5)
class Lin(nn.Module):
    def __init__(self,i,o,std=.02):
        super().__init__();self.w=mx.random.normal((o,i))*std
    def __call__(self,x):return x@self.w.astype(x.dtype).T
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.a=mx.ones((WIDTH,));self.b=mx.ones((WIDTH,))
        self.qkv=Lin(WIDTH,(HEADS+KV*2)*D);self.o=Lin(WIDTH,WIDTH,.02/(2*DEPTH)**.5)
        self.gu=Lin(WIDTH,2*HIDDEN);self.down=Lin(HIDDEN,WIDTH,.02/(2*DEPTH)**.5)
    def __call__(self,x,cache=None):
        b,t,_=x.shape
        q,k,v=mx.split(self.qkv(norm(x,self.a)),[HEADS*D,(HEADS+KV)*D],axis=-1)
        split=lambda z,n:z.reshape(b,t,n,D).transpose(0,2,1,3)
        q,k,v=split(q,HEADS),split(k,KV),split(v,KV)
        off=0 if cache is None else cache[0].shape[2]
        rope=lambda z:mx.fast.rope(z,D,traditional=False,base=10000.,scale=1.,offset=off)
        q,k=rope(q),rope(k)
        if cache is not None:k,v=mx.concatenate((cache[0],k),2),mx.concatenate((cache[1],v),2)
        z=mx.fast.scaled_dot_product_attention(q,k,v,scale=D**-.5,mask="causal" if t>1 else None)
        x=x+self.o(z.transpose(0,2,1,3).reshape(b,t,WIDTH))
        g,u=mx.split(self.gu(norm(x,self.b)),2,axis=-1)
        return x+self.down(nn.silu(g)*u),(k,v)
class LM(nn.Module):
    def __init__(self,vocab=VOCAB,compute=mx.bfloat16):
        super().__init__();self.emb=mx.random.normal((vocab,WIDTH))*.02
        self.blocks=[Block() for _ in range(DEPTH)];self.fin=mx.ones((WIDTH,));self.compute=compute
    def __call__(self,tokens,cache=None,use_cache=False):
        h=self.emb[tokens].astype(self.compute);new=[]
        for i,l in enumerate(self.blocks):
            h,kv=l(h,None if cache is None else cache[i])
            if use_cache:new.append(kv)
        if use_cache:h=h[:,-1:,:]
        y=norm(h,self.fin)@self.emb.astype(h.dtype).T
        return (y,new) if use_cache else y
    def count(self):return sum(v.size for _,v in tree_flatten(self.parameters()))
