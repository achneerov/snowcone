import json,random,re,hashlib,sys,os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
root=Path(__file__).resolve().parent;D=root/'data';N=192
source=Path(os.environ.get('SNOWCONE_MODEL_SOURCE',str(Path.home()/'GeneralChat-iMac')))
D.mkdir(exist_ok=True)
T=Tokenizer.from_file(str(source/'data/tokenizer.json'));rng=random.Random(871113)
names=['Maya','Leo','Nora','Sam','Alex','Lina','Owen','Ella','Ben','Zoe']
objects=['marbles','stickers','books','apples','pencils','shells','cards','cookies']
inst=['','\nSolve step by step. End with Answer: <number>.','\nShow your calculation.','\nGive the numerical answer.']
examples={}
def add(q,steps,answer):
 q=q.strip(); trace=' '.join(steps)
 answer=str(int(answer))
 out=(trace+' ' if trace else '')+'Answer: '+answer
 examples[q]=out
for _ in range(65000):
 a,b,c=rng.randint(1,99),rng.randint(1,49),rng.randint(1,12)
 who=rng.choice(names);item=rng.choice(objects);kind=rng.randrange(12)
 if kind==0:
  q=rng.choice([f'What is {a} + {b}?',f'Calculate {a} plus {b}.',f'{who} has {a} {item} and finds {b} more. How many {item} does {who} have now?']);steps=[f'{a} + {b} = {a+b}.'];ans=a+b
 elif kind==1:
  hi,lo=max(a,b),min(a,b);q=rng.choice([f'What is {hi} - {lo}?',f'Calculate {hi} minus {lo}.',f'{who} has {hi} {item} and gives away {lo}. How many {item} remain?']);steps=[f'{hi} - {lo} = {hi-lo}.'];ans=hi-lo
 elif kind==2:
  a=rng.randint(1,25);b=rng.randint(1,12);q=rng.choice([f'What is {a} times {b}?',f'Calculate {a} * {b}.',f'There are {a} boxes with {b} {item} in each box. How many {item} are there altogether?']);steps=[f'{a} * {b} = {a*b}.'];ans=a*b
 elif kind==3:
  a=rng.randint(1,25);q=rng.choice([f'What is {a*c} divided by {c}?',f'Calculate {a*c} / {c}.',f'{who} shares {a*c} {item} equally among {c} people. How many does each person get?']);steps=[f'{a*c} / {c} = {a}.'];ans=a
 elif kind==4:
  c=min(c,a+b);q=f'{who} has {a} {item}, receives {b} more, then gives away {c}. How many are left?';steps=[f'{a} + {b} = {a+b}.',f'{a+b} - {c} = {a+b-c}.'];ans=a+b-c
 elif kind==5:
  b=min(b,a);q=f'{who} starts with {a} {item}, loses {b}, then gets {c} more. How many {item} does {who} have?';steps=[f'{a} - {b} = {a-b}.',f'{a-b} + {c} = {a-b+c}.'];ans=a-b+c
 elif kind==6:
  a=rng.randint(1,25);b=rng.randint(1,25);q=f'A shop has {a} large boxes and {b} small boxes. Each box contains {c} {item}. How many {item} are in all the boxes?';steps=[f'{a} + {b} = {a+b}.',f'{a+b} * {c} = {(a+b)*c}.'];ans=(a+b)*c
 elif kind==7:
  a=rng.randint(1,25);b=rng.randint(1,a);q=f'{who} has {a} bags with {c} {item} in each bag. After giving away {b} bags, how many {item} remain?';steps=[f'{a} - {b} = {a-b}.',f'{a-b} * {c} = {(a-b)*c}.'];ans=(a-b)*c
 elif kind==8:
  a=rng.randint(1,25);b=rng.randint(1,12);c=min(c,a*b);q=f'{who} buys {a} packs of {b} {item} each and uses {c} {item}. How many are left?';steps=[f'{a} * {b} = {a*b}.',f'{a*b} - {c} = {a*b-c}.'];ans=a*b-c
 elif kind==9:
  a=rng.randint(1,25);b=rng.randint(1,12);q=f'{who} buys {a} packs containing {b} {item} each and receives {c} extra {item}. How many {item} is that in total?';steps=[f'{a} * {b} = {a*b}.',f'{a*b} + {c} = {a*b+c}.'];ans=a*b+c
 elif kind==10:
  total=a*c;removed=rng.randint(0,a)*c;q=f'There are {total} {item}. After {removed} are removed, the rest are shared equally among {c} people. How many does each person get?';steps=[f'{total} - {removed} = {total-removed}.',f'{total-removed} / {c} = {(total-removed)//c}.'];ans=(total-removed)//c
 else:
  a=rng.randint(1,25);b=rng.randint(1,25);q=f'{who} reads {a} pages before lunch and {b} after lunch each day. How many pages does {who} read in {c} days?';steps=[f'{a} + {b} = {a+b}.',f'{a+b} * {c} = {(a+b)*c}.'];ans=(a+b)*c
 add(q+rng.choice(inst),steps if rng.random()<.85 else [],ans)
# Only the public TRAIN split is used; benchmarks are never passed to this generator.
for line in (D/'gsm8k-train.jsonl').read_text().splitlines():
 row=json.loads(line);reason,answer=row['answer'].rsplit('####',1)
 reason=re.sub(r'<<[^>]*>>','',reason).strip().replace('\n',' ')
 answer=answer.strip().replace(',','')
 if re.fullmatch(r'-?\d+',answer):add(row['question']+'\nSolve step by step. End with Answer: <number>.',[reason],int(answer))
train=[];valid=[];rejected=0
for q,a in examples.items():
 qi=T.encode(q,add_special_tokens=False).ids;ai=T.encode(a,add_special_tokens=False).ids
 ids=[0,3,*qi,1,4,*ai,1];mask=[0]*(len(qi)+4)+[1]*(len(ai)+1)
 if len(ids)>N+1:rejected+=1;continue
 # Split by question before tokenization; duplicate questions cannot cross splits.
 validation=int.from_bytes(hashlib.sha256(q.split("\n",1)[0].lower().encode()).digest()[:2],'little')%37==0
 (valid if validation else train).append((ids,mask))
for label,rows in [('train',train),('valid',valid)]:
 random.Random(88191).shuffle(rows)
 packed=[];ids=[];mask=[]
 for xi,mi in rows:
  if len(ids)+len(xi)>N+1:
   packed.append((ids+[2]*(N+1-len(ids)),mask+[0]*(N+1-len(mask))))
   ids=[];mask=[]
  ids+=xi;mask+=mi
 if ids:packed.append((ids+[2]*(N+1-len(ids)),mask+[0]*(N+1-len(mask))))
 np.array([r[0] for r in packed],np.uint16).tofile(D/f'math-{label}.tok')
 np.array([r[1] for r in packed],np.uint8).tofile(D/f'math-{label}.mask')
 print(label,'examples',len(rows),'packed blocks',len(packed),'padding fraction',sum(r[0].count(2) for r in packed)/(len(packed)*(N+1)))
info=dict(seed=871113,context=N,train=len(train),validation=len(valid),rejected=rejected,source='GSM8K train plus independently generated exact arithmetic',tokenizer_sha256=hashlib.sha256((source/'data/tokenizer.json').read_bytes()).hexdigest(),sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [D/'gsm8k-train.jsonl']})
(D/'math-manifest.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
