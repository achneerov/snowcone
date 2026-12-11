import json, random, re, itertools, hashlib, os
from pathlib import Path
from fractions import Fraction
import numpy as np
from tokenizers import Tokenizer

root=Path(__file__).resolve().parent;D=root/'data';N=192
source=Path(os.environ.get('SNOWCONE_MODEL_SOURCE',str(Path.home()/'GeneralChat-iMac')))
T=Tokenizer.from_file(str(source/'data/tokenizer.json'))
rng=random.Random(119904);rows=json.loads((D/'multiarith-train.json').read_text())
number=re.compile(r'(?<![\w.])\d+(?![\w.])')
from expressions import infer, calculate

def canonical(q):return q.strip().lower()
testkeys={canonical(r['question']) for r in json.loads((D/'multiarith-test.json').read_text())}
reservedvalid={canonical(r['question']) for r in rows if int.from_bytes(hashlib.sha256(canonical(r['question']).encode()).digest()[:2],'little')%5==0}
train=[];valid=[];trainkeys=set();validkeys=set();inferred=0;originals=0
suffix='\nSolve step by step. End with Answer: <number>.'
def add(dest,q,trace,answer):
 ids=[0,3,*T.encode(q+suffix).ids,1,4];start=len(ids)
 ids+=T.encode((' '.join(trace)+' ' if trace else '')+f'Answer: {int(answer)}').ids+[1]
 if len(ids)<=N+1:dest.append((ids,[0]*start+[1]*(len(ids)-start)))
for row in rows:
 q=row['question'].strip();matches=list(number.finditer(q));values=[int(m.group()) for m in matches];answer=Fraction(row['final_ans'])
 if canonical(q) in testkeys:continue
 tree=infer(values,answer);inferred+=tree is not None
 isvalid=int.from_bytes(hashlib.sha256(canonical(q).encode()).digest()[:2],'little')%5==0
 target=valid if isvalid else train;(validkeys if isvalid else trainkeys).add(canonical(q))
 steps=calculate(tree,values)[1] if tree is not None else []
 add(target,q,steps,answer);originals+=1
 if isvalid or tree is None:continue
 # Augment TRAIN questions only. Exact rational identities disambiguate the
 # operation graph; integer, nonnegative intermediate quantities are required.
 count=0
 for attempt in range(1500):
  new=[rng.randint(1,50) for _ in values]
  try:ans,steps=calculate(tree,new)
  except ValueError:continue
  if ans>1000:continue
  parts=[];pos=0
  for m,value in zip(matches,new):parts.extend([q[pos:m.start()],str(value)]);pos=m.end()
  parts.append(q[pos:]);changed=''.join(parts)
  if canonical(changed) in testkeys or canonical(changed) in reservedvalid:continue
  add(train,changed,steps,ans);trainkeys.add(canonical(changed));count+=1
  if count>=48:break
assert not trainkeys&validkeys
testkeys={canonical(r['question']) for r in json.loads((D/'multiarith-test.json').read_text())}
assert not trainkeys&testkeys
for label,examples in [('train',train),('valid',valid)]:
 rng.shuffle(examples);packed=[];ids=[];mask=[]
 for xi,mi in examples:
  if len(ids)+len(xi)>N+1:
   packed.append((ids+[2]*(N+1-len(ids)),mask+[0]*(N+1-len(mask))));ids=[];mask=[]
  ids+=xi;mask+=mi
 if ids:packed.append((ids+[2]*(N+1-len(ids)),mask+[0]*(N+1-len(mask))))
 if label=='train':
  old=root.parent/'math-v1/data';tokens=np.fromfile(root/old/'math-train.tok',np.uint16).reshape(-1,N+1);masks=np.fromfile(root/old/'math-train.mask',np.uint8).reshape(-1,N+1)
  for index in rng.sample(range(len(tokens)),len(packed)//4):packed.append((tokens[index].tolist(),masks[index].tolist()))
  rng.shuffle(packed)
 np.array([p[0] for p in packed],np.uint16).tofile(D/f'math-{label}.tok');np.array([p[1] for p in packed],np.uint8).tofile(D/f'math-{label}.mask')
 print(label,len(examples),'packed',len(packed),flush=True)
validrows=[r for r in rows if canonical(r['question']) in validkeys]
(D/'development.json').write_text(json.dumps(validrows,indent=2))
manifest=dict(seed=119904,originals=originals,unambiguous_graphs=inferred,train_examples=len(train),validation_examples=len(valid),original_validation_questions=len(validkeys),augmentation_per_question=48,exact_train_validation_overlap=0,exact_train_test_overlap=0,sources={'multiarith-train.json':hashlib.sha256((D/'multiarith-train.json').read_bytes()).hexdigest(),'gsm8k-train.jsonl':'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'})
(D/'math-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
