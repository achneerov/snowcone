import json,csv,random,re,hashlib,sys,collections,os
from pathlib import Path
from fractions import Fraction
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'math-v2'))
from expressions import calculate
root=Path(__file__).resolve().parent;D=root/'data';N=192
source=Path(os.environ.get('SNOWCONE_MODEL_SOURCE',str(Path.home()/'GeneralChat-iMac')))
T=Tokenizer.from_file(str(source/'data/tokenizer.json'));rng=random.Random(514808)
def canon(s):return re.sub('[^a-z0-9]','',s.lower())
def questions(path):
 found=set()
 for row in np.fromfile(path,np.uint16).reshape(-1,193).tolist():
  pos=0
  while pos<len(row) and row[pos]!=2:
   end=row.index(1,pos+2);answerend=row.index(1,end+2);found.add(canon(T.decode(row[pos+2:end]).split('\n',1)[0]));pos=answerend+1
 return found
old=root.parent/'math-v2/data';oldkeys=questions(old/'math-train.tok');oldvalid=questions(old/'math-valid.tok')
testkeys={canon(r['question']) for name in ['svamp-test.json','multiarith-test.json'] for r in json.loads((D/name).read_text())}
def render(template,values):
 q=re.sub(r'number(\d+)',lambda m:str(int(values[int(m[1])])),template)
 q=q.replace(" n't","n't");q=re.sub(r"\s+'\s*(s|t|re|ve|ll|d)\b",r"'\1",q)
 q=re.sub(r'\s+([,.?!:;])',r'\1',q);return ' '.join(q.split())
def parse(tokens,values,constants):
 token=next(tokens)
 if token in '+-*/':return token,parse(tokens,values,constants),parse(tokens,values,constants)
 if token.startswith('number'):return int(token[6:])
 value=Fraction(token)
 if value.denominator!=1:raise ValueError('fractional constant')
 index=len(values);values.append(int(value));constants.add(index);return index
records={};rejected=collections.Counter();conflicts=set()
for row in csv.DictReader((D/'train-source.csv').open()):
 try:
  values=[Fraction(n) for n in row['Numbers'].split()];answer=Fraction(row['Answer'])
  if answer.denominator!=1 or not 0<=answer<=2000 or any(v.denominator!=1 or v<0 for v in values):raise ValueError('outside integer curriculum')
  values=list(map(int,values));base=len(values);constants=set();tokens=iter(row['Equation'].split());tree=parse(tokens,values,constants)
  if next(tokens,None) is not None:raise ValueError('extra equation tokens')
  ans,steps=calculate(tree,values)
  if ans!=answer:raise ValueError('annotation mismatch')
  question=render(row['Question'],values);key=canon(question)
  if key in testkeys or key in oldvalid:rejected['reserved external/previous validation']+=1;continue
  if key in records and records[key][4]!=answer:conflicts.add(key);continue
  records[key]=(question,row['Question'],values,tree,answer,base)
 except (ValueError,IndexError,StopIteration,KeyError) as e:rejected[str(e)]+=1
for key in conflicts:records.pop(key,None)
validkeys={key for key in records if int.from_bytes(hashlib.sha256(key.encode()).digest()[:2],'little')%11==0 and key not in oldkeys}
train=[];valid=[];trainkeys=set();validrows=[];suffix='\nSolve step by step. End with Answer: <number>.'
def add(target,q,steps,answer):
 before=[0,3,*T.encode(q+suffix).ids,1,4];ids=before+T.encode(' '.join(steps)+f' Answer: {int(answer)}').ids+[1]
 if len(ids)>193:return False
 target.append((ids,[0]*len(before)+[1]*(len(ids)-len(before))));return True
for key,(q,template,values,tree,answer,base) in records.items():
 if key in validkeys:
  if add(valid,q,calculate(tree,values)[1],answer):validrows.append(dict(question=q,final_ans=str(int(answer))))
  continue
 if add(train,q,calculate(tree,values)[1],answer):trainkeys.add(key)
 count=0
 for _ in range(800):
  new=[rng.randint(1,99) for _ in range(base)]+values[base:]
  if isinstance(tree,tuple) and tree[0]=='/' and isinstance(tree[1],int) and isinstance(tree[2],int) and tree[1]<base and tree[2]<base:
   den=rng.randint(1,12);new[tree[2]]=den;new[tree[1]]=den*rng.randint(1,50)
  elif isinstance(tree,tuple) and tree[0]=='*' and isinstance(tree[1],int) and isinstance(tree[2],int) and tree[2]<base:new[tree[2]]=rng.randint(1,12)
  try:ans,steps=calculate(tree,new)
  except ValueError:continue
  if ans>1000:continue
  changed=render(template,new);ck=canon(changed)
  if ck in testkeys or ck in validkeys or ck in oldvalid:continue
  if add(train,changed,steps,ans):trainkeys.add(ck);count+=1
  if count==16:break
assert not trainkeys&(testkeys|validkeys|oldvalid)
for label,examples in [('train',train),('valid',valid)]:
 rng.shuffle(examples);packed=[];ids=[];mask=[]
 for xi,mi in examples:
  if len(ids)+len(xi)>193:
   packed.append((ids+[2]*(193-len(ids)),mask+[0]*(193-len(mask))));ids=[];mask=[]
  ids+=xi;mask+=mi
 if ids:packed.append((ids+[2]*(193-len(ids)),mask+[0]*(193-len(mask))))
 if label=='train':
  tokens=np.fromfile(old/'math-train.tok',np.uint16).reshape(-1,193);masks=np.fromfile(old/'math-train.mask',np.uint8).reshape(-1,193)
  for i in rng.sample(range(len(tokens)),min(len(tokens),round(len(packed)*.3/.7))):packed.append((tokens[i].tolist(),masks[i].tolist()))
  rng.shuffle(packed)
 np.array([p[0] for p in packed],np.uint16).tofile(D/f'math-{label}.tok');np.array([p[1] for p in packed],np.uint8).tofile(D/f'math-{label}.mask')
 print(label,len(examples),'packed',len(packed),flush=True)
(D/'development.json').write_text(json.dumps(validrows,indent=2))
manifest=dict(seed=514808,records=len(records),train_examples=len(train),validation_examples=len(valid),augmentation=16,rejected=dict(rejected),conflicting_records=len(conflicts),exact_new_train_external_or_validation_overlap=0,sources={'official-training-csv':hashlib.sha256((D/'train-source.csv').read_bytes()).hexdigest(),'gsm8k-train.jsonl':'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'})
(D/'math-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
