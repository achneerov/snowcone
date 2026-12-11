import argparse,json,re,time,hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=180);p.add_argument('--dataset');a=p.parse_args()
root=Path(__file__).resolve().parent
mroot=Path(a.model);manifest=json.loads((mroot/'manifest.json').read_text());model=b''.join((mroot/c['file']).read_bytes() for c in manifest['chunks'])
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(mroot/'tokenizer.json'))
opt=ort.SessionOptions();opt.intra_op_num_threads=4
s=ort.InferenceSession(model,sess_options=opt,providers=['CPUExecutionProvider'])
dataset=Path(a.dataset) if a.dataset else root/'data/multiarith-test.json'
rows=json.loads(dataset.read_text())[:a.limit]
results=[];begun=time.time()
for index,r in enumerate(rows):
 prompt=r['question'].strip()+'\nSolve step by step. End with Answer: <number>.'
 ids=[0,3,*tok.encode(prompt,add_special_tokens=False).ids,1,4];input=ids
 k=v=np.zeros((16,1,2,0,64),np.float32);generated=[]
 for step in range(min(128,512-len(ids))):
  logits,k,v=s.run(None,dict(input_ids=np.array([input],np.int64),past_k=k,past_v=v))
  logits[0,[0,2,3,4,5]]=-np.inf;nextid=int(logits[0].argmax())
  if nextid==1:break
  generated.append(nextid);input=[nextid]
 text=tok.decode(generated)
 matches=re.findall(r'Answer\s*:\s*([-+]?\d[\d,]*(?:\.\d+)?)',text,re.I)
 numbers=matches or re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?',text)
 answer=float(numbers[-1].replace(',','')) if numbers else None
 correct=answer==float(r['final_ans'])
 results.append(dict(index=index,prompt=prompt,expected=r['final_ans'],predicted=answer,correct=correct,text=text))
 if (index+1)%10==0:print(json.dumps(dict(done=index+1,total=len(rows),correct=sum(x['correct'] for x in results),seconds=round(time.time()-begun))),flush=True)
 Path(a.out).write_text(json.dumps(dict(benchmark=dataset.name,dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),model_sha256=manifest['sha256'],temperature=0,max_tokens=128,correct=sum(x['correct'] for x in results),total=len(results),accuracy=sum(x['correct'] for x in results)/len(results),seconds=time.time()-begun,results=results),indent=2))
print(json.dumps({'complete':True,'correct':sum(x['correct'] for x in results),'total':len(results),'seconds':time.time()-begun}),flush=True)
