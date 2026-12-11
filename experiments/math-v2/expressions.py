"""Exact expression reconstruction for training-only arithmetic augmentation."""
import itertools
from fractions import Fraction

def plus(a,b,sign=1):
 r=dict(a)
 for k,v in b.items():r[k]=r.get(k,0)+sign*v
 return {k:v for k,v in r.items() if v}
def times(a,b):
 r={}
 for x,v in a.items():
  for y,w in b.items():
   k=tuple(i+j for i,j in zip(x,y));r[k]=r.get(k,0)+v*w
 return {k:v for k,v in r.items() if v}
def rational(tree,n):
 one={(0,)*n:1}
 if isinstance(tree,int):return {tuple(int(i==tree) for i in range(n)):1},one
 op,a,b=tree;p,q=rational(a,n);r,s=rational(b,n)
 if op in '+-':return plus(times(p,s),times(r,q),1 if op=='+' else -1),times(q,s)
 if op=='*':return times(p,r),times(q,s)
 return times(p,s),times(q,r)
def same(a,b):return times(a[0],b[1])==times(b[0],a[1])
def calculate(tree,values):
 if isinstance(tree,int):return Fraction(values[tree]),[]
 op,left,right=tree;a,sa=calculate(left,values);b,sb=calculate(right,values)
 if op=='+':c=a+b
 elif op=='-':c=a-b
 elif op=='*':c=a*b
 else:
  if not b:raise ValueError()
  c=a/b
 if c.denominator!=1 or c<0 or c>2000:raise ValueError()
 return c,sa+sb+[f'{int(a)} {op} {int(b)} = {int(c)}.']
def infer(values,answer):
 trees=[];n=len(values)
 if n not in [2,3]:return None
 for order in itertools.permutations(range(n)):
  for op in '+-*/':
   if n==2:trees.append((op,*order))
   else:
    for op2 in '+-*/':
     a,b,c=order;trees.extend([(op2,(op,a,b),c),(op,a,(op2,b,c))])
 groups=[]
 for tree in trees:
  try:result,_=calculate(tree,values)
  except ValueError:continue
  if result!=answer:continue
  form=rational(tree,n)
  if not any(same(form,existing[0]) for existing in groups):groups.append((form,tree))
 return groups[0][1] if len(groups)==1 else None
