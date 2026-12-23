"""Paired NF4 minus BF16, treatment-coded OLS, Welch-Satterthwaite pointwise CIs."""
from fractions import Fraction as F
from pathlib import Path
import json, sys, math, hashlib, csv, collections, platform
import numpy as np, scipy, scipy.stats as stats
import mpmath as mp, itertools
mp.mp.dps=45
def independent_quantile_check(df,q):
 nu=mp.mpf(df.numerator)/df.denominator
 c=mp.gamma((nu+1)/2)/(mp.sqrt(nu*mp.pi)*mp.gamma(nu/2))
 def area(x):return c*mp.quad(lambda u:(1+u*u/nu)**(-(nu+1)/2),[0,mp.mpf(x)/10**9])
 assert area(q-1) < mp.mpf(19)/40 < area(q+1)
cats=["format","code","prose"]
tests={"overall":([1,1,1],3),"format":([1,0,0],1),"code":([0,1,0],1),"prose":([0,0,1],1),"code_minus_format":([-1,1,0],1),"prose_minus_format":([-1,0,1],1)}
def calculate(path,out):
 if not __debug__:raise RuntimeError('Please run Python with assertions enabled')
 out.mkdir(exist_ok=True)
 data=json.loads(path.read_text(encoding="utf8"))
 rows=data["rows"]
 by=collections.defaultdict(dict)
 cat={}
 for x in rows:
  if x['arm'] not in ['B','C']:continue
  p=x['p']
  if p not in cat: cat[p]=x['category']
  assert cat[p]==x['category']
  key=(x.get("rep",1),x['arm'])
  assert key not in by[p] and isinstance(x['ns'],int) and x['ns']>0
  by[p][key]=x['ns']
 reps=sorted({r for v in by.values() for r,a in v})
 assert all(set(v)=={(r,a) for r in reps for a in 'BC'} for v in by.values())
 k=len(by)//3
 assert collections.Counter(cat.values())=={g:k for g in cats} and k>=2
 ps=sorted(by)
 groups=[[p for p in ps if cat[p]==g] for g in cats]
 R=len(reps)*10**6
 delta={p:sum(by[p][r,"C"]-by[p][r,"B"] for r in reps) for p in ps}
 y=np.array([delta[p]/R for p in ps]); X=np.array([[1,int(cat[p]=='code'),int(cat[p]=='prose')] for p in ps],float)
 beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
 res=y-X@beta; xx=np.linalg.inv(X.T@X); H=X@xx@X.T; hc2=xx@X.T@np.diag(res**2/(1-np.diag(H)))@X@xx
 assert rank==3
 T=[sum(delta[p] for p in g) for g in groups]
 U=[k*sum(delta[p]**2 for p in g)-t**2 for t,g in zip(T,groups)]
 assert min(U)>0
 ZZ=sum((3*k*delta[p]-sum(T))**2 for p in ps)
 r2=F(ZZ-9*k*sum(U),ZZ)
 assert abs(1-res@res/((y-y.mean())@(y-y.mean()))-r2)<1e-10
 outdata=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n=len(ps),per_arm_reps=len(reps),cells=k,positive=sum(v>0 for v in delta.values()),r2=float(r2),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,estimates={})
 cuts=[sum(delta[p] for p in ps if p not in omit) for omit in itertools.product(*groups)]
 denominator=3*(k-1)*R
 outdata.update(mpmath=mp.__version__,deleted_each=dict(combinations=len(cuts),min_ms=min(cuts)/denominator,max_ms=max(cuts)/denominator,min_numer=min(cuts),max_numer=max(cuts)))
 print("Drop one per type",outdata['deleted_each'])
 cs=[]
 for key,(w,s) in tests.items():
  L=sum(t*j for t,j in zip(T,w)); S=sum(u*j*j for u,j in zip(U,w)); S2=sum((u*j*j)**2 for u,j in zip(U,w))
  df=F((k-1)*S*S,S2)
  m=F(L,s*k*R)
  v=F(S,(s*k*R)**2*(k-1))
  se=math.sqrt(v)
  quantile=stats.t.ppf(.975,float(df)); q=round(quantile*10**9)
  independent_quantile_check(df,q)
  lo=float(m)-quantile*se; hi=float(m)+quantile*se
  c=np.array([sum(w),w[1],w[2]])/s
  assert abs(c@beta-m)<1e-8 and abs(c@hc2@c-v)<1e-7
  if key.endswith("minus_format"):
   ys=[[delta[p]/R for p in g] for g in groups]
   t=stats.ttest_ind(ys[1 if w[1] else 2],ys[0],equal_var=False)
   assert np.allclose(t.confidence_interval(),[lo,hi])
  if key=="overall": assert abs(y.mean()-m)<1e-8
  outdata["estimates"][key]=dict(mean_ms=float(m),se_ms=se,df=float(df),q975_x1e9=q,low_ms=lo,high_ms=hi)
  cs.append((key,w,s,L,S,S2,df,q,round(m),round(lo),round(hi)))
  print(f'{key:20s} {float(m):8.3f} ({lo:.3f}, {hi:.3f}), se {se:.3f}, df {float(df):.4f} | {round(m)} [{round(lo)}, {round(hi)}]')
 print('N',len(ps), 'positive',outdata['positive'],'R2',float(r2))
 (out/'summary.json').write_text(json.dumps(outdata,indent=2),encoding='utf8')
 with (out/'paired.csv').open('w',encoding='utf8',newline='') as f:
  wr=csv.writer(f);wr.writerow(['prompt','category','repeats','BF16_total_ns','NF4_total_ns','difference_avg_ms'])
  for p in ps:wr.writerow([p,cat[p],len(reps),*[sum(by[p][r,a] for r in reps) for a in 'BC'],delta[p]/R])
 from proof import emit
 emit(out,by,groups,reps,k,R,delta,T,U,ZZ,r2,cs,outdata)
if __name__=='__main__': calculate(Path(sys.argv[1]),Path(sys.argv[2]))
