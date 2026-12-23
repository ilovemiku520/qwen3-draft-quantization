"""Welch one-way test and Holm-corrected two-sided pairwise Welch comparisons."""
from pathlib import Path
from fractions import Fraction as Fr
import sys, math, json, itertools, hashlib
import numpy as np, scipy
from scipy import stats
import mpmath as mp

def analyze(src,dest):
 if not __debug__: raise RuntimeError("Assertions required.")
 dest.mkdir(exist_ok=True)
 cats=["format","code","prose"]
 dat=json.loads(src.read_text(encoding="utf8"))["rows"]
 runs=sorted({a.get("rep",1) for a in dat})
 ps=sorted({a["p"] for a in dat})
 ids={(a["p"],a["arm"],a.get("rep",1)):a for a in dat if a["arm"] in ("B","C")}
 assert len(ids)==len(ps)*len(runs)*2==sum(a["arm"] in ("B","C") for a in dat)
 groups=[[] for _ in cats]
 for p in ps:
  r=[ids[p,a,j] for j in runs for a in ("B","C")]
  assert len({x["category"] for x in r})==1
  assert all(isinstance(x["ns"],int) and x["ns"]>0 for x in r)
  groups[cats.index(r[0]["category"])].append([(ids[p,"B",j]["ns"],ids[p,"C",j]["ns"]) for j in runs])
 k=len(groups[0]); f=k-1; R=len(runs)*1000000
 assert k>1 and all(len(g)==k for g in groups)
 D=[[sum(c-b for b,c in prompt) for prompt in g] for g in groups]
 T=[sum(d) for d in D]
 U=[k*sum(x*x for x in d)-sum(d)**2 for d in D]
 assert min(U)>0
 P=math.prod(U); a=[P//u for u in U]; W=sum(a); M=sum(t*w for t,w in zip(T,a))
 Z=sum((W-w)**2 for w in a)
 Q=sum(w*(t*W-M)**2 for t,w in zip(T,a))
 F=Fr(2*f*f*Q,P*(4*f*W**2+Z)); df=Fr(8*f*W**2,3*Z)
 p=float(stats.f.sf(float(F),2,float(df)))
 x=np.array(D,dtype=float)/R; means=x.mean(axis=1); weights=k/x.var(axis=1,ddof=1)
 grand=np.average(means,weights=weights)
 tmp=np.sum((1-weights/weights.sum())**2/(k-1))/8
 assert np.isclose(float(F),np.sum(weights*(means-grand)**2)/(2*(1+2*tmp)),rtol=1e-12)
 assert np.isclose(float(df),1/(3*tmp),rtol=1e-12)
 mp.mp.dps=48
 def real(q):return mp.mpf(q.numerator)/q.denominator
 u=real(df); h=real(F)
 assert abs(mp.betainc(u/2,1,0,u/(u+2*h),regularized=True)-p)<mp.mpf('1e-13')
 report={'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'n':len(ps),'F':float(F),'df1':2,'df2':float(df),'p':p,'reject':p<.05,'contrasts':{},'versions':dict(scipy=scipy.__version__,numpy=np.__version__,mpmath=mp.__version__)}
 pair=[]
 for j,i in itertools.combinations(range(3),2):
  name=cats[i]+"_minus_"+cats[j]
  t2=Fr(f*(T[i]-T[j])**2,U[i]+U[j])
  v=Fr(f*(U[i]+U[j])**2,U[i]**2+U[j]**2)
  t=math.copysign(math.sqrt(float(t2)),T[i]-T[j])
  raw=float(stats.t.sf(abs(t),float(v))*2)
  ss=stats.ttest_ind(x[i],x[j],equal_var=False)
  assert np.allclose([t,float(v),raw],[ss.statistic,ss.df,ss.pvalue],rtol=1e-11)
  nu=real(v); z=real(t2)
  assert abs(mp.betainc(nu/2,mp.mpf('.5'),0,nu/(nu+z),regularized=True)-raw)<mp.mpf('1e-13')
  report["contrasts"][name]=dict(mean_ms=(T[i]-T[j])/(k*R),t=t,df=float(v),p=raw)
  pair.append((raw,name,i,j,t2,v))
 pair.sort()
 adj=0
 for m,(raw,name,*_) in enumerate(pair):
  adj=min(1,max(adj,(3-m)*raw))
  report['contrasts'][name].update(p_holm=adj,reject_holm=adj<.05)
 print(json.dumps(report,indent=2),flush=True)
 (dest/'welch.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 lean(**locals())
def lean(dest,groups,k,R,T,U,P,a,W,M,Z,Q,F,df,p,pair,report,**unused):
 lines=['''import Std
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def sq (x : Int) := x*x
def delta (xs : List (Int × Int)) := (xs.map fun p => p.2 - p.1).sum
def scatter (xs : List Int) := (Int.ofNat xs.length)*(xs.map sq).sum - sq xs.sum
def rd (num den out : Int) : Bool := decide (den>0 ∧ (2*out-1)*den < 2*num ∧ 2*num < (2*out+1)*den)
def prob (n : Int) := min 1000000000000 n
-- Survival probabilities scaled by 10^12 are external numerical inputs.
''']
 add=lines.append
 def th(name,statement):add(f'theorem {name} : {statement} := by decide +kernel\n#print axioms {name}')
 def n(x):return str(x) if x>=0 else f'({x})'
 add(f'def k : Int := {k}\ndef f := k-1\ndef R : Int := {R}')
 for i,g in enumerate(groups):
  add(f'def d{i} := ({g} : List (List (Int × Int))).map delta\ndef t{i} : Int := {n(T[i])}\ndef u{i} : Int := {U[i]}\ndef a{i} : Int := {a[i]}')
  th(f'group{i}',f'd{i}.length = {k} ∧ d{i}.sum = t{i} ∧ scatter d{i} = u{i} ∧ u{i} > 0')
 add(f'def P : Int := {P}\ndef W : Int := {W}\ndef M : Int := {n(M)}\ndef Z : Int := {Z}\ndef Q : Int := {Q}')
 th('weighted_means','P = u0*u1*u2 ∧ a0*u0 = P ∧ a1*u1 = P ∧ a2*u2 = P ∧ W = a0+a1+a2 ∧ M = a0*t0+a1*t1+a2*t2')
 th('welch_components','Z = sq (W-a0)+sq (W-a1)+sq (W-a2) ∧ Q = a0*sq (t0*W-M)+a1*sq (t1*W-M)+a2*sq (t2*W-M) ∧ Z > 0 ∧ f > 0')
 def ratio(name,num,den,r):
  th(name,f'({num})*{r.denominator} = ({den})*{r.numerator} ∧ ({den}) > 0 ∧ rd (1000*({num})) ({den}) {round(r*1000)} = true')
 ratio('welch_F','2*sq f*Q','P*(4*f*sq W+Z)',F)
 ratio('welch_df','8*f*sq W','3*Z',df)
 def prob(name,x,exp):
  th(name,f'({exp}) ≥ 0 ∧ ({exp}) ≤ 1000000000000 ∧ rd (({exp})*10000) 1000000000000 {round(x*10000)} = true ∧ decide (({exp}) < 50000000000) = {str(x<.05).lower()}')
 prob('omnibus_p',p,f'({round(p*10**12)} : Int)')
 for h,(raw,name,i,j,t2,v) in enumerate(pair):
  add(f'-- {name}\ndef raw{h} : Int := {round(raw*10**12)}')
  ratio('t_sq_'+name,f'f*sq (t{i}-t{j})',f'u{i}+u{j}',t2)
  ratio('df_'+name,f'f*sq (u{i}+u{j})',f'sq u{i}+sq u{j}',v)
  th('delta_'+name,f'rd (t{i}-t{j}) (k*R) {n(round(report["contrasts"][name]["mean_ms"]))} = true')
  prob('raw_'+name,raw,f'raw{h}')
 th('sort_p','raw0 ≤ raw1 ∧ raw1 ≤ raw2')
 add('def adj0 := prob (3*raw0)\ndef adj1 := prob (max adj0 (2*raw1))\ndef adj2 := prob (max adj1 raw2)')
 for h,(_,name,*_) in enumerate(pair):prob('Holm_'+name,report['contrasts'][name]['p_holm'],f'adj{h}')
 (dest/'Welch.lean').write_text('\n'.join(lines),encoding='utf8')
if __name__=="__main__":analyze(Path(sys.argv[1]),Path(sys.argv[2]))
