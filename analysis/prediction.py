"""python prediction.py ../data/expanded.json [--lean path/to/lean] [--out directory]
Compares pooled mean versus categorical least-squares predictions of paired
C minus B latency, aggregated within prompts. No GPU or third-party packages.
Reference for fold dependence: https://jmlr.csail.mit.edu/papers/v5/grandvalet04a.html
"""
import argparse,hashlib,json,csv,subprocess,math,shutil
from fractions import Fraction
from pathlib import Path
if not __debug__:raise RuntimeError('run without -O')
arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument('source',type=Path)
arg.add_argument('--lean',default=None,help='Optional Lean executable')
arg.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'checked')
args=arg.parse_args()
dest=args.out.resolve()
dest.mkdir(exist_ok=True,parents=True)
raw=args.source.read_bytes()
data=json.loads(raw)
sha=hashlib.sha256(raw).hexdigest()
ps=list(range(1,25))
cats=['format','code','prose']
R=data['rounds']
assert R in (1,2) and len(data['prompts'])==24
assert len(set(x[1] for x in data['prompts']))==24
t={(r['p'],r['rep'],r['arm']):r for r in data['rows']}
assert len(t)==len(data['rows'])==24*R*3
assert sorted(t)==[(p,r,a) for p in ps for r in range(1,R+1) for a in 'ABC']
for (p,r,a),v in t.items():
 assert v['category']==data['prompts'][p-1][0]==cats[(p-1)%3]
 assert len(v['ids'])==64 and type(v['ns'])==int and v['ns']>0
def times(p,a):return [t[p,r,a]['ns'] for r in range(1,R+1)]
y={p:sum(times(p,'C'))-sum(times(p,'B')) for p in ps}
unit=R*1_000_000
def rd(x,d):
 return (1 if x>=0 else -1)*((2*abs(x)+d)//(2*d))
def rootround(num,den):
 k=math.isqrt(num//den)
 return k+int(4*num>=(2*k+1)**2*den)
z=['-- Recorded input SHA256 '+sha,r'''import Std
set_option maxHeartbeats 0
set_option maxRecDepth 20000
-- y stores summed paired elapsed time differences (ns) across repeats.
def rd (n d : Nat) := (2*n+d)/(2*d)
def okRoot (n d k : Nat) : Prop := (2*k-1)^2*d ≤ 4*n ∧ 4*n < (2*k+1)^2*d
instance (n d k : Nat) : Decidable (okRoot n d k) := by unfold okRoot; infer_instance
def indices := (List.range 24).map (·+1)
def train (p : Nat) (loo byKind : Bool) :=
 indices.filter (fun q => (if loo then q != p else q ≤ 12) && (!byKind || q%3 == p%3))
def winners (x y : List Nat) (dx dy : Nat) :=
 ((x.zip y).filter (fun r => r.1*dy < r.2*dx)).length
'''.replace('else q ≤ 12','else decide (q ≤ 12)')]
def th(k,expr):
 z.append(f'theorem {k} : {expr} := by decide +kernel\n#print axioms {k}')
z.append('def y : List Int := '+str(list(y.values())))
z.append(f'def unitNs : Nat := {R}*1000000')
th('scale',f'unitNs = {unit} ∧ 24*{R}*3 = {len(t)}')
for p in ps:
 th(f'observed_{p}',f'y[{p-1}]! = (Int.ofNat (({times(p,"C")} : List Nat).sum) - Int.ofNat (({times(p,"B")} : List Nat).sum))')
z.append('''def getY (p : Nat) := y[p-1]!
def rawPred (p : Nat) (loo byKind : Bool) : Int := ((train p loo byKind).map getY).sum
def residual (p : Nat) (loo byKind : Bool) : Nat :=
 let n := (train p loo byKind).length
 (getY p*(Int.ofNat n) - rawPred p loo byKind).natAbs
''')
reports={'sha256':sha,'rounds':R,'label':'C minus B mean wall latency in milliseconds per prompt'}
lines=[]
for name,test in [('holdout',ps[12:]),('loo',ps)]:
 loo='true' if name=='loo' else 'false'
 report=reports[name]={'n':len(test)}
 z.append(f'def test_{name} : List Nat := {test}')
 split='indices' if name=='loo' else 'indices.drop 12'
 th(f'split_{name}',f'test_{name} = {split}')
 errs={}
 ds={}
 predictions={}
 for model in ['pooled','category']:
  by='true' if model=='category' else 'false'
  tag=f'{name}_{model}'
  allerr=[]
  ns=set()
  preds=[]
  for p in test:
   train=[q for q in ps if (q!=p if name=='loo' else q<=12) and (model=='pooled' or (q-1)%3==(p-1)%3)]
   assert p not in train
   n=len(train)
   ns.add(n)
   pred=sum(y[q] for q in train)
   err=abs(y[p]*n-pred)
   assert abs(Fraction(y[p],unit)-sum(Fraction(y[q],unit) for q in train)/n)==Fraction(err,n*unit)
   allerr.append(err)
   preds.append(pred)
   th(f'fit_{tag}_{p}',f'(train {p} {loo} {by}).length = {n} ∧ rawPred {p} {loo} {by} = {pred} ∧ residual {p} {loo} {by} = {err}')
  assert len(ns)==1
  d=n*unit
  errs[model]=allerr
  ds[model]=d
  predictions[model]=preds
  z.append(f'def e_{tag} : List Nat := {allerr}')
  z.append(f'def d_{tag} := {n}*unitNs')
  th(f'residuals_{tag}',f'e_{tag} = test_{name}.map (fun p => residual p {loo} {by}) ∧ d_{tag} = {d}')
  mae=rd(sum(allerr)*10,len(test)*d)
  rmse=rootround(100*sum(x*x for x in allerr),len(test)*d*d)
  th(f'metrics_{tag}',f'rd (10*e_{tag}.sum) (e_{tag}.length*d_{tag}) = {mae} ∧ okRoot (100*(e_{tag}.map (fun x => x*x)).sum) (e_{tag}.length*d_{tag}^2) {rmse}')
  report[model]={'mae_ms':mae/10,'rmse_ms':rmse/10}
  if name=='holdout':
   m=[rd(10*x,d) for x in preds[:3]]
   for p,x,vals in zip(test[:3],preds,m):
    th(f'pred_{model}_{p}',f'rd (10*(rawPred {p} false {by}).natAbs) d_{tag} = {abs(vals)} ∧ rawPred {p} false {by} = {x}')
   report[model]['predicted_ms_format_code_prose']=[x/10 for x in m]
 x=errs['pooled'];a=ds['pooled']
 yerr=errs['category'];b=ds['category']
 cat=sum(v*a<u*b for u,v in zip(x,yerr))
 base=sum(v*a>u*b for u,v in zip(x,yerr))
 ties=len(test)-cat-base
 th(f'win_{name}',f'winners e_{name}_category e_{name}_pooled d_{name}_category d_{name}_pooled = {cat} ∧ winners e_{name}_pooled e_{name}_category d_{name}_pooled d_{name}_category = {base} ∧ {cat}+{base}+{ties} = test_{name}.length')
 report.update(category_closer=cat,pooled_closer=base,ties=ties)
 for k,p in enumerate(test):
  lines.append([name,p,cats[(p-1)%3],y[p]/unit,predictions['pooled'][k]/a,predictions['category'][k]/b,x[k]/a,yerr[k]/b])
 print(name,report,flush=True)
with (dest/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['split','prompt','type','observed_ms','pooled_pred_ms','category_pred_ms','pooled_absolute_error_ms','category_absolute_error_ms'])
 w.writerows(lines)
(dest/'Prediction.lean').write_text('\n'.join(z)+'\n',encoding='utf8')
(dest/'summary.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
if args.lean is None:raise SystemExit(0)
command=[args.lean,'-s','65536','Prediction.lean']
version=subprocess.check_output([args.lean,'--version'],text=True)
p=subprocess.run(command,cwd=dest,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8')
(dest/'lean.log').write_text(version+str(command)+'\n'+p.stdout,encoding='utf8')
if p.returncode:
 print('\n'.join(l for l in p.stdout.splitlines() if 'axioms' not in l)[:1800])
 raise RuntimeError('Lean failed, inspect lean.log')
count=sum(x.startswith('theorem ') for x in z)
assert p.stdout.count('does not depend on any axioms')==count
print('Checked',count,'finite statements, no axioms.',dest)
