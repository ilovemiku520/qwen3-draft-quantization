"""Decompose the NF4 vs BF16 difference, paired within each prompt and round.
python decompose.py result.json --csv attribution.csv
Each forward stage obeys time = calls * average duration. Split its change
symmetrically using (C_count-B_count)*(C_rate+B_rate)/2 and
(C_rate-B_rate)*(C_count+B_count)/2. Average after decomposition.
Adapted from the idea of Kitagawa (1955), doi:10.1080/01621459.1955.10501299.
The residual includes all unassigned time. These components are descriptive.
"""
import argparse,json,csv,math
from fractions import Fraction as F
from pathlib import Path

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('data',type=Path)
ap.add_argument('--csv',type=Path,default=Path("attribution.csv"))
ap.add_argument('--lean',type=Path,help="Also generate a Lean 4 certificate for the recorded integer observations.")
args=ap.parse_args()
if not __debug__:raise RuntimeError("Assertions must be enabled.")
data=json.loads(args.data.read_text(encoding="utf8"))
rows=data['rows']
by={(r['p'],r['rep'],r['arm']):r for r in rows}
assert len(by)==len(rows) and len(rows)>0
pairs=sorted(set((p,r) for p,r,a in by))
assert len(pairs)==len(data['prompts'])*data['rounds'] and len(rows)==len(pairs)*3
stages=[('draft','draft_calls'),('target','main_calls')]
headers=['draft_count','draft_rate','target_count','target_rate','other','total']
def split(b,c):
    out=[]
    for tag,key in stages:
        m,n=b[key],c[key]
        assert m>0 and n>0
        x,y=F(c[tag+'_ns'],n),F(b[tag+'_ns'],m)
        out.extend([(n-m)*(x+y)/2,(x-y)*(n+m)/2])
        assert sum(out[-2:])==c[tag+'_ns']-b[tag+'_ns']
    delta=c['ns']-b['ns']
    residual=lambda r:r['ns']-r['draft_ns']-r['target_ns']
    assert residual(c)>=0 and residual(b)>=0
    out.extend([residual(c)-residual(b),delta])
    assert sum(out[:-1])==delta
    return out
dump=[]; groups={}; raw=[]
for i,j in pairs:
    b,c=by[i,j,'B'],by[i,j,'C']
    assert b['category']==c['category']
    v=split(b,c)
    dump.append([i,j,b['category'],*[float(z/10**6) for z in v]])
    groups.setdefault("overall",[]).append(v)
    groups.setdefault(b['category'],[]).append(v)
    raw.append([b['ns'],c['ns']]+[v for t,k in stages for q in (b,c) for v in (q[k],q[t+'_ns'])])
with args.csv.open("w",encoding='utf-8-sig',newline="") as output:
    wr=csv.writer(output)
    wr.writerow(['prompt','round','type',*[h+'_ms' for h in headers]])
    wr.writerows(dump)
def nearest(z):
    return (1 if z>=0 else -1)*int(abs(z)+F(1,2))
for name,v in groups.items():
    vals=[F(sum(t),len(v)*10**6) for t in zip(*v)]
    print(name,dict(zip(headers,[round(float(x),4) for x in vals])))
    if name=="overall":
        scores=[nearest(x) for x in vals]
        parts=[nearest(vals[0]+vals[1]),nearest(vals[2]+vals[3]),scores[4],scores[5]]
        print('rounded ms',scores, 'stage totals',parts)
if args.lean:
    u=math.lcm(*(r[k] for r in raw for k in (2,4,6,8)))
    cert=r"""import Std
set_option maxRecDepth 25000
set_option maxHeartbeats 0
-- n and m are C and B call counts. x and y are exact scaled mean times.
theorem symmetric (n m x y : Int) :
  (n-m)*(x+y)+(x-y)*(n+m)=2*(n*x-m*y) := by
    simp only [Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_comm x n, Int.mul_comm x m, Int.mul_comm y n, Int.mul_comm y m] <;> omega
#print axioms symmetric
structure Pair where
  wallB : Int
  wallC : Int
  dm : Int
  db : Int
  dn : Int
  dc : Int
  tm : Int
  tb : Int
  tn : Int
  tc : Int
"""
    cert+=f'def u : Int := {u}\ndef data : List Pair := [\n'+',\n'.join('⟨'+','.join(map(str,r))+'⟩' for r in raw)+']\n'
    cert+=r"""
def valid (p : Pair) : Bool :=
  [p.dm,p.dn,p.tm,p.tn].all fun n => decide (n>0 ∧ u % n = 0)
def countTerm (m b n c : Int) := (n-m)*(u*c/n+u*b/m)
def costTerm (m b n c : Int) := (u*c/n-u*b/m)*(n+m)
def dc (p : Pair) := countTerm p.dm p.db p.dn p.dc
def dr (p : Pair) := costTerm p.dm p.db p.dn p.dc
def tc (p : Pair) := countTerm p.tm p.tb p.tn p.tc
def tr (p : Pair) := costTerm p.tm p.tb p.tn p.tc
def rest (p : Pair) := 2*u*((p.wallC-p.dc-p.tc)-(p.wallB-p.db-p.tb))
def total (p : Pair) := 2*u*(p.wallC-p.wallB)
def check (p : Pair) : Bool :=
  valid p && decide (dc p + dr p = 2*u*(p.dc-p.db) ∧ tc p + tr p = 2*u*(p.tc-p.tb) ∧
    dc p + dr p + tc p + tr p + rest p = total p)
def denom : Int := 2*u*data.length*1000000
def ms (f : Pair → Int) : Int :=
  let a := (data.map f).sum
  if a < 0 then -(((-a)*2+denom)/(2*denom)) else (a*2+denom)/(2*denom)
"""
    for name,claim in [
        ('accounted',f'data.length = {len(raw)} ∧ u > 0 ∧ denom > 0 ∧ data.all check = true'),
        ('inputs',f'[ms dc,ms dr,ms tc,ms tr,ms rest,ms total] = {scores}'),
        ('byStage',f'[ms (fun p => dc p+dr p),ms (fun p => tc p+tr p),ms rest,ms total] = {parts}')]:
        cert+=f'\ntheorem {name} : {claim} := by decide +kernel\n#print axioms {name}\n'
    args.lean.write_text(cert,encoding="utf8")
