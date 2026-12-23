"""Reweight the three observed mean latencies at each integer format percentage.
From the repository root run python mix.py data/expanded.json
Only the Python standard library is required. This is a scenario calculation.
"""
import csv,json,argparse
from pathlib import Path
from fractions import Fraction as F
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("source",type=Path)
ap.add_argument("--lean",type=Path)
args=ap.parse_args()
if not __debug__: raise ValueError("Please use standard Python without -O")
d=json.loads(args.source.read_text(encoding="utf8"))
rows=d['rows'];cats=['format','code','prose']
index={(r['p'],r['rep'],r['arm']):r for r in rows}
keys=[(p,j) for p in range(1,25) for j in (1,2)]
assert set(index)=={(*k,a) for k in keys for a in "ABC"} and len(rows)==144
def rnd(x):
    return (1 if x>=0 else -1)*int(abs(x)+F(1,2))
raw=[[index[*k,a]['ns'] for a in 'ABC']+[cats.index(index[*k,'A']['category'])]+[index[*k,a][v] for a in 'BC' for v in ('draft_calls','main_calls','draft_ns')] for k in keys]
assert all(sum(1 for r in raw if r[3]==i)==16 for i in range(3))
assert all(index[*k,a]['category']==index[*k,'A']['category'] for k in keys for a in "BC")
def sums(i):
    return [sum(r[i] for r in raw if r[3]==g) for g in range(3)]
def latency(i,p):
    f,c,w=sums(i)
    return F(2*p*f+(100-p)*(c+w),200*16*1000000)
matrix=[[p,*[rnd(latency(i,p)) for i in range(3)],rnd(latency(1,p)-latency(0,p)),int(latency(1,p)<latency(0,p))] for p in range(101)]
with open("diagnostics.csv","w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(['format_pct','A_ms','B_ms','C_ms','B_minus_A_ms','B_faster_raw'])
    w.writerows(matrix)
win=[v[0] for v in matrix if v[-1]]
matched=[r for r in raw if r[4:6]==r[7:9]]
def stats(g):
    if not g:return [0,0,0,0]
    return [len(g),sum(1 for r in g if r[2]>r[1]),rnd(F(sum(r[2]-r[1] for r in g),len(g)*10**6)),rnd(F(sum(r[9]-r[6] for r in g),len(g)*10**6))]
print('B faster at the following whole percentages',win)
print('Same B and C forward counts, pairs, positive, total extra ms, draft extra ms',stats(matched))
print('Selected scenarios', [r for r in matrix if r[0] in [0,50,80,90,95,100,min(win or [101])-1,min(win or [101])]])
if args.lean:
    text="""import Std
set_option maxHeartbeats 0
set_option maxRecDepth 20000
-- Fields are wall times for A B C, category, then draft count,
-- main count, draft duration for B, then the same for C.
structure Obs where
  a : Int
  b : Int
  c : Int
  g : Nat
  db : Nat
  tb : Nat
  xb : Int
  dc : Nat
  tc : Nat
  xc : Int
"""
    def ln(x):return '⟨'+','.join(map(str,x))+'⟩'
    text+='def obs : List Obs := [\n'+',\n'.join(map(ln,raw))+']\n'
    text+=r"""
def sumG (f : Obs → Int) (g : Nat) := ((obs.filter fun x => x.g == g).map f).sum
def roundMs (x d : Int) : Int :=
 if x < 0 then -((-2*x+d)/(2*d)) else (2*x+d)/(2*d)
def weighted (gs : List Int) (k : Nat) : Int :=
  2*(k:Int)*gs[0]! + (100-(k:Int))*(gs[1]!+gs[2]!)
def den : Int := 200*16*1000000
def grid (a b c : List Int) (k : Nat) : List Int :=
 let u := weighted a k
 let v := weighted b k
 [k,roundMs u den,roundMs v den,roundMs (weighted c k) den,roundMs (v-u) den,if v<u then 1 else 0]
def matched := obs.filter fun x => x.db == x.dc && x.tb == x.tc
def diagnostic (s : List Obs) : List Int :=
 let n : Int := s.length * 1000000
 [s.length, (s.filter (fun x => x.c > x.b)).length,roundMs ((s.map (fun x => x.c-x.b)).sum) n,
  roundMs ((s.map (fun x => x.xc-x.xb)).sum) n]
"""
    def claim(name,prop):
        return f"theorem {name} : {prop} := by decide +kernel\n#print axioms {name}\n"
    text+=claim("coverage","obs.length = 48 ∧ [0,1,2].map (fun i => (obs.filter fun x => x.g == i).length) = [16,16,16] ∧ 2 * 24 * 3 = 144 ∧ 24 * 2 * 64 = 3072 ∧ 18+2 = 20")
    for i,name in enumerate("abc"):
        text+=f'def {name} : List Int := {sums(i)}\n'
        text+=claim('sums_'+name,f'[0,1,2].map (sumG Obs.{name}) = {name}')
    text+=claim("mix_table",f"(List.range 101).map (grid a b c) = {matrix}")
    text+=claim("lower_cost",f"((List.range 101).filter (fun k => weighted b k < weighted a k)) = {win}")
    text+=claim("equal_counts",f"diagnostic matched = {stats(matched)}")
    args.lean.write_text(text,encoding='utf8')
