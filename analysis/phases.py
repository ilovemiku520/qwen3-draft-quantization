"""Offline Qwen3 trial summary. Run python phases.py ../data/expanded.json from this folder.
Requires Python 3.10+, pinned Lean 4.19.0. No third-party Python dependencies.
Checks input correspondence and per-event accounting in Python. Lean checks
finite arithmetic and ID comparisons over the observed rows. No claims about
timing instrument accuracy or performance outside the actual measured data.
"""
from pathlib import Path
import json,sys,subprocess,csv,hashlib,argparse,ast,collections
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("input",type=Path)
parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"checked")
parser.add_argument('--lean',default='lean')
parser.add_argument("--generate-only",action="store_true")
parser.add_argument("--fixture",action="store_true",help="Process a synthetic test file, always clearly marked.")
args=parser.parse_args()
if not __debug__:raise RuntimeError('run without -O')
root=args.out.resolve()
root.mkdir(parents=True,exist_ok=True)
log=[]
def say(*args):
 line=" ".join(map(str,args))
 log.append(line);print(line,flush=True)
if args.fixture:say('SYNTHETIC TEST FIXTURE ONLY. No experimental results.')
source=args.input.read_bytes()
data=json.loads(source)
sha=hashlib.sha256(source).hexdigest()
say('SHA256',sha)
R=data['rounds']
P=len(data["prompts"])
assert R in (1,2) and P==24
cats=["format","code","prose"]
arms="ABC"
pairs=["BA","CA","CB"]
rows=data["rows"]
assert len(rows)==P*R*3
ikey=lambda x:(x["arm"],x["p"],x["rep"])
table={ikey(r):r for r in rows}
ps=list(range(1,P+1))
reps=list(range(1,R+1))
assert sorted(table)==[(a,p,r) for a in arms for p in ps for r in reps]
assert [row[0] for row in data['prompts']]==[cats[(p-1)%3] for p in ps]
assert len(set(row[1] for row in data['prompts']))==P
trial=Path(__file__).resolve().parent.parent/'run'/'phase_trial.py'
spec={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(trial.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('PROMPTS','MODELS','BLOCKS')}
assert list(map(tuple,data['prompts']))==spec['PROMPTS']
assert list(map(tuple,data['revisions']))==spec['MODELS']
for a,p,r in table:
 row=table[a,p,r]
 assert row['category']==data["prompts"][p-1][0]
 seq=spec['BLOCKS'][(p-1)//3][(p-1)%3]
 if r==2:seq=seq[::-1]
 assert row['order']==seq.index(a)+1
 assert row['input_tokens']==table["A",p,1]['input_tokens']>0
 assert len(row['ids'])==64 and all(type(j)==int and j>=0 for j in row['ids'])
 assert isinstance(row['early_end'],bool)
 assert row['ns']>0
 trace=row['forward_trace_ns']
 assert all(k in ('T','D') and type(v)==int and v>0 for k,v in trace)
 for k,field,calls in [('T','target','main_calls'),('D','draft','draft_calls')]:
  x=[v for label,v in trace if label==k]
  assert len(x)==row[calls] and sum(x)==row[field+'_ns']
  assert row['first_'+field+'_ns']==(x[0] if x else 0)
 assert (row['draft_calls']==0 and row['main_calls']==64) if a=='A' else (row['draft_calls']>0 and row["main_calls"]>0)
 row['remaining_ns']=row['ns']-row['target_ns']-row['draft_ns']
 assert row['remaining_ns']>=0,'negative residual, investigate using raw times'
 row['matches_A']=row['ids']==table['A',p,r]['ids']
outfields=['p','category','rep','order','arm','input_tokens','ns','target_ns','draft_ns','remaining_ns','first_target_ns','first_draft_ns','main_calls','draft_calls','early_end','matches_A']
with (root/'requests.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=outfields,extrasaction='ignore')
 w.writeheader();w.writerows(rows)
say(data['hardware'],'prompts',P,'reps',R,'rows',len(rows),'tokens',len(rows)*64)
say('stage_ns',data['stage_ns'])
def rd(n,d):
 assert d>0
 return ((2*abs(n)+d)//(2*d)) * (-1 if n<0 else 1)
def obs(a,p,r):return f'o{a}_{p}_{r}'
def ids(a,p,r):return f'i{a}_{p}_{r}'
def th(k,expr):
 z.append('theorem '+k+' : '+expr+' := by decide +kernel\n#print axioms '+k)
def ln(name,lst):z.append(f'def {name} := ['+', '.join(lst)+']')
def lns(name,lst):z.append(f'def {name} : List Nat := '+str(lst))
z=["-- "+("SYNTHETIC TEST ONLY " if args.fixture else "")+"input SHA256 "+sha,r'''import Std
set_option maxHeartbeats 0
set_option maxRecDepth 20000
-- t is synchronized wall time. u and v are target/draft CUDA intervals (ns).
-- f and g are the first such intervals. c and d count forward invocations.
structure Rec where
 t : Nat
 u : Nat
 v : Nat
 f : Nat
 g : Nat
 c : Nat
 d : Nat
 eos : Nat
def rd (n den : Nat) := (2*n + den)/(2*den)
def delta10 (x y : Nat) : Int :=
 if x ≥ y then Int.ofNat (rd ((x-y)*1000) y) else -Int.ofNat (rd ((y-x)*1000) y)
def signedMean (x y d : Nat) : Int :=
 if x ≥ y then Int.ofNat (rd (x-y) d) else -Int.ofNat (rd (y-x) d)
def tt (xs : List Rec) := (xs.map Rec.t).sum
def agg (xs : List Rec) : List Nat :=
 let t := tt xs
 let u := (xs.map Rec.u).sum
 let v := (xs.map Rec.v).sum
 let n := xs.length
 let ms := n*1000000
 [n,t,rd (n*64*10000000000) t,rd t ms,rd u ms,rd v ms,rd (t-u-v) ms,
 rd (xs.map Rec.f).sum ms,rd (xs.map Rec.g).sum ms,
 rd ((xs.map Rec.c).sum*10) n,rd ((xs.map Rec.d).sum*10) n,
 (xs.map Rec.eos).sum, (xs.map Rec.c).sum,(xs.map Rec.d).sum,u,v,t-u-v,rd t 10000000]
def valid (a : Rec) : Bool := a.t > 0 && a.t ≥ a.u+a.v && a.u ≥ a.f && a.v ≥ a.g && a.c > 0
def phaseTotals (xs : List Rec) :=
 let t := tt xs
 let u := (xs.map Rec.u).sum
 let v := (xs.map Rec.v).sum
 [t,u,v,t-u-v,(xs.map Rec.f).sum,(xs.map Rec.g).sum]
def pairedMs (xs ys : List Rec) :=
 ((phaseTotals xs).zip (phaseTotals ys)).map (fun r => signedMean r.1 r.2 (xs.length*1000000))
def rel (xs ys : List Rec) : List Int :=
 let x := tt xs
 let y := tt ys
 [delta10 y x, delta10 x y]
def win (p x y : List Nat) := ((p.zip (x.zip y)).filter (fun r => r.2.1 < r.2.2)).map Prod.fst
def change (x y : List Nat) := (x.zip y).map (fun r => delta10 r.2 r.1)
''']
th("size",f'({P}:Nat)*{R}*3={len(rows)} ∧ {len(rows)}*64={len(rows)*64} ∧ ({P}:Nat)*{R}*64={P*R*64}')
stage_ms={key:rd(val,10**6) for key,val in data['stage_ns'].items()}
if stage_ms:
 th('stage_times',f'{list(data["stage_ns"].values())}.map (fun v => rd v 1000000) = {list(stage_ms.values())}')
 say('stage_ms',stage_ms)
for a,p,r in sorted(table):
 row=table[a,p,r]
 values=[row[k] for k in ('ns','target_ns','draft_ns','first_target_ns','first_draft_ns','main_calls','draft_calls')]+[int(row['early_end'])]
 z.append(f'def {obs(a,p,r)} : Rec := ⟨'+','.join(map(str,values))+'⟩')
 lns(ids(a,p,r),row['ids'])
 for tag,fld,count,prefix in [('T','u','c','f'),('D','v','d','g')]:
  events=[v for k,v in row['forward_trace_ns'] if k==tag]
  name=tag+'_'+obs(a,p,r)
  lns(name,events)
  src=obs(a,p,r)
  th('trace_'+name,f'{name}.length = {src}.{count} ∧ {name}.sum = {src}.{fld} ∧ {name}.headD 0 = {src}.{prefix}')
for a in arms:
 th('id_lengths_'+a,' ∧ '.join(f'{ids(a,p,r)}.length = 64' for p in ps for r in reps))
 th('valid_'+a,' ∧ '.join(f'valid {obs(a,p,r)} = true' for p in ps for r in reps))
for i,j in pairs:
 lab=i+j
 mismatch=[p for p in ps if any(table[i,p,r]['ids']!=table[j,p,r]['ids'] for r in reps)]
 passed=sum(table[i,p,r]['ids']==table[j,p,r]['ids'] for p in ps for r in reps)
 ln('eq'+lab,[f'({ids(i,p,r)} == {ids(j,p,r)})' for p in ps for r in reps])
 ln('ok'+lab,['('+' && '.join(f'{ids(i,p,r)} == {ids(j,p,r)}' for r in reps)+')' for p in ps])
 th('matches_'+lab,f'(eq{lab}.filter id).length = {passed} ∧ ((List.range {P}).filter (fun p => !ok{lab}[p]!)).map (fun i => i+1) = {mismatch}')
 say(lab,'matching requests',passed,'/',P*R,'different prompts',mismatch)
if R==2:
 for a in arms:
  matched=[p for p in ps if table[a,p,1]['ids']==table[a,p,2]['ids']]
  ln('repeats'+a,[f'({ids(a,p,1)} == {ids(a,p,2)})' for p in ps])
  th('repeat_'+a,f'(repeats{a}.filter id).length = {len(matched)}')
  say(a,'same in repeats',len(matched))
same=[p for p in ps if all(table[a,p,r]['ids']==table['A',p,1]['ids'] for a in arms for r in reps)]
ln('allSame',['('+' && '.join(f'{ids(a,p,r)} == {ids("A",p,1)}' for a in arms for r in reps if (a,r)!=('A',1))+')' for p in ps])
th('stable_prompts',f'((List.range {P}).filter (fun p => allSame[p]!)).map (fun i => i+1) = {same} ∧ ({len(same)}:Nat)*{R}*64={len(same)*R*64}')
say('same IDs across all arms and rounds',len(same),same)
w=data['weights']
t,b,n=[w[k]['cuda_allocated_delta_B'] for k in ['target','bf','nf']]
assert b>n>0 and t>0
mem=[rd(v,10**6) for v in [t,b,n,b-n,t+b,t+n]]+[rd(1000*(b-n),d) for d in [b,b+t]]
th('memory',f'({b}:Nat) > {n} ∧ {b}-{n} = {b-n} ∧ [{t},{b},{n},{b}-{n},{t}+{b},{t}+{n}].map (fun x => rd x 1000000) = {mem[:6]} ∧ rd (1000*({b}-{n})) {b} = {mem[6]} ∧ rd (1000*({b}-{n})) ({t}+{b}) = {mem[7]}')
say('allocated MB target,Bdraft,Cdraft,saved,target+B,target+C',mem[:6],'savings % draft / pair',mem[6]/10,mem[7]/10)
groups={'overall':ps,**{c:[p for p in ps if (p-1)%3==j] for j,c in enumerate(cats)},'same':same,'original':ps[:12],'added':ps[12:],'sql':[10]}
for r in reps:groups['round'+str(r)]=ps
for cohort in ['original','added']:
 for cat in cats:groups[cohort+'_'+cat]=[p for p in groups[cohort] if p in groups[cat]]
summaries={}
for label,idx in groups.items():
 if not idx:continue
 used=[int(label[-1])] if label.startswith('round') else reps
 report={'prompts':idx,'reps':used,'arms':{},'contrasts':{}}
 summaries[label]=report
 say('\n'+label,len(idx),'prompts')
 lns('ps_'+label,idx)
 totals={}
 phases={}
 for a in arms:
  name=a+'_'+label
  g=[table[a,p,r] for p in idx for r in used]
  sm=lambda key:sum(v[key] for v in g)
  nm=len(g)
  den=nm*10**6
  t=sm('ns')
  u=sm('target_ns')
  v=sm('draft_ns')
  phases[a]=[t,u,v,t-u-v,sm('first_target_ns'),sm('first_draft_ns')]
  x=[nm,t,rd(nm*64*10**10,t),rd(t,den),rd(u,den),rd(v,den),rd(t-u-v,den),rd(sm('first_target_ns'),den),rd(sm('first_draft_ns'),den),rd(sm('main_calls')*10,nm),rd(sm('draft_calls')*10,nm),sm('early_end'),sm('main_calls'),sm('draft_calls'),u,v,t-u-v,rd(t,10**7)]
  ln(name,[obs(a,p,r) for p in idx for r in used])
  th('metrics_'+name,f'agg {name} = {x}')
  ln('per_'+name,['('+'+'.join(f'{obs(a,p,r)}.t' for r in used)+')' for p in idx])
  totals[a]=[sum(table[a,p,r]['ns'] for r in used) for p in idx]
  report['arms'][a]=dict(zip('requests ns tokens_per_second ms target_ms draft_ms residual_ms first_target_ms first_draft_ms main_calls draft_calls eos_count total_main_calls total_draft_calls total_target_ns total_draft_ns total_residual_ns seconds'.split(),[xi/10 if j in [2,9,10] else xi/100 if j==17 else xi for j,xi in enumerate(x)]))
  say(a,'tok/s',x[2]/10,'wall,target,draft,residual,firstT,firstD ms',x[3:9],'calls T,D',x[9]/10,x[10]/10,'EOS',x[11],'total s',x[17]/100)
 for i,j in pairs:
  a,b=totals[i],totals[j]
  x,y=sum(a),sum(b)
  d=[rd((y-x)*1000,x),rd((x-y)*1000,y)]
  ds=[rd(l-h,len(idx)*len(used)*10**6) for l,h in zip(phases[i],phases[j])]
  wins=[p for p,l,h in zip(idx,a,b) if l<h]
  pct=[rd((h-l)*1000,l) for l,h in zip(a,b)]
  first=i+'_'+label
  second=j+'_'+label
  th('compare_'+i+j+'_'+label,f'pairedMs {first} {second} = {ds} ∧ rel {first} {second} = {d} ∧ win ps_{label} per_{first} per_{second} = {wins} ∧ change per_{first} per_{second} = {pct} ∧ (win ps_{label} per_{first} per_{second}).length = {len(wins)}')
  say(i+j,'speed %',d[0]/10,'latency %',d[1]/10,'wins',len(wins),wins,'delta wall,T,D,residual,firstT,firstD ms',ds)
  report['contrasts'][i+j]=dict(delta_ms=dict(zip(['wall','target','draft','residual','first_target','first_draft'],ds)),speed_pct=d[0]/10,latency_pct=d[1]/10,winning_prompts=wins,prompt_speed_pct=[v/10 for v in pct])
  if label=='overall':say('prompt speed changes %',[v/10 for v in pct])
output={'stageMs':stage_ms,'fixture':args.fixture,'inputSHA256':sha,'rounds':R,'memoryMB':mem[:6],'savedPctDraft':mem[6]/10,'savedPctPair':mem[7]/10,'summary':summaries}
(root/'summary.json').write_text(json.dumps(output,indent=2),encoding='utf8')
(root/'summary.txt').write_text('\n'.join(log)+'\n',encoding='utf8')
(root/'Phases.lean').write_text('\n'.join(z)+'\n',encoding='utf8')
if not args.generate_only:
 cmd=[args.lean,'-s','65536','Phases.lean']
 version=subprocess.check_output([args.lean,'--version'],text=True)
 p=subprocess.run(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8')
 (root/'lean.log').write_text(version+'\n'+str(cmd)+'\n'+p.stdout,encoding='utf8')
 if p.returncode or 'error:' in p.stdout or 'sorryAx' in p.stdout:
  print(p.stdout[:2200]);raise RuntimeError('Lean did not complete cleanly. Check lean.log.')
 count=sum(line.startswith('theorem ') for line in z)
 assert p.stdout.count('does not depend on any axioms')==count, 'Review lean.log for axiom use.'
 print('Lean checked',count,'closed statements without axioms',root/'lean.log')
else:print('Lean verification skipped, generation only.')
