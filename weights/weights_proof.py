import json,math,pathlib
z=['''import Std
set_option maxRecDepth 20000
set_option maxHeartbeats 0
-- Numbers in bytes, parameter counts and integer tenths of one percent.
-- Classes: 1 = projection matrix, 2 = embedding, 3 = norm, 4 = lm_head.
structure Tensor where
  cls : Nat
  dims : List Nat
  bytes : Nat
def total (ts : List Tensor) := (ts.map (fun t => (t.dims.foldl Nat.mul 1))).sum
def byKind (ts : List Tensor) (k : Nat) := ts.filter (fun t => t.cls == k)
def bf16ok (t : Tensor) : Bool := t.bytes == (t.dims.foldl Nat.mul 1) * 2
def rounded (n d : Nat) : Nat := (2*n+d)/(2*d)
def pct (n d : Nat) : Nat := rounded (1000*n) d
''']
def theorem(n,s):
 z.append('theorem '+n+' : '+s+' := by decide +kernel\n#print axioms '+n)
for tag in ('draft','target'):
 data=json.load(open(tag+'-tensors.json'));tensors=[];counts=[]
 for name,x in data.items():
  k=next(j+1 for j,suffix in enumerate(('_proj.weight','embed_tokens.weight','norm.weight','lm_head.weight')) if name.endswith(suffix))
  assert x['dtype']=='BF16'
  tensors.append('⟨%s, %s, %s⟩'%(k,x['shape'],x['data_offsets'][1]-x['data_offsets'][0]));counts.append((k,math.prod(x['shape'])))
 z.append(f'def {tag} : List Tensor := ['+',\n'.join(tensors)+']')
 theorem(tag+'_source',f'{tag}.length = {len(tensors)} ∧ {tag}.all bf16ok = true ∧ total {tag} = {sum(x for _,x in counts)}')
 for k in range(1,5):
  a=[x for i,x in counts if i==k]
  theorem(tag+'_class_'+str(k),f'(byKind {tag} {k}).length = {len(a)} ∧ total (byKind {tag} {k}) = {sum(a)}')
z.append('''-- Runtime assumption: tied input/output embeddings count only once.
def proj := total (byKind draft 1)
def rest := total (byKind draft 2) + total (byKind draft 3)
def denseB := 2 * (proj+rest)
def quantB (bits : Nat) := (proj * bits)/8 + 2*rest
def targetB := 2 * total target
''')
theorem('distinct','proj+rest = 596049920 ∧ rest = 155648000 ∧ pct proj (proj+rest) = 739 ∧ pct rest (proj+rest) = 261 ∧ (byKind draft 1).length = 196')
theorem('payload','denseB = 1192099840 ∧ quantB 4 = 531496960 ∧ quantB 8 = 751697920 ∧ (proj*4)%8 = 0 ∧ 2*rest = 311296000 ∧ 2*proj = 880803840 ∧ proj/2 = 220200960')
theorem('draft_saving','denseB - quantB 4 = 660602880 ∧ pct (denseB-quantB 4) denseB = 554 ∧ pct (16-4) 16 = 750')
theorem('combined','targetB = 8044936192 ∧ targetB + denseB = 9237036032 ∧ targetB + quantB 4 = 8576433152 ∧ pct (denseB-quantB 4) (targetB+denseB) = 72')
theorem('values','rounded denseB 1000000 = 1192 ∧ rounded (quantB 4) 1000000 = 531 ∧ rounded (quantB 8) 1000000 = 752 ∧ rounded (denseB - quantB 4) 1000000 = 661 ∧ rounded targetB 1000000 = 8045 ∧ rounded (targetB + denseB) 1000000 = 9237 ∧ rounded (targetB+quantB 4) 1000000 = 8576')
theorem('payload_series','rounded (2*rest) 1000000 = 311 ∧ rounded (2*proj) 1000000 = 881 ∧ rounded (proj/2) 1000000 = 220 ∧ rounded proj 1000000 = 440 ∧ 196+113+1+1 = 311 ∧ rounded proj 100000 = 4404 ∧ rounded (proj+rest) 100000 = 5960')
theorem('benchmark_plan','3*4 = 12 ∧ 12*3*2 = 72 ∧ 12*2 = 24 ∧ 12*2*64 = 1536 ∧ 72*64 = 4608')
pathlib.Path("Weights.lean").write_text('\n'.join(z)+'\n',encoding="utf-8")
