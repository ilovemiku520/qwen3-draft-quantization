"""Generate closed integer checks from the paired data without trusting native_decide."""
def emit(out,by,groups,reps,k,R,delta,T,U,ZZ,r2,cs,outdata):
 lines=['''import Std
set_option maxRecDepth 100000
set_option maxHeartbeats 0
-- Observational inputs: each prompt's list of (BF16 ns, NF4 ns) pairs.
-- Δ is sum over repeats. Divide by R = r × 10^6 to express the mean in milliseconds.
abbrev Row := List (Int × Int)
def diff (xs : Row) := (xs.map fun p => p.2 - p.1).sum
def sq (x : Int) : Int := x*x
def scatter (ds : List Int) : Int :=
  (Int.ofNat ds.length)*(ds.map sq).sum - sq ds.sum
def errors (ds : List Int) (k b : Int) := ds.map fun d => k*d - b
def rss (ds : List Int) (k b : Int) := ((errors ds k b).map sq).sum
def rounded (n d a : Int) : Bool :=
  decide (d > 0 ∧ (2*a-1)*d < 2*n ∧ 2*n < (2*a+1)*d)
-- For a point L/D and positive margin q·√(S/f)/(10^9·D),
-- resolve the nearest integer of the upper endpoint via cross multiplication.
-- The lower endpoint uses negation. q is supplied externally. The inequalities
-- accommodate q changing by up to one integer unit on this 10^9 scale.
def upperFit (L D S f q a : Int) : Bool :=
  let low := (2*a-1)*D - 2*L
  let high := (2*a+1)*D - 2*L
  let z := f * (10^18 : Int)
  decide (D>0 ∧ S>0 ∧ f>0 ∧ q>1 ∧ high>0 ∧
    (low<0 ∨ sq low*z < 4*sq (q-1)*S) ∧
    4*sq (q+1)*S < sq high*z)
''']
 def add(s):lines.append(s)
 def th(name,expression):add(f'theorem {name} : {expression} := by decide +kernel\n#print axioms {name}\n')
 def ni(v): return str(v) if v>=0 else f'({v})'
 def il(vs):return '['+', '.join(map(ni,vs))+']'
 add(f'-- SHA256 {outdata["input_sha256"]}\ndef k : Int := {k}\ndef R : Int := {R}')
 th('scale',f'R = {len(reps)} * 1000000 ∧ k > 1')
 for j,g in enumerate(groups):
  b='['+', '.join('['+', '.join(f"({by[p][r,'B']}, {by[p][r,'C']})" for r in reps)+']' for p in g)+']'
  add(f'def rows{j} : List Row := {b}\ndef d{j} : List Int := {il(delta[p] for p in g)}')
  th(f'input_{j}',f'rows{j}.length = {k} ∧ (rows{j}.all (fun xs => xs.length == {len(reps)} && xs.all (fun x => x.1 > 0 && x.2 > 0))) = true ∧ rows{j}.map diff = d{j}')
  add(f'def t{j} : Int := {ni(T[j])}\ndef u{j} : Int := {U[j]}')
  th(f'moments_{j}',f'd{j}.sum = t{j} ∧ scatter d{j} = u{j} ∧ u{j} > 0')
 add('def allD := d0 ++ d1 ++ d2\ndef b0 := t0\ndef b1 := t1 - t0\ndef b2 := t2 - t0')
 th('normal_equations','(errors d0 k b0).sum = 0 ∧ (errors d1 k (b0+b1)).sum = 0 ∧ (errors d2 k (b0+b2)).sum = 0 ∧ (k*k*k : Int) > 0')
 th('sample_counts',f'allD.length = {3*k} ∧ (allD.filter (fun x => x > 0)).length = {outdata["positive"]}')
 add(f'def totalSS : Int := {ZZ}\ndef errorSS : Int := {9*k*sum(U)}')
 th('sums_of_squares','rss allD (3*k) (t0+t1+t2) = totalSS ∧ 9*(rss d0 k b0 + rss d1 k (b0+b1) + rss d2 k (b0+b2)) = errorSS')
 th('r_squared',f'rounded ((totalSS-errorSS)*1000) totalSS {round(r2*1000)} = true')
 cut=outdata['deleted_each']
 add("def leave := d0.flatMap fun x => d1.flatMap fun y => d2.map fun z => t0+t1+t2-x-y-z")
 minn,maxn=cut['min_numer'],cut['max_numer']
 th('deletion_range',f'leave.length = {cut["combinations"]} ∧ leave.min? = some {ni(minn)} ∧ leave.max? = some {ni(maxn)}')
 th('deletion_round',f'rounded {ni(minn)} (3*(k-1)*R) {round(cut["min_ms"])} = true ∧ rounded {ni(maxn)} (3*(k-1)*R) {round(cut["max_ms"])} = true')
 for key,w,s,L,S,S2,df,q,m,lo,hi in cs:
  z=lambda p,c:' + '.join(f'{ni(x**p)}*{c}{i}' for i,x in enumerate(w))
  add(f'-- Point numerator, scaled variance, Welch denominator. Weights {w} / {s}.')
  th('values_'+key, f'({z(1,"t")}) = {ni(L)} ∧ ({z(2,"u")}) = {S} ∧ ({" + ".join(f"{x**4}*sq u{j}" for j,x in enumerate(w))}) = {S2}')
  th('welch_df_'+key, f'({k}-1)*sq {S}*{df.denominator} = ({S2}:Int)*{df.numerator} ∧ ({S2}:Int) > 0')
  th('interval_'+key, f'rounded {ni(L)} ({s}*k*R) {ni(m)} = true ∧ upperFit {ni(L)} ({s}*k*R) {S} (k-1) {q} {ni(hi)} = true ∧ upperFit {ni(-L)} ({s}*k*R) {S} (k-1) {q} {ni(-lo)} = true')
 (out/'Paired.lean').write_text('\n'.join(lines),encoding='utf8')
