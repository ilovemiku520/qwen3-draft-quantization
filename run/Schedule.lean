import Std
set_option maxRecDepth 10000
set_option maxHeartbeats 0
-- Each triple lists a 1-based prompt, its category (0 format, 1 code, 2 prose),
-- and the ordered arm indices (0 A, 1 B, 2 C).
abbrev Row := Nat × Nat × List Nat
def first : List Row := [(2, 1, [1, 2, 0]), (7, 0, [2, 0, 1]), (21, 2, [2, 0, 1]), (24, 2, [2, 1, 0]), (10, 0, [0, 2, 1]), (12, 2, [1, 0, 2]), (8, 1, [0, 1, 2]), (13, 0, [2, 1, 0]), (14, 1, [1, 0, 2]), (16, 0, [1, 0, 2]), (1, 0, [0, 1, 2]), (15, 2, [0, 2, 1]), (5, 1, [2, 0, 1]), (11, 1, [2, 1, 0]), (9, 2, [1, 2, 0]), (6, 2, [0, 1, 2]), (20, 1, [1, 2, 0]), (19, 0, [0, 1, 2]), (4, 0, [1, 2, 0]), (23, 1, [0, 2, 1]), (3, 2, [2, 0, 1]), (17, 1, [0, 2, 1]), (18, 2, [2, 1, 0]), (22, 0, [1, 0, 2])]
def second : List Row := [(22, 0, [2, 0, 1]), (18, 2, [0, 1, 2]), (17, 1, [1, 2, 0]), (3, 2, [1, 0, 2]), (23, 1, [1, 2, 0]), (4, 0, [0, 2, 1]), (19, 0, [2, 1, 0]), (20, 1, [0, 2, 1]), (6, 2, [2, 1, 0]), (9, 2, [0, 2, 1]), (11, 1, [0, 1, 2]), (5, 1, [1, 0, 2]), (15, 2, [1, 2, 0]), (1, 0, [2, 1, 0]), (16, 0, [2, 0, 1]), (14, 1, [2, 0, 1]), (13, 0, [0, 1, 2]), (8, 1, [2, 1, 0]), (12, 2, [2, 0, 1]), (10, 0, [1, 2, 0]), (24, 2, [0, 1, 2]), (21, 2, [1, 0, 2]), (7, 0, [1, 0, 2]), (2, 1, [0, 2, 1])]
def orders : List (List Nat) := [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]]
def covers (xs : List Row) : Bool :=
 xs.length == 24 && (List.range 24).all (fun i => xs.any (fun r => r.1 == i+1 && r.2.1 == i%3)) &&
 xs.all (fun r => orders.contains r.2.2) &&
 orders.all (fun a => (xs.filter (fun r => r.2.2 == a)).length == 4) &&
 (List.range 3).all (fun k =>
   let g := xs.filter (fun r => r.2.1 == k)
   g.length == 8 && orders.all (fun a => g.any (fun r => r.2.2 == a)))
theorem schedule_coverage : covers first = true ∧ covers second = true := by decide +kernel
#print axioms schedule_coverage
theorem reversed_round : second = first.reverse.map (fun r => (r.1,r.2.1,r.2.2.reverse)) := by decide +kernel
#print axioms reversed_round
def runSize (xs : List Row) := (xs.map (fun r => r.2.2.length)).sum
theorem plan_size : runSize first = 72 ∧ runSize (first ++ second) = 144 := by decide +kernel
#print axioms plan_size
-- Arithmetic guard only, assuming at most four draft calls per target call and 64 target calls.
theorem in_pool (t d : Nat) (ht : t ≤ 64) (hd : d ≤ 4*t) : t+d ≤ 512 := by omega
#print axioms in_pool
