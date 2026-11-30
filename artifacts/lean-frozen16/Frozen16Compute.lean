import Std
namespace Frozen16
def knots : List (Nat × Int) := [(0,8118),(3,8829),(4,8900),(6,9458),(7,9882),
  (8,10039),(10,10689),(11,10823),(12,11414),(15,12541),(16,13100),
  (19,14174),(22,14768),(23,15420),(24,15615),(25,16066)]

def roundEven (x m : Int) : Int :=
  let q := x / m
  let r := 2*(x % m)
  if r < m || (r == m && q % 2 == 0) then q else q+1

def mantissa (k : Nat) : Int := Id.run do
  for ((l,a),(r,b)) in knots.zip knots.tail! do
    if l ≤ k && k ≤ r then
      return roundEven ((r-k:Int)*a + (k-l:Int)*b) (r-l:Int)
  return 0

def slots : Array Nat := #[171,173,121,150,203,157,180,187,165,136,247,228,199,205,173,233,223,214,191,169,90,88,116,131,181,161,19,208,212,221,197,220,196,142,109,194,207,144,220,217,218,190,178,164,187,210,200,216,231,215,240,227,246,258,256,235,266,239,335,305,334,312,287,297,290,263,282,248,250,263,261,284,264,269,252,232,195,225,237,245]
def selectors : Array Nat := #[0,1,2,3,4,5,86,86,87,81,88,83,89,89,10,11,12,13,14,1,15,16,13,17,18,19,5,20,21,102,82,102,103,103,24,4,25,26,27,6,19,14,4,17,28,19,16,29,30,19,31,32,19,8,5,100,82,21,83,83,102,113,114,82,85,20,20,20,20,23,35,36,4,37,27,38,39,7,21,11,16,12,14,19,40,18,25,5,25,5,26,9,33,33,103,100,21,22,34,34,34,34,41,42,3,100,43,35,44,14,8,35,45,13,46,46,43,31,40,39,40,47,47,83,34,26,100,85,99,21,26,101,100,106,114,3,31,9,30,48,32,49,50,51,52,53,28,13,54,55,45,56,54,57,40,3,27,24,24,6,23,18,36,100,9,3,4,4,3,105,24,13,41,43,42,46,4,12,35,3,102,33,37,2,102,101,23,23,5,85,1,6,1,5,18,18,32,18,24,23,5,33,33,37,21,24,5,33,0,114,3,8,3,2,37,0,7,42,3,3,2,23,9,22,82,19,20,20,25,117,19,14,37,27,47,58,59,60,61,62,63,64,65,66,65,67,68,48,127,69,51,13,70,71,72,72,57,62,73,73,52,15,74,49,75,52,76,33,77,16,78,77,77,30,49,79,68,55,55,36,4,50,76,40,15,41,102,2,48,48,19,19,89,44,0,13,47,8,8,26,103,17,31,0,4,49,19,23,7,7,4,4,100,47,46,19,45,35,25,42,27,27,35,35,5,24,6,26,43,14,21,89,2,2,25,25,23,24,14,20,14,8,23,0,44,44,14,14,33,14,1,23,43,8,20,37,2,2,33,33,23,42,43,23,14,3,106,5,0,0,3,3,34,14,43,22,43,5,20,34,33,33,23,23,34,0,2,8,25,14,14]
def oddWeights : Array Int := #[1069,3135,4987,6499,7568,8122]

def magnitude (b : Nat) : Int :=
  let s := slots[b%80]!
  let q := s/26
  let m := mantissa (s%26)
  if q ≥ 3 then m*2^(q-3) else roundEven m (2^(3-q))

def lookupValue (b : Nat) : Int := if b < 80 then magnitude b else -magnitude b

def corner (d a b : Nat) : Nat :=
  if a ≤ b+2*d && b ≤ a+2*d && 2*d ≤ a+b && a+b+2*d ≤ 96 then 1 else 0

def cellArea (d a b : Nat) : Nat :=
  corner d a b + corner d (a+1) b + corner d a (b+1) + corner d (a+1) (b+1) - 2

def cell (n d a b : Nat) := (d*n+a)*n+b
def orbit (n d a b : Nat) :=
  let u := n-1-a
  let v := n-1-b
  ([cell n d a b,cell n d b a,cell n d u v,cell n d v u,
    cell n (24-d) b u,cell n (24-d) u b,cell n (24-d) v a,cell n (24-d) a v]).foldl min (24*n*n)
def cellDepth (a b : Nat) := min (min a b) (min (47-a) (47-b))
/-- A natural key ordered first by resolution, then gap and cell positions.
    The exceptional sine coefficients occupy a separate range. -/
def key (d a b : Nat) : Nat :=
  let depth := cellDepth a b
  let short := min d (24-d)
  let n := if depth < 3 || (depth == 3 && short ≤ 4) then 48 else if depth < 6 then 24 else 12
  if n == 12 && short%2 == 1 && depth ≥ 12 then 1000000+short/2
  else n*60000 + orbit n d (a/(48/n)) (b/(48/n))

def exceptional (k : Nat) := 1000000 ≤ k && k < 1000006

def keys : Array Nat := Id.run do
  let mut seen : Std.HashSet Nat := {}
  for d in [1:24] do
    for a in [:48] do
      for b in [:48] do
        if cellArea d a b > 0 then
          let k := key d a b
          if !exceptional k then seen := seen.insert k
  return seen.toArray.qsort

def decoded : Std.HashMap Nat Int := Id.run do
  let mut m := {}
  for i in [:keys.size] do
    m := m.insert keys[i]! (lookupValue selectors[i]!)
  for i in [:6] do m := m.insert (1000000+i) oddWeights[i]!
  return m

def table (n : Nat) : Array Int := Id.run do
  let mut t := Array.replicate (24*n*n) 0
  for d in [1:24] do
    for a in [:48] do
      for b in [:48] do
        if cellArea d a b > 0 && (n == 48 || (n == 24 && cellDepth a b ≥ 4) ||
            (n == 12 && cellDepth a b ≥ 6)) then
          t := t.set! (cell n d (a*n/48) (b*n/48)) (decoded.getD (key d a b) 0)
  return t
def halfTable := table 48
def unitTable := table 24
def coarseTable := table 12

def actionNumerator : Int := Id.run do
  let mut s := 0
  for d in [1:24] do
    for a in [:48] do
      for b in [:48] do
        s := s + (24-d : Nat)*(cellArea d a b)*halfTable[cell 48 d a b]!
  return s

def gridCheck : Bool := Id.run do
  if keys.size != 391 || selectors.size != 391 || slots.size != 80 then return false
  for d in [1:24] do
    for a in [:48] do
      for b in [:48] do
        if cellArea d a b > 0 then
          let w := halfTable[cell 48 d a b]!
          if cellDepth a b ≥ 4 && unitTable[cell 24 d (a/2) (b/2)]! != w then return false
          if cellDepth a b ≥ 6 && coarseTable[cell 12 d (a/4) (b/4)]! != w then return false
  return true

abbrev ZMat (n : Nat) := Vector (Vector Int n) n
def get {n : Nat} (A : ZMat n) (i j : Fin n) := (A.get i).get j
def ofFn {n : Nat} (f : Fin n → Fin n → Int) : ZMat n := Vector.ofFn (fun i => Vector.ofFn (f i))
def reduced {n : Nat} (A : ZMat (n+1)) : ZMat n := ofFn fun i j =>
  get A i.succ j.succ -
    (get A i.succ 0 * get A j.succ 0) / get A 0 0 -
    (if i=j then (n:Int) else 0)

def pivots : (n : Nat) → ZMat n → Bool
  | 0, _ => true
  | n+1, A => decide (0 < get A 0 0) && pivots n (reduced A)

def label (code i : Nat) := (code / 64^i) % 64

def skew (tag code i j : Nat) : Int := Id.run do
  let n := if tag == 6 then 12 else tag
  let t := if tag == 48 then halfTable else if tag == 24 then unitTable else coarseTable
  let d := (if tag==6 then 2 else 1) * (max i j - min i j)
  let a := label code (min i j)
  let b := label code (max i j)
  let w := t[cell n d a b]!
  return if i < j then w else if j < i then -w else 0

def coupling (i j : Nat) : Int :=
  let d : Int := (2*j+1:Int)-2*i
  let val := coarseTable[cell 12 d.natAbs 5 5]!
  if d > 0 then val else -val

def allowance (i j : Nat) : Int :=
  let u := coupling 0 0
  let v := coupling 0 6
  let s : Int := (Int.toNat (u*u+v*v)).sqrt
  (coupling i 0*coupling j 0+coupling i 6*coupling j 6+s/2)/s +
    (if i=j then 16 else 0)

def couplingMatrix : ZMat 24 := ofFn fun i j =>
  if i.val < 12 then
    if j.val < 12 then allowance i.val j.val else coupling i.val (j.val-12)
  else if j.val < 12 then coupling j.val (i.val-12) else allowance (i.val-12) (j.val-12)

/-- Real symmetric block matrix for the local Hermitian trace certificate.
    The inner twelve-dimensional matrices include the common allowance. -/
def localMatrix (tag code : Nat) (d : Array Int) (n : Nat) : ZMat (n+n) :=
  let W := (Array.range n).map fun i => (Array.range n).map fun j => skew tag code i j
  let R := (Array.range n).map fun i => (Array.range n).map fun j =>
    (if i=j then d[i]! else 0) - (if tag==6 then allowance i j else 0)
  ofFn fun i j =>
    let u := i.val%n
    let v := j.val%n
    if (i.val < n) == (j.val < n) then (R[u]!)[v]!
    else if i.val < n then -(W[u]!)[v]! else (W[u]!)[v]!

def localCheck (tag code : Nat) (d : Array Int) : Bool :=
  let n := if tag==6 then 12 else 24
  let A := localMatrix tag code d n
  d.size==n && decide (d.sum ≤ (if tag==6 then 19902141 else 39804282)) &&
    decide (∀ i j, get A i j = get A j i) &&
    pivots (n+n) (ofFn fun i j => 4096*get A i j)

def width (tag : Nat) := if tag==6 then 12 else 24

structure Witness where
  code : Nat
  diagonal : Array Int

def parseRow (s : String) : Option Witness := do
  let first :: rest := s.splitOn " " | none
  return ⟨← first.toNat?, (← rest.mapM String.toInt?).toArray⟩

def readBatch (s : String) : List Witness :=
  ((s.splitOn "\n").filter (· != "")).filterMap parseRow

def checkBatch (tag : Nat) (ws : List Witness) : Bool :=
  ws.all fun w => localCheck tag w.code w.diagonal

end Frozen16
