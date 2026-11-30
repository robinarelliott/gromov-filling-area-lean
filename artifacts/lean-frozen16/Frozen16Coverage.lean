import Frozen16Compute
namespace Frozen16
/-- Extend bin labels by their antipodal complements. -/
def extended (bins : Nat) (p : Array Nat) (i : Nat) :=
  let k := i % (2*p.size)
  if k < p.size then p[k]! else bins-1-p[k-p.size]!

def canonical (bins : Nat) (p : Array Nat) : Bool := Id.run do
  let n := p.size
  for shift in [:2*n] do
    if extended bins p shift < p[0]! then return false
    if extended bins p shift == p[0]! then
      for back in [false,true] do
        for i in [1:n] do
          let j := if back then shift+2*n-i else shift+i
          let a := extended bins p j
          if a < p[i]! then return false
          if a > p[i]! then break
  return true

def pack (p : List Nat) : Nat := p.foldr (fun x tail => x+64*tail) 0

/-- A full matrix signature. Hash collisions cannot identify two different arrays. -/
def signatureInput (tag : Nat) (p : Array Nat) : Array Int := Id.run do
  let table := if tag==48 then halfTable else unitTable
  let mut s := #[]
  for i in [:24] do
    for j in [i+1:24] do s := s.push table[cell tag (j-i) p[i]! p[j]!]!
  return s

def unpack (n code : Nat) := (Array.range n).map (label code)
def signatures (tag : Nat) (ws : List Witness) : Std.HashSet (Array Int) :=
  Std.HashSet.ofList (ws.map (fun w => signatureInput tag (unpack 24 w.code)))
def codeSet (ws : List Witness) : Std.HashSet Nat :=
  Std.HashSet.ofList (ws.map Witness.code)

structure Family where
  n : Nat
  bins : Nat
  step : Nat
  least : Nat
  root : Nat
  stride : Nat
deriving DecidableEq, Repr

def families (tag : Nat) : List Family :=
  match tag with
  | 48 => (List.range 4).map fun r => ⟨24,48,2,r,r,1⟩
  | 24 => [⟨24,24,1,2,2,1⟩]
  | 12 => [⟨24,24,1,3,3,2⟩,⟨24,24,1,4,5,2⟩]
  | 6  => [⟨12,12,1,3,3,1⟩,⟨12,12,1,4,4,1⟩,⟨12,12,1,5,5,1⟩]
  | _ => []

def lowDigit (f : Family) (lo remaining : Nat) : Nat :=
  max f.least (max (lo-f.step) ((f.bins-1-f.root)-f.step*remaining))
def highDigit (f : Family) (hi remaining : Nat) : Nat :=
  min (f.bins-1-f.least) (min (hi+f.step) (f.bins-1-f.root+f.step*remaining))

/-- The state interval records the reachable unprojected end labels.
    A complete path stores the projected bin word in reverse. -/
def walk (f : Family) (test : List Nat → Bool) : Nat → Nat → Nat → List Nat → Bool
  | 0, _, _, rev => test rev.reverse
  | k+1, lo, hi, rev =>
    let l := lowDigit f lo (k+1)
    let h := highDigit f hi (k+1)
    let start := l/f.stride
    (List.range ((h/f.stride)+1-start)).all fun j =>
      let digit := start+j
      let a := max l (f.stride*digit)
      let b := min h (f.stride*(digit+1)-1)
      decide (b<a) || walk f test k a b (digit::rev)

def visit (f : Family) (test : List Nat → Bool) :=
  walk f test (f.n-1) f.root f.root [f.root/f.stride]

def leaf (tag : Nat) (ok : List Nat → Bool) (p : List Nat) : Bool :=
  !canonical (if tag==6 then 12 else tag) p.toArray || ok p

def covers (tag : Nat) (ws : List Witness) : Bool :=
  if tag==48 || tag==24 then
    let seen := signatures tag ws
    (families tag).all fun f => visit f (leaf tag fun p => seen.contains (signatureInput tag p.toArray))
  else
    let seen := codeSet ws
    (families tag).all fun f => visit f (leaf tag fun p => seen.contains (pack p))
end Frozen16
