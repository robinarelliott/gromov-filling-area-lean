import Frozen16Coverage
namespace Frozen16

/-- Signed cyclic shifts and reversal act on the doubled, antipodally closed word. -/
def winPos (n g i : Nat) :=
  let s := g%(2*n)
  if g<2*n then (s+i)%(2*n) else (s+2*n-i)%(2*n)
def winIndex (n g i : Nat) := winPos n g i % n
def winSign (n g i : Nat) : Int := if winPos n g i < n then 1 else -1
def winLabel (n bins g i a : Nat) := if winPos n g i < n then a else bins-1-a
def winDir (n g : Nat) : Int := if g<2*n then 1 else -1
def invariantAllowance (i j : Nat) : Int :=
  (#[8204,7912,7094,5792,4096,2120,0,-2120,-4096,-5792,-7094,-7912] : Array Int)[max i j - min i j]!
def newCoupling : ZMat 24 := ofFn fun i j =>
  if i.val<12 then
    if j.val<12 then invariantAllowance i j else coupling i (j.val-12)
  else if j.val<12 then coupling j (i.val-12) else invariantAllowance (i.val-12) (j.val-12)
def difference : ZMat 12 := ofFn fun i j => allowance i j-invariantAllowance i j

/-- Read the skew entry directly from the labels at its two indices. -/
def edge (tag i j a b : Nat) : Int :=
  let n := if tag==6 then 12 else tag
  let t := if tag==48 then halfTable else if tag==24 then unitTable else coarseTable
  let m := if tag==6 then 2 else 1
  if i < j then t[cell n ((j-i)*m) a b]!
  else if j < i then -t[cell n ((i-j)*m) b a]! else 0

def wordImage (n bins g : Nat) (p : Array Nat) : Array Nat :=
  (Array.range n).map fun i => winLabel n bins g i (p[winIndex n g i]!)
def imageChoice (n bins : Nat) (p : Array Nat) : Nat := Id.run do
  let mut best := 0
  let mut head := p[0]!
  for g in [:4*n] do
    let a := winLabel n bins g 0 (p[winIndex n g 0]!)
    if a ≤ head then
      if a < head then
        best := g
        head := a
      else
        for i in [1:n] do
          let x := winLabel n bins g i (p[winIndex n g i]!)
          let y := winLabel n bins best i (p[winIndex n best i]!)
          if x < y then
            best := g
            break
          if y < x then break
  return best
def imageOf (tag : Nat) (p : List Nat) : Array Nat :=
  let n := width tag
  let bins := if tag==6 then 12 else tag
  wordImage n bins (imageChoice n bins p.toArray % (4*n)) p.toArray

def coversAllRoots (tag : Nat) (ws : List Witness) : Bool :=
  if tag==48 || tag==24 then
    let seen := signatures tag ws
    (families tag).all fun f => visit f (fun p => seen.contains (signatureInput tag (imageOf tag p)))
  else
    let seen := codeSet ws
    (families tag).all fun f => visit f (fun p => seen.contains (pack (imageOf tag p).toList))
end Frozen16
