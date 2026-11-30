import Frozen16Symmetry
namespace Frozen16
def binsFor (t : Nat) := if t==6 then 12 else t
def validTag (t : Nat) := t=48 ∨ t=24 ∨ t=12 ∨ t=6
def wordEntry (t : Nat) (p : Array Nat) (i j : Nat) := edge t i j p[i]! p[j]!
def directKey (t : Nat) (p : Array Nat) : Array Int :=
  Array.ofFn fun k : Fin 576 => wordEntry t p (k.val/24) (k.val%24)
def directSet (t : Nat) (ws : List Witness) :=
  Std.HashSet.ofList (ws.map fun w => directKey t (unpack 24 w.code))
def allPhysicalRoots (tag : Nat) (ws : List Witness) : Bool :=
  if tag==48 || tag==24 then
    let seen := directSet tag ws
    (families tag).all fun f => visit f (fun p => seen.contains (directKey tag (imageOf tag p)))
  else
    coversAllRoots tag ws

def permIx {n : Nat} (g : Nat) (i : Fin n) : Fin n :=
  ⟨winIndex n g i.val,Nat.mod_lt _ (Nat.zero_lt_of_lt i.isLt)⟩

def edgeLaw (t : Nat) : Prop :=
  ∀ g : Fin (4*width t), ∀ i j : Fin (width t), ∀ a b : Fin (binsFor t),
    edge t i j (winLabel (width t) (binsFor t) g i a) (winLabel (width t) (binsFor t) g j b) =
      winDir (width t) g * winSign (width t) g i * winSign (width t) g j *
      edge t (permIx g i) (permIx g j) a b

instance (t : Nat) : Decidable (edgeLaw t) := by unfold edgeLaw; infer_instance

def checkEdges (t : Nat) : Bool := decide (edgeLaw t)
end Frozen16
