import Filling96Parity

open scoped BigOperators
namespace Frozen16.Certificate96

/-- Each row stores its actual labels and its proposed nonnegative diagonal. -/
structure ProfileWitness where
  labels : Array ℕ
  diagonal : Array ℤ

def readProfiles (text : String) : List ProfileWitness := Id.run do
  let lines := (text.splitOn "\n").filter (!·.isEmpty)
  let rows := lines.mapM fun line => do
    let [left,right] := line.splitOn "|" | none
    return ProfileWitness.mk (← (left.splitOn " ").mapM String.toNat?).toArray
      (← (right.splitOn " ").mapM String.toInt?).toArray
  return rows.getD []

def ProfileWitness.word (p : ProfileWitness) (n : ℕ) [NeZero n] (i : Fin n) : Fin n :=
  ⟨p.labels[i.val]! % n, Nat.mod_lt _ (NeZero.pos n)⟩

def validProfile (p : ProfileWitness) (n : ℕ) :=
  p.labels.size == n && p.diagonal.size == n && p.labels.all (· < n)

def directWitness (p : ProfileWitness) :=
  validProfile p 96 && Certificate.directCheck (wordWeight (p.word 96)) (fun i => p.diagonal[i.val]!) faBudgetTicks

theorem directWitness_sound {p : ProfileWitness} (h : directWitness p = true) : wordBound (p.word 96) := by
  simp only [directWitness,Bool.and_eq_true] at h
  intro x y hd
  simpa only [Int.cast_ofNat] using Certificate.directCheck_sound h.2 x y hd

def halfWeight (table : Array ℤ) (c : Fin 48 → Fin 48) (i j : Fin 48) :=
  if i < j then table[((j.val-i.val)*48+(c i).val)*48+(c j).val]!
  else if j < i then -table[((i.val-j.val)*48+(c j).val)*48+(c i).val]! else 0

def halfCharge (q : Array ℤ) (c : Fin 48 → Fin 48) (i j : Fin 48) : ℤ :=
  let a := min (c i).val (47-(c i).val)
  let b := min (c j).val (47-(c j).val)
  if a < 3 && b < 3 then q[(((i.val-j.val)+(j.val-i.val))*3+a)*3+b]! else 0

def halfWitness (table q : Array ℤ) (p : ProfileWitness) :=
  validProfile p 48 && Certificate.chargedCheck (halfWeight table (p.word 48))
    (halfCharge q (p.word 48)) (fun i => p.diagonal[i.val]!) faBudgetTicks

theorem halfWitness_sound {table q : Array ℤ} {p : ProfileWitness} (h : halfWitness table q p = true) :
    halfBudget (fun i j => (halfWeight table (p.word 48) i j : ℝ))
      (fun i j => (halfCharge q (p.word 48) i j : ℝ)) := by
  simp only [halfWitness,Bool.and_eq_true] at h
  intro x y hd
  simpa only [Int.cast_ofNat] using Certificate.chargedCheck_sound h.2 x y hd

end Frozen16.Certificate96
