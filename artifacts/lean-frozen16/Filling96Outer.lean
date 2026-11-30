import FillingDirectNorm
import Frozen16FineWordBudget

open scoped BigOperators
namespace Frozen16.Certificate96
open Certificate

/-- A word starting at zero has one flat step on its way to 95.
The parameter t is the index just before that step, including the closing step. -/
def outerWord (t i : Fin 96) : Fin 96 :=
  ⟨if t.val < i.val then i.val-1 else i.val, by split <;> omega⟩

def wordWeight (c : Fin 96 → Fin 96) (i j : Fin 96) := rawWeight i j (c i) (c j)

def wordBound (c : Fin 96 → Fin 96) : Prop :=
  ∀ x y, inDisks x y → signed (fun i j => (wordWeight c i j : ℝ)) x y ≤ faBudgetTicks

def diagonalCheck (t : Fin 96) (d : Array ℤ) : Bool :=
  d.size == 96 && directCheck (wordWeight (outerWord t)) (fun i => d[i.val]!) faBudgetTicks

theorem diagonalCheck_sound {t : Fin 96} {d : Array ℤ} (h : diagonalCheck t d = true) :
    wordBound (outerWord t) := by
  simp only [diagonalCheck, Bool.and_eq_true] at h
  intro x y hv
  simpa only [Int.cast_ofNat] using directCheck_sound h.2 x y hv

theorem root_zero_shape (c : Fin 96 → Fin 96) (root : (c 0).val = 0)
    (step : ∀ i j : Fin 96, j.val = i.val+1 → (c j).val ≤ (c i).val+1)
    (close : 95 ≤ (c 95).val+1) : ∃ t, c = outerWord t := by
  let f (k : ℕ) := if hk : k < 96 then (c ⟨k,hk⟩).val else 95
  have zero : f 0 = 0 := root
  have adj (k : ℕ) (hk : k < 96) : f (k+1) ≤ f k + 1 := by
    by_cases h : k+1 < 96
    · simpa only [f,dif_pos h,dif_pos hk] using step ⟨k,hk⟩ ⟨k+1,h⟩ rfl
    · have he : k = 95 := by omega
      subst k; exact close
  have walk (i j : ℕ) (hij : i ≤ j) (hj : j ≤ 96) : f j ≤ f i+(j-i) := by
    induction j, hij using Nat.le_induction with
    | base => simp
    | succ j hij ih =>
      have ha := adj j (by omega)
      have hb := ih (by omega)
      omega
  have first : ∃ k, f k < k := ⟨96, by change 95 < 96; decide⟩
  let k := Nat.find first
  have drop : f k < k := Nat.find_spec first
  have early : k ≤ 96 := Nat.find_min' first (show f 96 < 96 by change 95 < 96; decide)
  have hk : 0 < k := by omega
  refine ⟨⟨k-1, by omega⟩, ?_⟩
  funext i
  apply Fin.ext
  have hi := i.isLt
  have fi : f i.val = (c i).val := by simp [f,hi]
  rw [← fi]; unfold outerWord
  change f i.val = (if k-1 < i.val then i.val-1 else i.val)
  have upper := walk 0 i.val (by omega) (by omega)
  have lower := walk i.val 96 (by omega) (by omega)
  have last : f 96 = 95 := rfl
  split_ifs with h
  · have mid := walk k i.val (by omega) (by omega)
    omega
  · have before := Nat.find_min first (show i.val < k by omega)
    omega

end Frozen16.Certificate96
