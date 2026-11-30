import Frozen16LegacyWeights
import Frozen16FineWordBudget
namespace Frozen16

/-- Local steps of a finite word add along an interval. -/
private theorem interval_steps (f : ℕ → ℕ) {n s : ℕ}
    (step : ∀ k < n, f k ≤ f (k+1)+s ∧ f (k+1) ≤ f k+s)
    {i j : ℕ} (hij : i ≤ j) (hj : j ≤ n) :
    f i ≤ f j+s*(j-i) ∧ f j ≤ f i+s*(j-i) := by
  induction j, hij using Nat.le_induction with
  | base => simp
  | succ j hij ih =>
    obtain ⟨hl,hu⟩ := ih (by omega)
    obtain ⟨hs,ht⟩ := step j (by omega)
    rw [show j+1-i=(j-i)+1 by omega,Nat.mul_add,Nat.mul_one]
    omega

/-- The four distance inequalities place the center of a cell inside
the closed two-coordinate diamond. The clipped cell has positive area. -/
private theorem positive_cell {d a b : ℕ} (hd : 0<d) (he : d<24) (ha : a<48) (hb : b<48)
    (hl : a ≤ b+2*d) (hu : b ≤ a+2*d) (hs : 2*d ≤ a+b+1) (ht : a+b+1+2*d ≤ 96) :
    0 < cellArea d a b := by
  unfold cellArea corner
  simp only [Bool.and_eq_true,decide_eq_true_eq]
  split_ifs <;> omega

/-- Every pair of labels of a legal word selects an occupied cell, so
the certificate's changes of grid apply to every such matrix entry. -/
theorem legal_pair_occupied (c : Fin 24 → Fin 48)
    (hs : ∀ i j : Fin 24, j.val = i.val+1 →
      (c i).val ≤ (c j).val+2 ∧ (c j).val ≤ (c i).val+2)
    (he₁ : (c 23).val ≤ (reflectBin (c 0)).val+2)
    (he₂ : (reflectBin (c 0)).val ≤ (c 23).val+2)
    (i j : Fin 24) (hij : i < j) : 0 < cellArea (j.val-i.val) (c i).val (c j).val := by
  let f (k : ℕ) := if hk : k<24 then (c ⟨k,hk⟩).val else (reflectBin (c 0)).val
  have step (k : ℕ) (hk : k<24) : f k ≤ f (k+1)+2 ∧ f (k+1) ≤ f k+2 := by
    by_cases h : k+1<24
    · simpa [f,hk,h] using hs ⟨k,hk⟩ ⟨k+1,h⟩ rfl
    · have he : k=23 := by omega
      subst k
      exact ⟨he₁,he₂⟩
  have h₁ := interval_steps f step (i := i.val) (j := j.val) (Fin.le_iff_val_le_val.mp hij.le) (by omega)
  have h₂ := interval_steps f step (i := 0) (j := i.val) (by omega) (by omega)
  have h₃ := interval_steps f step (i := j.val) (j := 24) (by omega) (by omega)
  simp [f,i.isLt,j.isLt,reflectBin] at h₁ h₂ h₃
  have hi := (c i).isLt
  have hj := (c j).isLt
  have hz := (c 0).isLt
  have hlt : i.val < j.val := hij
  apply positive_cell <;> omega

end Frozen16
