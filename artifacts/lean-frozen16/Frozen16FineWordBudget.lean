import FillingSignedRows
import Frozen16PhysicalProfile

namespace Frozen16

/-- The remaining numerical statement uses only legal words and disk
vectors. The budget is twice the signed budget since both row directions
occur in the sum. -/
def FineWordBudget : Prop := ∀ c : Fin faPairs → Fin faBins,
  (∀ i j : Fin faPairs, j.val = i.val+1 →
    (c i).val ≤ (c j).val+faStride ∧ (c j).val ≤ (c i).val+faStride) →
  (c faLastPair).val ≤ (reflectBin (c 0)).val+faStride →
  (reflectBin (c 0)).val ≤ (c faLastPair).val+faStride →
  ∀ X Y : Fin faPairs → ℝ, (∀ j, (X j)^2+(Y j)^2 ≤ 1) →
    (∑ i : Fin faPairs, |∑ j : Fin faPairs, (rawWeight i j (c i) (c j):ℝ)*
      (X i*Y j-Y i*X j)|) ≤ 2*faBudgetTicks

/-- The finite signed norm obligation in integer weight units. -/
def SignedWordBudget : Prop := ∀ (c : Fin faPairs → Fin faBins),
      (∀ i j : Fin faPairs, j.val=i.val+1 →
        (c i).val ≤ (c j).val+faStride ∧ (c j).val ≤ (c i).val+faStride) →
      (c faLastPair).val ≤ (reflectBin (c 0)).val+faStride →
      (reflectBin (c 0)).val ≤ (c faLastPair).val+faStride →
      ∀ X Y, Certificate.inDisks X Y →
        Certificate.signed (fun i j => (rawWeight i j (c i) (c j):ℝ)) X Y ≤ faBudgetTicks

/-- It suffices to establish the signed energy estimate in the original
word order. This connects the numerical certificate's normalization to
the absolute row budget used by the surface theorem. -/
theorem fine_word_budget_of_signed
    (h : SignedWordBudget) : FineWordBudget := by
  intro c hs he₁ he₂ X Y hd
  let W (i j : Fin faPairs) : ℝ := rawWeight i j (c i) (c j)
  have skew (i j) : W j i = -W i j := by
    rcases lt_trichotomy i j with hl|rfl|hl
    · simp [W,rawWeight,hl,not_lt_of_ge hl.le]
    · simp [W,rawWeight]
    · simp [W,rawWeight,hl,not_lt_of_ge hl.le]
  have hr := Certificate.absolute_rows skew (h c hs he₁ he₂) X Y hd
  change (∑ i, |Certificate.rowDet W X Y i|) ≤ 2*faBudgetTicks
  linarith

end Frozen16
