import Frozen16CellDifferentials
import Frozen16PhysicalProfile

namespace Frozen16
open Set
variable {M E : Type*} [PseudoMetricSpace M] [NormedAddCommGroup E] [NormedSpace ℝ E]
variable (γ : ℝ → M) (φ : E → M) {h : ℝ} (hh : 0 < h) {x : E}
include hh

theorem unselected_cell_fderiv (hφ : ContinuousAt φ x) (i : Fin faPairs) (a b : Fin faBins)
    (hb : CenteredCell (heightAt γ h i (φ x)) b) (ha : a ≠ b) :
    fderiv ℝ (fun y => (cellMap γ h i a (φ y)).re) x = 0 := by
  rw [cellMap_re_fderiv γ φ i a hh.le hφ]
  apply if_neg
  intro hz
  apply ha
  apply centered_unique_open hb
  change (a.val:ℝ) < _ / h + faMid ∧ _ / h + faMid < a.val+1
  obtain ⟨hl,hu⟩ := hz
  unfold levelLo at hl
  unfold levelHi at hu
  have h₁ := (lt_div_iff₀ hh).2 hl
  have h₂ := (div_lt_iff₀ hh).2 hu
  constructor <;> linarith

/-- On each selected strip the derivative of the second component is one
row of the weight matrix applied to the anchor covectors. -/
theorem selected_row_fderiv (hφ : ContinuousAt φ x) (c : Fin faPairs → Fin faBins)
    (hc : ∀ j, CenteredCell (heightAt γ h j (φ x)) (c j))
    (hD : ∀ j b, DifferentiableAt ℝ (fun y => (cellMap γ h j b (φ y)).re) x)
    (i : Fin faPairs) :
    fderiv ℝ (fun y => (cellMap γ h i (c i) (φ y)).im) x =
      (1/2048:ℝ) • ∑ j : Fin faPairs, (rawWeight i j (c i) (c j):ℝ) •
        fderiv ℝ (fun y => (cellMap γ h j (c j) (φ y)).re) x := by
  rw [cellMap_im_fderiv γ φ hh i (c i) hD]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_eq_single (c j)
  · intro b _ hb
    rw [unselected_cell_fderiv γ φ hh hφ j b (c j) (hc j) hb,smul_zero]
  · simp

set_option maxRecDepth 4096 in
/-- In chart directions v,w the sum of the absolute determinants over all anchors and bins
is exactly the sum of one absolute row determinant per anchor. -/
theorem chart_determinant_sum (hφ : ContinuousAt φ x) (c : Fin faPairs → Fin faBins)
    (hc : ∀ j, CenteredCell (heightAt γ h j (φ x)) (c j))
    (hD : ∀ j b, DifferentiableAt ℝ (fun y => (cellMap γ h j b (φ y)).re) x)
    (v w : E) :
    let A := fun (i : Fin faPairs) (a : Fin faBins) => fderiv ℝ (fun y => (cellMap γ h i a (φ y)).re) x
    let B := fun (i : Fin faPairs) (a : Fin faBins) => fderiv ℝ (fun y => (cellMap γ h i a (φ y)).im) x
    (∑ i : Fin faPairs, ∑ a : Fin faBins, |A i a v * B i a w - A i a w * B i a v|) =
      (1/2048:ℝ)*∑ i : Fin faPairs, |∑ j : Fin faPairs, (rawWeight i j (c i) (c j):ℝ)*
        (A i (c i) v * A j (c j) w - A i (c i) w * A j (c j) v)| := by
  intro A B
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_eq_single (c i)]
  · have hb : B i (c i) = (1/2048:ℝ) • ∑ j : Fin faPairs,
        (rawWeight i j (c i) (c j):ℝ) • A j (c j) :=
      selected_row_fderiv γ φ hh hφ c hc hD i
    rw [hb,← abs_of_nonneg (show (0:ℝ) ≤ 1/2048 by norm_num),← abs_mul]
    apply congrArg abs
    simp only [ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply,smul_eq_mul]
    simp only [← mul_assoc,Finset.mul_sum,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  · intro a _ ha
    have hzero : A i a = 0 := unselected_cell_fderiv γ φ hh hφ i a (c i) (hc i) ha
    simp [hzero]
  · simp

end Frozen16
