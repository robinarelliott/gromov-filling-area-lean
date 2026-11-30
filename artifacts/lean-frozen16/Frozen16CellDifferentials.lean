import Frozen16CellMaps
import Mathlib.Analysis.Calculus.LocalExtr.Basic

namespace Frozen16
open Set Filter
open scoped Topology
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- At a threshold the clipped function attains a global extremum.
This identity uses Lean's total derivative; a derivative witness at a
threshold additionally requires differentiability of the clipped function. -/
theorem clamp_fderiv {f : E → ℝ} {x : E} (hf : ContinuousAt f x)
    {l u : ℝ} (hlu : l ≤ u) :
    fderiv ℝ (fun y => max l (min u (f y))) x =
      if f x ∈ Ioo l u then fderiv ℝ f x else 0 := by
  by_cases hin : f x ∈ Ioo l u
  · rw [if_pos hin]
    apply Filter.EventuallyEq.fderiv_eq
    filter_upwards [continuousAt_const.eventually_lt hf hin.1,
      hf.eventually_lt continuousAt_const hin.2] with y h₁ h₂
    simp [min_eq_right h₂.le, max_eq_right h₁.le]
  · rw [if_neg hin]
    by_cases h : f x ≤ l
    · apply IsLocalMin.fderiv_eq_zero
      apply Filter.Eventually.of_forall
      intro y
      change max l (min u (f x)) ≤ max l (min u (f y))
      rw [max_eq_left ((min_le_right _ _).trans h)]
      exact le_max_left _ _
    · have hu : u ≤ f x := le_of_not_gt (fun h' => hin ⟨lt_of_not_ge h,h'⟩)
      apply IsLocalMax.fderiv_eq_zero
      apply Filter.Eventually.of_forall
      intro y
      change max l (min u (f y)) ≤ max l (min u (f x))
      rw [min_eq_left hu,max_eq_right hlu]
      exact max_le hlu (min_le_left _ _)

variable {M : Type*} [PseudoMetricSpace M]

/-- In any chart the real component contributes only inside the open strip. -/
theorem cellMap_re_fderiv (γ : ℝ → M) (φ : E → M) (i : Fin faPairs) (a : Fin faBins)
    {h : ℝ} (hh : 0 ≤ h) {x : E} (hφ : ContinuousAt φ x) :
    let f := fun y => anchorCoordinate (γ (faStride*i.val*h)) (γ (faStride*i.val*h+faBins*h)) (φ y)
    fderiv ℝ (fun y => (cellMap γ h i a (φ y)).re) x =
      if f x ∈ Ioo (levelLo a h) (levelHi a h) then fderiv ℝ f x else 0 := by
  dsimp only
  apply clamp_fderiv ((anchorCoordinate_lipschitz _ _).continuous.continuousAt.comp hφ)
  unfold levelLo levelHi
  apply mul_le_mul_of_nonneg_right _ hh
  linarith

/-- The pulse in physical length units is the real component of its own
cell map, translated to start at zero. -/
theorem physical_pulse (γ : ℝ → M) {h : ℝ} (hh : 0 < h) (j : Fin faPairs) (b : Fin faBins) (x : M) :
    h*pulse b (heightAt γ h j x) = (cellMap γ h j b x).re - levelLo b h := by
  let z := anchorCoordinate (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h)) x
  change h * max 0 (min 1 (z/h+faMid-b.val)) =
    max (((b.val:ℝ)-faMid)*h) (min (((b.val:ℝ)-faMid+1)*h) z) - ((b.val:ℝ)-faMid)*h
  have H : z/h*h=z := div_mul_cancel₀ _ hh.ne'
  have he : h*(z/h+faMid-(b.val:ℝ)) = z-((b.val:ℝ)-faMid)*h := by
    calc _ = z/h*h-((b.val:ℝ)-faMid)*h := by ring
         _ = _ := by rw [H]
  by_cases hlo : z/h+faMid-(b.val:ℝ) ≤ 0
  · have hl : z ≤ ((b.val:ℝ)-faMid)*h := by
      have := mul_nonpos_of_nonneg_of_nonpos hh.le hlo; linarith
    rw [max_eq_left ((min_le_right _ _).trans hlo),max_eq_left ((min_le_right _ _).trans hl)]
    ring
  · by_cases hhi : 1 ≤ z/h+faMid-(b.val:ℝ)
    · have hu : ((b.val:ℝ)-faMid+1)*h ≤ z := by
        have := mul_le_mul_of_nonneg_left hhi hh.le; nlinarith only [this,he]
      rw [min_eq_left hhi,max_eq_right zero_le_one,min_eq_left hu,
        max_eq_right (mul_le_mul_of_nonneg_right (by linarith) hh.le)]
      ring
    · have hl : ((b.val:ℝ)-faMid)*h ≤ z := by
        have := mul_nonneg hh.le (le_of_not_ge hlo); linarith
      have hu : z ≤ ((b.val:ℝ)-faMid+1)*h := by
        have := mul_le_mul_of_nonneg_left (le_of_not_ge hhi) hh.le
        nlinarith only [this,he]
      rw [min_eq_right (le_of_not_ge hhi),max_eq_right (le_of_not_ge hlo),
        min_eq_right hu,max_eq_right hl]
      exact he

/-- The imaginary coordinate is exactly a weighted row of the real
coordinates, translated by fixed strip endpoints. -/
theorem cellMap_im_row (γ : ℝ → M) {h : ℝ} (hh : 0 < h) (i : Fin faPairs) (a : Fin faBins) (x : M) :
    (cellMap γ h i a x).im = (1/2048:ℝ)*∑ j : Fin faPairs, ∑ b : Fin faBins,
      (rawWeight i j a b:ℝ)*((cellMap γ h j b x).re-levelLo b h) := by
  change h/2048 * ∑ j : Fin faPairs, ∑ b : Fin faBins, _ = _
  rw [show h/2048 = (1/2048:ℝ)*h by ring,mul_assoc]
  congr 1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl; intro j _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl; intro b _
  rw [← physical_pulse γ hh j b x]
  ring

/-- In any chart the same weight table acts on the derivatives. Only
differentiability of the real components is needed here. -/
theorem cellMap_im_fderiv (γ : ℝ → M) (φ : E → M) {h : ℝ} (hh : 0 < h)
    (i : Fin faPairs) (a : Fin faBins) {x : E} (hD : ∀ j b,
      DifferentiableAt ℝ (fun y => (cellMap γ h j b (φ y)).re) x) :
    fderiv ℝ (fun y => (cellMap γ h i a (φ y)).im) x =
      (1/2048:ℝ) • ∑ j : Fin faPairs, ∑ b : Fin faBins,
        (rawWeight i j a b:ℝ) • fderiv ℝ (fun y => (cellMap γ h j b (φ y)).re) x := by
  simp_rw [cellMap_im_row γ hh]
  apply HasFDerivAt.fderiv
  apply HasFDerivAt.const_mul
  apply HasFDerivAt.fun_sum
  intro j _
  apply HasFDerivAt.fun_sum
  intro b _
  apply HasFDerivAt.const_mul
  exact (hD j b).hasFDerivAt.sub_const _

end Frozen16
