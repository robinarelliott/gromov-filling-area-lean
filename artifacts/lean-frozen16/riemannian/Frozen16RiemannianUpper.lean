import Frozen16RiemannianRegular
import Frozen16FineWordBudget

namespace Frozen16
open Bundle MeasureTheory Set GromovFilling
open scoped Bundle Manifold NNReal ENNReal
attribute [local instance] normedAddCommGroupTangentSpaceVectorSpace
attribute [local instance] normedSpaceTangentSpaceVectorSpace

variable {E H M : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [TopologicalSpace H] (I : ModelWithCorners ℝ E H)
  [MetricSpace M] [MeasurableSpace M] [BorelSpace M]
  [ChartedSpace H M] [IsManifold I 1 M]
  [RiemannianBundle (fun x : M => TangentSpace I x)]
  [IsContinuousRiemannianBundle E (fun x : M => TangentSpace I x)]
  [IsRiemannianManifold I M] [Fact (Module.finrank ℝ E = 2)]

private theorem chart_differentiable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {x : M} (hx : I.IsInteriorPoint x) (f : M → V) (hf : MDifferentiableAt I 𝓘(ℝ,V) f x) :
    DifferentiableAt ℝ (fun t => f ((extChartAt I x).symm t)) (extChartAt I x x) := by
  exact hf.differentiableWithinAt_writtenInExtChartAt.differentiableAt (range_mem_nhds_isInteriorPoint hx)

private theorem intrinsic_apply_eq_chart {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {x : M} (hx : I.IsInteriorPoint x) (f : M → V) (hf : MDifferentiableAt I 𝓘(ℝ,V) f x)
    (v : TangentSpace I x) :
    NormedSpace.fromTangentSpace (f x) (mfderiv I 𝓘(ℝ,V) f x v) =
      fderiv ℝ (fun t => f ((extChartAt I x).symm t)) (extChartAt I x x) v := by
  unfold mfderiv
  rw [if_pos hf,fderivWithin_of_mem_nhds (range_mem_nhds_isInteriorPoint hx)]
  rfl

/-- The intrinsic Jacobian uses an orthonormal source basis and the usual
real and imaginary axes in the target complex plane. -/
private theorem jacobian_eq_chart_det {x : M} (hx : I.IsInteriorPoint x) (G : M → ℂ)
    (hG : MDifferentiableAt I 𝓘(ℝ,ℂ) G x) (e : OrthonormalBasis (Fin 2) ℝ (TangentSpace I x)) :
    let F := fun t => G ((extChartAt I x).symm t)
    let y := extChartAt I x x
    let R := fderiv ℝ (fun t => (F t).re) y
    let S := fderiv ℝ (fun t => (F t).im) y
    riemannianTwoJacobian I G x = |R (e 0)*S (e 1)-R (e 1)*S (e 0)| := by
  intro F y R S
  letI : Fact (Module.finrank ℝ (TangentSpace I x) = 2) := ⟨tangentSpace_finrank_eq_two I x⟩
  letI : Fact (Module.finrank ℝ ℂ = 2) := Complex.finrank_real_complex_fact
  have hF : DifferentiableAt ℝ F y := chart_differentiable I hx G hG
  have hr : R = Complex.reCLM.comp (fderiv ℝ F y) :=
    (Complex.reCLM.hasFDerivAt.comp y hF.hasFDerivAt).fderiv
  have hs : S = Complex.imCLM.comp (fderiv ℝ F y) :=
    (Complex.imCLM.hasFDerivAt.comp y hF.hasFDerivAt).fderiv
  unfold riemannianTwoJacobian
  rw [twoJacobian_eq_abs_areaForm e Complex.orientation,Complex.areaForm,hr,hs]
  simp only [ContinuousLinearMap.comp_apply,ContinuousLinearEquiv.coe_coe,
    intrinsic_apply_eq_chart I hx G hG,Complex.mul_im,Complex.conj_re,Complex.conj_im]
  congr 1
  change _ = (fderiv ℝ F y (e 0)).re*(fderiv ℝ F y (e 1)).im -
    (fderiv ℝ F y (e 1)).re*(fderiv ℝ F y (e 0)).im
  dsimp only [F,y]
  ring

theorem riemannian_pointwise_upper (budget : FineWordBudget) (γ : ℝ → M) {h : ℝ}
    (hh : 0 < h) (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ)
    {x : M} (hr : CellRegular I γ h x) :
    (∑ i : Fin faPairs, ∑ a : Fin faBins, riemannianTwoJacobian I (cellMap γ h i a) x) ≤
      2*(faBudgetTicks/2048:ℝ) := by
  classical
  let φ := (extChartAt I x).symm
  let y := extChartAt I x x
  have hφ : ContinuousAt (φ : E → M) y := continuousAt_extChartAt_symm x
  letI : Fact (Module.finrank ℝ (TangentSpace I x) = 2) := ⟨tangentSpace_finrank_eq_two I x⟩
  let e := canonicalOrthonormalBasisTwo (TangentSpace I x)
  obtain ⟨c,hc,hs,he₁,he₂⟩ := physical_fine_profile γ hh per lip x
  have hc' : ∀ j, CenteredCell (heightAt γ h j (φ y)) (c j) := by
    simpa only [φ,y,extChartAt_to_inv] using hc
  let A := fun (i : Fin faPairs) (a : Fin faBins) => fderiv ℝ (fun t => (cellMap γ h i a (φ t)).re) y
  let B := fun (i : Fin faPairs) (a : Fin faBins) => fderiv ℝ (fun t => (cellMap γ h i a (φ t)).im) y
  let X := fun j => A j (c j) (e 0)
  let Y := fun j => A j (c j) (e 1)
  have hD (j b) := chart_differentiable I hr.1 _ (hr.2 j b).2.1
  have hdisk (j) : (X j)^2+(Y j)^2 ≤ 1 := by
    have hd := regular_cell_disk I hr e j (c j)
    dsimp only [ContinuousLinearMap.comp_apply,ContinuousLinearEquiv.coe_coe] at hd
    simpa only [intrinsic_apply_eq_chart I hr.1 _ (hr.2 j (c j)).2.1] using hd
  have hdet (i a) : riemannianTwoJacobian I (cellMap γ h i a) x =
      |A i a (e 0)*B i a (e 1)-A i a (e 1)*B i a (e 0)| :=
    jacobian_eq_chart_det I hr.1 _ (hr.2 i a).1 e
  simp_rw [hdet]
  have heq := chart_determinant_sum γ (φ : E → M) hh hφ c hc' hD (e 0) (e 1)
  change (∑ i, ∑ a, |A i a (e 0)*B i a (e 1)-A i a (e 1)*B i a (e 0)|) =
      (1/2048:ℝ)*∑ i, |∑ j, (rawWeight i j (c i) (c j):ℝ)*(X i*Y j-Y i*X j)| at heq
  linarith only [heq,budget c hs he₁ he₂ X Y hdisk]

private theorem sum_lintegral_le {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (s : Finset ι) (f : ι → Ω → ℝ≥0∞) :
    (∑ i ∈ s, ∫⁻ x, f i x ∂μ) ≤ ∫⁻ x, ∑ i ∈ s, f i x ∂μ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact (add_le_add (le_refl _) ih).trans (le_lintegral_add _ _)

theorem riemannian_integral_upper [Nonempty (ControlledInteriorAtlas I M)]
    (budget : FineWordBudget) (γ : ℝ → M) {h : ℝ} (hh : 0 < h)
    (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ) :
    (∑ i : Fin faPairs, ∑ a : Fin faBins, ∫⁻ x,
      ENNReal.ofReal (riemannianTwoJacobian I (cellMap γ h i a) x) ∂riemannianSurfaceAreaMeasure I) ≤
      ENNReal.ofReal (2*(faBudgetTicks/2048:ℝ)) * (riemannianSurfaceAreaMeasure I (M := M)) univ := by
  let μ := riemannianSurfaceAreaMeasure I (M := M)
  let J (i : Fin faPairs) (a : Fin faBins) (x : M) := riemannianTwoJacobian I (cellMap γ h i a) x
  have hn (i a x) : 0 ≤ J i a x := riemannianTwoJacobian_nonneg I _ x
  calc
    _ ≤ ∑ i : Fin faPairs, ∫⁻ x, ∑ a : Fin faBins, ENNReal.ofReal (J i a x) ∂μ :=
      Finset.sum_le_sum fun i _ => sum_lintegral_le μ Finset.univ _
    _ ≤ ∫⁻ x, ∑ i : Fin faPairs, ∑ a : Fin faBins, ENNReal.ofReal (J i a x) ∂μ :=
      sum_lintegral_le μ Finset.univ _
    _ ≤ ∫⁻ _ : M, ENNReal.ofReal (2*(faBudgetTicks/2048:ℝ)) ∂μ := by
      apply lintegral_mono_ae
      filter_upwards [ae_cell_regular I γ h] with x hr
      have hbound := ENNReal.ofReal_le_ofReal (riemannian_pointwise_upper I budget γ hh per lip hr)
      change ENNReal.ofReal (∑ i, ∑ a, J i a x) ≤ _ at hbound
      rw [ENNReal.ofReal_sum_of_nonneg (fun i _ => Finset.sum_nonneg (fun a _ => hn i a x))] at hbound
      simpa only [ENNReal.ofReal_sum_of_nonneg (fun a _ => hn _ a x)] using hbound
    _ = _ := lintegral_const _

end Frozen16
