import Frozen16RiemannianUpper
import Frozen16RiemannianBoundary
open Bundle MeasureTheory Set GromovFilling
open scoped ENNReal Manifold NNReal BigOperators
namespace Frozen16

local notation "I₂" => modelWithCornersEuclideanHalfSpace 2
local instance : Fact (Module.finrank ℝ (EuclideanSpace ℝ (Fin 2)) = 2) := ⟨by simp⟩

/-- The surface estimate follows from the finite word budget.
The remaining hypothesis is independent of the surface. -/
theorem riemannian_area_of_fine_word_budget (budget : FineWordBudget) {S : Type*} [MetricSpace S]
    [MeasurableSpace S] [BorelSpace S] [ConnectedSpace S] [CompactSpace S]
    [ChartedSpace (EuclideanHalfSpace 2) S] [IsManifold I₂ 1 S]
    [RiemannianBundle (fun x : S ↦ TangentSpace I₂ x)]
    [IsContinuousRiemannianBundle (EuclideanSpace ℝ (Fin 2)) (fun x : S ↦ TangentSpace I₂ x)]
    [IsRiemannianManifold I₂ S] (γ : ℝ → S)
    (eb : UnitAddCircle ≃ₜ range γ) (hbd : range γ=(I₂).boundary S)
    (per : Function.Periodic γ (2*Real.pi)) (lip : LipschitzWith 1 γ)
    (prot : ∀ i : Fin faPairs, dist (γ (i.val*(Real.pi/faPairs))) (γ (i.val*(Real.pi/faPairs)+Real.pi))=Real.pi) :
    letI : Nonempty S := ⟨γ 0⟩
    letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
      nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
    ENNReal.ofReal ((faRatioNum/faRatioDen:ℝ)*Real.pi^2) ≤
      (riemannianSurfaceAreaMeasure I₂ (M := S)) univ := by
  letI : Nonempty S := ⟨γ 0⟩
  letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
    nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
  have hper : Function.Periodic γ (faPeriod*halfStep) := by
    convert per using 1;unfold halfStep;ring
  have hh : 0 < halfStep := by unfold halfStep;positivity
  have both := (riemannian_boundary_lower γ eb hbd per lip prot).trans
    (riemannian_integral_upper I₂ budget γ hh hper lip)
  have pos : (0:ℝ) < 2*(faBudgetTicks/2048:ℝ) := by norm_num
  apply (ENNReal.mul_le_mul_iff_right (ENNReal.ofReal_ne_zero_iff.mpr pos) ENNReal.ofReal_ne_top).mp
  rw [← ENNReal.ofReal_mul pos.le]
  convert both using 2; ring

/-- Area from the signed norm certificate for this table. -/
theorem filling_area_of_signed_certificate (budget : SignedWordBudget) {S : Type*} [MetricSpace S]
    [MeasurableSpace S] [BorelSpace S] [ConnectedSpace S] [CompactSpace S]
    [ChartedSpace (EuclideanHalfSpace 2) S] [IsManifold I₂ 1 S]
    [RiemannianBundle (fun x : S ↦ TangentSpace I₂ x)]
    [IsContinuousRiemannianBundle (EuclideanSpace ℝ (Fin 2)) (fun x : S ↦ TangentSpace I₂ x)]
    [IsRiemannianManifold I₂ S] (γ : ℝ → S)
    (eb : UnitAddCircle ≃ₜ range γ) (hbd : range γ=(I₂).boundary S)
    (per : Function.Periodic γ (2*Real.pi)) (lip : LipschitzWith 1 γ)
    (prot : ∀ i : Fin faPairs, dist (γ (i.val*(Real.pi/faPairs))) (γ (i.val*(Real.pi/faPairs)+Real.pi))=Real.pi) :
    letI : Nonempty S := ⟨γ 0⟩
    letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
      nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
    ENNReal.ofReal ((faRatioNum/faRatioDen:ℝ)*Real.pi^2) ≤
      (riemannianSurfaceAreaMeasure I₂ (M := S)) univ :=
  riemannian_area_of_fine_word_budget (fine_word_budget_of_signed budget) γ eb hbd per lip prot

end Frozen16
#print axioms Frozen16.riemannian_area_of_fine_word_budget

run_cmd do
  let deps ← Lean.collectAxioms ``Frozen16.filling_area_of_signed_certificate
  if deps.contains ``sorryAx then throwError "The shared surface proof uses an admitted proof."
