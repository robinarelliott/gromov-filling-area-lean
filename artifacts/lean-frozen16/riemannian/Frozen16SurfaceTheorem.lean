import Frozen16RiemannianArea
import Frozen16AllWords
open Bundle MeasureTheory Set GromovFilling
open scoped ENNReal Manifold NNReal BigOperators
namespace Frozen16

local notation "I₂" => modelWithCornersEuclideanHalfSpace 2
local instance : Fact (Module.finrank ℝ (EuclideanSpace ℝ (Fin 2)) = 2) := ⟨by simp⟩

/-- The twenty-four protected antipodal distances imply the filling-area bound
for a compact Riemannian surface of either orientability. -/
theorem filling_area_24 {S : Type*} [MetricSpace S]
    [MeasurableSpace S] [BorelSpace S] [ConnectedSpace S] [CompactSpace S]
    [ChartedSpace (EuclideanHalfSpace 2) S] [IsManifold I₂ 1 S]
    [RiemannianBundle (fun x : S ↦ TangentSpace I₂ x)]
    [IsContinuousRiemannianBundle (EuclideanSpace ℝ (Fin 2)) (fun x : S ↦ TangentSpace I₂ x)]
    [IsRiemannianManifold I₂ S] (γ : ℝ → S)
    (eb : UnitAddCircle ≃ₜ range γ) (hbd : range γ=(I₂).boundary S)
    (per : Function.Periodic γ (2*Real.pi)) (lip : LipschitzWith 1 γ)
    (prot : ∀ i : Fin 24, dist (γ (i.val*(Real.pi/24))) (γ (i.val*(Real.pi/24)+Real.pi))=Real.pi) :
    letI : Nonempty S := ⟨γ 0⟩
    letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
      nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
    ENNReal.ofReal ((587145653/955302768:ℝ)*Real.pi^2) ≤
      (riemannianSurfaceAreaMeasure I₂ (M := S)) univ :=
  filling_area_of_signed_certificate signed_word_budget_24 γ eb hbd per lip prot

end Frozen16
#print axioms Frozen16.filling_area_24

run_cmd do
  let dependencies ← Lean.collectAxioms ``Frozen16.filling_area_24
  if dependencies.contains ``sorryAx then
    throwError "The surface theorem depends on an admitted proof."
