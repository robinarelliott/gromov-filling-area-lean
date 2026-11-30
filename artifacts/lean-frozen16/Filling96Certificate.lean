import Generated96Outer
import Generated96Kernel
import Filling96Parity
import Frozen16RiemannianArea

namespace Frozen16.Certificate96

/-- The remaining replay can use either a direct diagonal or the two parity budgets.
The first and last bins were checked separately in endpoint_norm. -/
def InteriorCertificate : Prop := ∀ c : Fin 96 → Fin 96, Legal96 c →
      (∀ i, (c i).val ≠ 0 ∧ (c i).val ≠ 95) →
      let W := sortedWeight c
      let K := selectedKernel allowance96 coupling96 c
      wordBound c ∨ (crossBlock W = crossBlock K ∧
        halfBudget (evenBlock W) (evenBlock K) ∧ halfBudget (oddBlock W) (oddBlock K))

theorem signed_budget_from_interior (interior : InteriorCertificate) :
    SignedWordBudget := by
  intro c step last first
  have legal : Legal96 c := ⟨step,last,first⟩
  by_cases touch : ∃ i, (c i).val = 0 ∨ (c i).val = 95
  · exact endpoint_norm c legal touch
  · have away (i) : (c i).val ≠ 0 ∧ (c i).val ≠ 95 :=
      ⟨fun h => touch ⟨i,Or.inl h⟩, fun h => touch ⟨i,Or.inr h⟩⟩
    obtain direct | ⟨cross,even,odd⟩ := interior c legal away
    · exact direct
    · exact parity_word_norm checkedKernel c cross even odd

open Bundle MeasureTheory Set GromovFilling
open scoped ENNReal Manifold NNReal BigOperators


local notation "I₂" => modelWithCornersEuclideanHalfSpace 2
local instance : Fact (Module.finrank ℝ (EuclideanSpace ℝ (Fin 2)) = 2) := ⟨by simp⟩

/-- The 96-pair surface result with the outstanding interior condition explicit. -/
theorem filling_area_96_of_interior (h : InteriorCertificate) {S : Type*} [MetricSpace S]
    [MeasurableSpace S] [BorelSpace S] [ConnectedSpace S] [CompactSpace S]
    [ChartedSpace (EuclideanHalfSpace 2) S] [IsManifold I₂ 1 S]
    [RiemannianBundle (fun x : S ↦ TangentSpace I₂ x)]
    [IsContinuousRiemannianBundle (EuclideanSpace ℝ (Fin 2)) (fun x : S ↦ TangentSpace I₂ x)]
    [IsRiemannianManifold I₂ S] (γ : ℝ → S)
    (eb : UnitAddCircle ≃ₜ range γ) (hbd : range γ=(I₂).boundary S)
    (per : Function.Periodic γ (2*Real.pi)) (lip : LipschitzWith 1 γ)
    (prot : ∀ i : Fin 96, dist (γ (i.val*(Real.pi/96))) (γ (i.val*(Real.pi/96)+Real.pi))=Real.pi) :
    letI : Nonempty S := ⟨γ 0⟩
    letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
      nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
    ENNReal.ofReal ((2395288871/3855931392:ℝ)*Real.pi^2) ≤
      (riemannianSurfaceAreaMeasure I₂ (M := S)) univ :=
  filling_area_of_signed_certificate (signed_budget_from_interior h) γ eb hbd per lip prot

end Frozen16.Certificate96
#print axioms Frozen16.Certificate96.signed_budget_from_interior
run_cmd do
  let deps ← Lean.collectAxioms ``Frozen16.Certificate96.filling_area_96_of_interior
  if deps.contains ``sorryAx then throwError "The 96-pair certificate reduction uses an admitted proof."

