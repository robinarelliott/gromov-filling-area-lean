import Frozen16CellMaps
import Frozen16RiemannianStrip
open Bundle MeasureTheory Set GromovFilling
open scoped ENNReal Manifold NNReal BigOperators
namespace Frozen16

local notation "I₂" => modelWithCornersEuclideanHalfSpace 2
local instance : Fact (Module.finrank ℝ (EuclideanSpace ℝ (Fin 2)) = 2) := ⟨by simp⟩

/-- The lower (boundary) half of the area estimate, on a surface
of either orientability. The sum counts each pair of anchors twice. -/
theorem riemannian_boundary_lower {S : Type*} [MetricSpace S]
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
    ENNReal.ofReal (2*(faActionNum/faActionDen : ℝ)*Real.pi^2) ≤
      ∑ i : Fin faPairs, ∑ a : Fin faBins, ∫⁻ x, ENNReal.ofReal
        (riemannianTwoJacobian I₂ (cellMap γ halfStep i a) x) ∂riemannianSurfaceAreaMeasure I₂ := by
  letI : Nonempty S := ⟨γ 0⟩
  letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
    nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
  let h := halfStep
  have hh : 0<h := by dsimp [h,halfStep];positivity
  have hper : Function.Periodic γ (faPeriod*h) := by convert per using 1;dsimp [h,halfStep];ring
  have hp (i : Fin faPairs) : dist (γ (faStride*i.val*h)) (γ (faStride*i.val*h+faBins*h))=faBins*h := by
    rw [show faBins*h=Real.pi by dsimp [h,halfStep];ring,
      show faStride*(i.val:ℝ)*h=(i.val:ℝ)*(Real.pi/faPairs) by dsimp [h,halfStep];ring]
    exact prot i
  apply (absolute_boundary_lower γ hper lip hp).trans
  apply Finset.sum_le_sum;intro i _
  apply Finset.sum_le_sum;intro a _
  let l := levelLo a h
  let r := levelHi a h
  have hR : 0<faMid*h := by positivity
  have hdr : Ioo l r ⊆ Ioo (-(faMid*h)) (faMid*h) := by
    intro t ht
    have ha : (a.val:ℝ)≤faLastBin := by exact_mod_cast (show a.val≤faLastBin by have := a.isLt;omega)
    have hlo : -(faMid*h)≤l := by dsimp [l,levelLo];nlinarith [mul_nonneg (Nat.cast_nonneg (α:=ℝ) a.val) hh.le]
    have hhi : r≤faMid*h := by dsimp [r,levelHi];nlinarith [mul_nonneg (sub_nonneg.mpr ha) hh.le]
    exact ⟨hlo.trans_lt ht.1,ht.2.trans_le hhi⟩
  obtain ⟨_,hK⟩:=fiberPotential_lipschitz γ h i a
  obtain ⟨_,hg⟩:=cellMap_lipschitz γ h i a
  have he := riemannian_strip_jacobian γ eb hbd (faStride*i.val*h) (faMid*h) hR
    (by convert hper using 1;ring) lip
    (by simpa [show 2*(faMid*h)=faBins*h by ring] using hp i)
    (by simpa [show 2*(faMid*h)=faBins*h by ring] using quarter_protected γ h hper hp i)
    (fiberPotential γ h i a) hK.continuous (Ioo l r) measurableSet_Ioo hdr (cellMap γ h i a) hg
    (by intro x hx
        change l < diamondX γ (faStride*i.val*h) (faMid*h) x ∧ diamondX γ (faStride*i.val*h) (faMid*h) x < r at hx
        dsimp [diamondX] at hx ⊢
        rw [show 2*(faMid*h)=faBins*h by ring] at hx ⊢
        unfold cellMap; congr 1
        rw [min_eq_right hx.2.le,max_eq_right hx.1.le])
  convert he using 1
  apply setLIntegral_congr_fun measurableSet_Ioo
  intro t _
  unfold boundaryGap upperArc lowerArc
  rw [show (faStride*(i.val:ℝ)+faMid)*halfStep=faStride*i.val*h+faMid*h by dsimp [h];ring,
      show (faStride*(i.val:ℝ)+faThreeQuarters)*halfStep=faStride*i.val*h+3*(faMid*h) by dsimp [h];ring]

#print axioms riemannian_boundary_lower
end Frozen16
