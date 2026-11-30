import Frozen16LocalizedStrip
import GromovFilling.Lemma54Area
import GromovFilling.Lemma54
open Bundle MeasureTheory Set GromovFilling
open scoped ENNReal Manifold NNReal
namespace Frozen16

local notation "I₂" => modelWithCornersEuclideanHalfSpace 2

theorem noRetraction_of_surface {S : Type*} [TopologicalSpace S] [T2Space S]
    [ConnectedSpace S] [CompactSpace S] [ChartedSpace (EuclideanHalfSpace 2) S]
    [IsManifold I₂ 0 S] (b : Set S) (eb : UnitAddCircle ≃ₜ b)
    (hb : b = (modelWithCornersEuclideanHalfSpace 2).boundary S) : NoBoundaryRetraction b := by
  let param (θ : UnitAddCircle) : S := eb θ
  have hr : range param=b := by
    ext x; constructor
    · rintro ⟨t,rfl⟩; exact (eb t).property
    · intro hx; exact ⟨eb.symm ⟨x,hx⟩,by simp [param]⟩
  have obstruction := hasOddBoundaryDegreeObstruction_of_compact_connected_surface_boundary S
    param (continuous_subtype_val.comp eb.continuous) (Subtype.val_injective.comp eb.injective)
    (hr.trans hb)
  rintro ⟨ret,hret,hfix⟩
  have bad : (eb.symm ∘ ret) ∘ param = id := by
    funext t; change eb.symm (ret ((eb t).val))=t
    rw [hfix (eb t),eb.symm_apply_apply]
  apply obstruction (eb.symm ∘ ret) (eb.symm.continuous.comp hret) 1
  · rw [bad]; exact hasCircleDegree_id
  · exact ⟨0,by norm_num⟩

local instance : Fact (Module.finrank ℝ (EuclideanSpace ℝ (Fin 2)) = 2) := ⟨by simp⟩

/-- Localized lower Jacobian bound on an arbitrary compact filling of either
orientability. Only the two indicated anchor distances are protected. -/
theorem riemannian_strip_jacobian {S : Type*} [MetricSpace S]
    [MeasurableSpace S] [BorelSpace S] [ConnectedSpace S] [CompactSpace S]
    [ChartedSpace (EuclideanHalfSpace 2) S] [IsManifold I₂ 1 S]
    [RiemannianBundle (fun x : S ↦ TangentSpace I₂ x)]
    [IsContinuousRiemannianBundle (EuclideanSpace ℝ (Fin 2)) (fun x : S ↦ TangentSpace I₂ x)]
    [IsRiemannianManifold I₂ S] (γ : ℝ → S)
    (eb : UnitAddCircle ≃ₜ range γ) (hbd : range γ=(modelWithCornersEuclideanHalfSpace 2).boundary S)
    (a R : ℝ) (hR : 0<R) (hper : Function.Periodic γ (4*R)) (hs : LipschitzWith 1 γ)
    (ha : dist (γ a) (γ (a+2*R))=2*R) (hb : dist (γ (a+R)) (γ (a+R+2*R))=2*R)
    (H : S → ℝ) (hH : Continuous H) (s : Set ℝ) (hsm : MeasurableSet s)
    (hsR : s ⊆ Ioo (-R) R)
    (G : S → ℂ) {K : ℝ≥0} (hG : LipschitzWith K G)
    (hloc : ∀ x, diamondX γ a R x ∈ s → G x=⟨diamondX γ a R x,H x⟩) :
    letI : Nonempty S := ⟨γ 0⟩
    letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
      nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
    (∫⁻ t in s, ENNReal.ofReal |H (upperArc γ a R t)-H (lowerArc γ a R t)|) ≤
    ∫⁻ x, ENNReal.ofReal (riemannianTwoJacobian I₂ G x) ∂riemannianSurfaceAreaMeasure I₂ := by
  letI : Nonempty S := ⟨γ 0⟩
  letI : Nonempty (ControlledInteriorAtlas I₂ S) :=
    nonempty_controlledInteriorAtlas I₂ Complex.orthonormalBasisOneI.repr
  letI : CompactSpace (range γ) := eb.compactSpace
  have h := localized_strip_area γ a R hR hper hs ha hb
    (noRetraction_of_surface (range γ) eb hbd) H hH s hsm hsR G hloc
  apply h.trans (complex_volume_le_lintegral_riemannianTwoJacobian I₂ G _ hG ?_)
  rw [hbd,(modelWithCornersEuclideanHalfSpace 2).compl_boundary]

end Frozen16

#print axioms Frozen16.riemannian_strip_jacobian
