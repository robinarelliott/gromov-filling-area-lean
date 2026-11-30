import Frozen16ChartRows
import GromovFilling.RiemannianFiniteResonantAE
import GromovFilling.RiemannianLipschitzDerivative
import Mathlib.Analysis.InnerProductSpace.Dual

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
  [IsRiemannianManifold I M]

/-- Common regularity for the finitely many complex maps and the
intrinsic unit norm bound for every real component. -/
def CellRegular (γ : ℝ → M) (h : ℝ) (x : M) : Prop :=
  I.IsInteriorPoint x ∧ ∀ (j : Fin faPairs) (b : Fin faBins),
    MDifferentiableAt I 𝓘(ℝ, ℂ) (cellMap γ h j b) x ∧
    MDifferentiableAt I 𝓘(ℝ, ℝ) (fun y => (cellMap γ h j b y).re) x ∧
    ‖mfderiv I 𝓘(ℝ, ℝ) (fun y => (cellMap γ h j b y).re) x‖ ≤ 1

theorem ae_cell_regular_piece (A : ControlledInteriorAtlas I M) (γ : ℝ → M)
    (h : ℝ) (k : ℕ) : ∀ᵐ z ∂volume.restrict (A.piece I k),
    CellRegular I γ h (A.parametrization k z) := by
  have hall : ∀ᵐ z ∂volume.restrict (A.piece I k), ∀ (j : Fin faPairs) (b : Fin faBins),
      MDifferentiableAt I 𝓘(ℝ, ℂ) (cellMap γ h j b) (A.parametrization k z) := by
    rw [ae_all_iff]; intro j; rw [ae_all_iff]; intro b
    obtain ⟨K,hK⟩ := cellMap_lipschitz γ h j b
    exact A.ae_mdifferentiableAt_of_lipschitzWith I _ hK k
  filter_upwards [hall,ae_restrict_mem (A.measurableSet_piece I k)] with z hz hm
  have hi := A.image_subset_interior k ⟨z,A.piece_subset_domain I k hm,rfl⟩
  refine ⟨hi,?_⟩
  intro j b
  have hr : MDifferentiableAt I 𝓘(ℝ, ℝ) (fun y => (cellMap γ h j b y).re)
      (A.parametrization k z) :=
    Complex.reCLM.mdifferentiableAt.comp _ (hz j b)
  have hL : LipschitzWith 1 (fun y => (cellMap γ h j b y).re) :=
    ((anchorCoordinate_lipschitz _ _).const_min (levelHi b h)).const_max (levelLo b h)
  exact ⟨hz j b,hr,norm_mfderiv_real_le_of_lipschitzWith I hL _ hi hr⟩

private theorem covector_disk {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (e : OrthonormalBasis (Fin 2) ℝ V) (L : V →L[ℝ] ℝ) (hL : ‖L‖ ≤ 1) :
    (L (e 0))^2+(L (e 1))^2 ≤ 1 := by
  letI : FiniteDimensional ℝ V := e.toBasis.finiteDimensional_of_finite
  letI := FiniteDimensional.complete ℝ V
  have h := e.sum_sq_inner_left ((InnerProductSpace.toDual ℝ V).symm L)
  rw [Fin.sum_univ_two] at h
  simp only [InnerProductSpace.toDual_symm_apply,LinearIsometryEquiv.norm_map] at h
  nlinarith only [h,hL,norm_nonneg L]

theorem regular_cell_disk {γ : ℝ → M} {h : ℝ} {x : M} (hr : CellRegular I γ h x)
    (e : OrthonormalBasis (Fin 2) ℝ (TangentSpace I x)) (j : Fin faPairs) (b : Fin faBins) :
    let f := fun y => (cellMap γ h j b y).re
    let L := (NormedSpace.fromTangentSpace (f x)).toContinuousLinearMap.comp
      (mfderiv I 𝓘(ℝ, ℝ) f x)
    (L (e 0))^2+(L (e 1))^2 ≤ 1 := by
  intro f L
  apply covector_disk
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro v
  change ‖(NormedSpace.fromTangentSpace (f x)) (mfderiv I 𝓘(ℝ, ℝ) f x v)‖ ≤ _
  exact ((mfderiv I 𝓘(ℝ, ℝ) f x).le_opNorm v).trans
    (mul_le_mul_of_nonneg_right (hr.2 j b).2.2 (norm_nonneg v))

/-- All unit disk constraints hold simultaneously almost everywhere for
the canonical surface area measure. -/
theorem ae_cell_regular [Fact (Module.finrank ℝ E = 2)] [Nonempty (ControlledInteriorAtlas I M)]
    (γ : ℝ → M) (h : ℝ) : ∀ᵐ x ∂riemannianSurfaceAreaMeasure I, CellRegular I γ h x := by
  let A := Classical.choice (inferInstance : Nonempty (ControlledInteriorAtlas I M))
  rw [← A.areaMeasure_eq_riemannianSurfaceAreaMeasure I]
  unfold ControlledInteriorAtlas.areaMeasure riemannianAtlasAreaMeasure
  apply Measure.ae_sum_iff.2
  intro k
  exact ae_riemannianChartAreaMeasure_of_ae_comp_of_continuousOn_injOn
    I (A.parametrization k) (A.piece I k) (A.measurableSet_piece I k)
    ((A.continuousOn_parametrization k).mono (A.piece_subset_domain I k))
    ((A.injOn_parametrization k).mono (A.piece_subset_domain I k))
    (ae_cell_regular_piece I A γ h k)

end Frozen16

#print axioms Frozen16.ae_cell_regular
#print axioms Frozen16.regular_cell_disk
