import Frozen16DiamondBoundary
namespace Frozen16
open Set MeasureTheory
open scoped ENNReal

/-- Any planar map agreeing with the physical coordinates on the open slice
has at least the stated image area on interior points. This permits clamping
its first coordinate at the two endpoints. -/
theorem localized_strip_area {M : Type*} [PseudoMetricSpace M]
    (γ : ℝ → M) [CompactSpace (range γ)] (a R : ℝ) (hR : 0<R)
    (hper : Function.Periodic γ (4*R)) (hs : LipschitzWith 1 γ)
    (ha : dist (γ a) (γ (a+2*R))=2*R) (hb : dist (γ (a+R)) (γ (a+R+2*R))=2*R)
    (hobs : NoBoundaryRetraction (range γ)) (H : M→ℝ) (hH : Continuous H)
    (s : Set ℝ) (hs' : MeasurableSet s) (hsR : s ⊆ Ioo (-R) R)
    (G : M → ℂ) (hg : ∀ x, diamondX γ a R x∈s → G x = ⟨diamondX γ a R x,H x⟩) :
    (∫⁻ t in s, ENNReal.ofReal |H (upperArc γ a R t)-H (lowerArc γ a R t)|) ≤
    volume (G '' (range γ)ᶜ) := by
  apply (projected_strip_area γ a R hR hper hs ha hb hobs H hH s hs' hsR).trans
  let e := Complex.measurableEquivRealProd
  have he : MeasurePreserving e := Complex.volume_preserving_equiv_real_prod
  rw [← he.measure_preimage_emb e.measurableEmbedding]
  apply measure_mono
  rintro z ⟨x,⟨hsx,hb⟩,hz⟩
  exact ⟨x,hb,(hg x hsx).trans (e.injective hz)⟩
end Frozen16
