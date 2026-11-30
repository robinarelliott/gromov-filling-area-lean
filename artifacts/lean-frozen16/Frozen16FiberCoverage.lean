import Mathlib.Algebra.Order.ToIntervalMod
import Mathlib.Algebra.Ring.Periodic
import Mathlib.MeasureTheory.Measure.Lebesgue.Complex
import Mathlib.Topology.Homeomorph.Lemmas
import Mathlib.Tactic
namespace Frozen16

/-- Transfer vertical coverage from a reference trace with branches ±r to
any continuous trace with branches m ± d. Only d at the chosen level has to
be nonzero; the new branches may cross at other levels. -/
theorem coverage_between_two_traces {M : Type*} [TopologicalSpace M]
    (boundary : Set M) (f v H : M → ℝ) (r m d : ℝ → ℝ)
    (hf : Continuous f) (hv : Continuous v) (hH : Continuous H)
    (hr : Continuous r) (hm : Continuous m) (hd : Continuous d)
    (trace : ∀ x ∈ boundary,
      (v x = r (f x) ∧ H x = m (f x)+d (f x)) ∨
      (v x = -r (f x) ∧ H x = m (f x)-d (f x)))
    (t y : ℝ) (hrpos : 0<r t) (hy : |y-m t| < |d t|)
    (cover : ∀ G : M → ℝ, Continuous G → Set.EqOn G v boundary →
      ∀ z : ℝ, |z|<r t → ∃ x, f x=t ∧ G x=z) :
    ∃ x, f x=t ∧ H x=y := by
  have hn : d t ≠ 0 := abs_pos.mp (lt_of_le_of_lt (abs_nonneg _) hy)
  let G (x : M) := ((d t-d (f x))*v x+r (f x)*(H x-m (f x)))/d t
  have hG : Continuous G := by dsimp [G]; fun_prop
  have htrace : Set.EqOn G v boundary := by
    intro x hx
    rcases trace x hx with ⟨hvx,hHx⟩|⟨hvx,hHx⟩ <;>
      dsimp [G] <;> rw [hvx,hHx] <;> field_simp <;> ring
  let z := r t*(y-m t)/d t
  have hz : |z|<r t := by
    dsimp [z]; rw [abs_div,abs_mul,abs_of_pos hrpos]
    exact (div_lt_iff₀ (abs_pos.mpr hn)).mpr (mul_lt_mul_of_pos_left hy hrpos)
  obtain ⟨x,hx,hz'⟩ := cover G hG htrace z hz
  refine ⟨x,hx,?_⟩
  dsimp [G,z] at hz'
  rw [hx,sub_self,zero_mul,zero_add] at hz'
  have hh:= (div_left_inj' hn).mp hz'
  exact sub_left_inj.mp (mul_left_cancel₀ hrpos.ne' hh)

open MeasureTheory Set
open scoped ENNReal

/-- The strip has area equal to the integral of the separating heights even
when the two branches exchange order. Every interior point of the strip
comes from outside the surface boundary, at its specified level. -/
theorem strip_area_le_image {M : Type*} [TopologicalSpace M]
    (boundary : Set M) (f v H : M → ℝ) (r m d : ℝ → ℝ)
    (hf : Continuous f) (hv : Continuous v) (hH : Continuous H)
    (hr : Continuous r) (hm : Continuous m) (hd : Continuous d)
    (trace : ∀ x ∈ boundary,
      (v x = r (f x) ∧ H x = m (f x)+d (f x)) ∨
      (v x = -r (f x) ∧ H x = m (f x)-d (f x)))
    (s : Set ℝ) (hs : MeasurableSet s) (hrpos : ∀ t ∈ s, 0<r t)
    (cover : ∀ t ∈ s, ∀ G : M → ℝ, Continuous G → Set.EqOn G v boundary →
      ∀ z : ℝ, |z|<r t → ∃ x, f x=t ∧ G x=z) :
    (∫⁻ t in s, ENNReal.ofReal (2*|d t|)) ≤
      volume ((fun x => (f x,H x)) '' {x | f x ∈ s ∧ x ∉ boundary}) := by
  let lo (t : ℝ) := m t-|d t|
  let hi (t : ℝ) := m t+|d t|
  have harea : volume (regionBetween lo hi s) = ∫⁻ t in s, ENNReal.ofReal (2*|d t|) := by
    have hlo : Measurable lo := (hm.sub hd.abs).measurable
    have hhi : Measurable hi := (hm.add hd.abs).measurable
    rw [Measure.volume_eq_prod,volume_regionBetween_eq_lintegral' hlo hhi hs]
    apply lintegral_congr; intro t
    congr 1; change m t+|d t|-(m t-|d t|)=2*|d t|; ring
  rw [← harea]; apply measure_mono
  intro z hz
  rcases z with ⟨t,y⟩
  obtain ⟨ht,hl,hu⟩ := hz
  change m t-|d t| < y at hl
  change y < m t+|d t| at hu
  have hg : |y-m t| < |d t| := abs_lt.mpr ⟨by linarith,by linarith⟩
  obtain ⟨x,hx,hy⟩ := coverage_between_two_traces boundary f v H r m d hf hv hH hr hm hd
    trace t y (hrpos t ht) hg (cover t ht)
  refine ⟨x,⟨hx ▸ ht,?_⟩,Prod.ext hx hy⟩
  intro hb
  rcases trace x hb with ⟨_,h⟩|⟨_,h⟩ <;> rw [hy,hx] at h
  · rw [h] at hg; simp at hg
  · rw [h] at hg; simp at hg

end Frozen16
