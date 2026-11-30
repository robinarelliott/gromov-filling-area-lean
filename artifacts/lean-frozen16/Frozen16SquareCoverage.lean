import Mathlib.Algebra.Order.ToIntervalMod
import Mathlib.Algebra.Ring.Periodic
import Mathlib.MeasureTheory.Measure.Lebesgue.Complex
import Mathlib.Topology.Homeomorph.Lemmas
import Mathlib.Tactic
namespace Frozen16
open Set

/-- Any continuous filling of a norm sphere whose boundary data admit no
sphere-valued extension covers the whole open ball. Valid for the square
with its sup norm as well as the Euclidean disk. -/
theorem openBall_covered_of_no_extension {M E : Type*} [TopologicalSpace M]
    [NormedAddCommGroup E] [NormedSpace ℝ E] (b : Set M) (c F : M → E)
    (hF : Continuous F) (hc : EqOn F c b) (hunit : ∀ x ∈ b, ‖c x‖=1)
    (hobs : ¬ ∃ G : M → E, Continuous G ∧ (∀ x, ‖G x‖=1) ∧ EqOn G c b)
    (z : E) (hz : ‖z‖<1) : z ∈ range F := by
  by_contra hmiss
  let w (x : M) := max (1-‖F x‖) 0/(1-‖z‖)
  let T (x : M) := F x-w x • z
  have hw : Continuous w := by dsimp [w]; fun_prop
  have hT : Continuous T := hF.sub (hw.smul continuous_const)
  have hpos (x : M) : 0≤w x := div_nonneg (le_max_right _ _) (by linarith)
  have hn (x : M) : T x ≠ 0 := by
    intro hh
    have he := sub_eq_zero.mp hh
    change F x=w x • z at he
    have he' := congrArg norm he
    rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg (hpos x)] at he'
    by_cases h : ‖F x‖≤1
    · have heq (x' : M) (hx' : ‖F x'‖≤1) : w x'*(1-‖z‖)=1-‖F x'‖ := by
        dsimp [w]; rw [max_eq_left (by linarith)]; exact div_mul_cancel₀ _ (sub_ne_zero.mpr hz.ne')
      have h1 := heq x h
      have h2 : w x=1 := by linarith only [he',show w x*(1-‖z‖)=w x-w x*‖z‖ by ring,h1]
      exact hmiss ⟨x,by simpa [h2] using he⟩
    · have h0 : w x=0 := by dsimp [w]; rw [max_eq_right (by linarith)]; simp
      rw [h0,zero_mul] at he'
      linarith
  let G (x : M) := ‖T x‖⁻¹ • T x
  have hG : Continuous G := (hT.norm.inv₀ (fun x => norm_ne_zero_iff.mpr (hn x))).smul hT
  apply hobs
  refine ⟨G,hG,?_,?_⟩
  · intro x; simp [G,norm_smul,hn]
  · intro x hx
    have hx1 := hunit x hx
    have he := hc hx
    have hw0 : w x=0 := by simp [w,he,hx1]
    have hTx : T x=c x := by simp [T,hw0,he]
    simp [G,hTx,hx1]

noncomputable def squareRead (R u v : ℝ) : ℝ × ℝ := ((u+v)/R,(u-v)/R)

theorem squareRead_norm (R u v : ℝ) (hR : 0<R) : ‖squareRead R u v‖=(|u|+|v|)/R := by
  simp only [squareRead,Prod.norm_def,Real.norm_eq_abs,abs_div,abs_of_pos hR]
  have h : max |u+v| |u-v|=|u|+|v| := by
    simp only [abs_eq_max_neg,max_def]; split_ifs <;> linarith
  rw [← h]; simp only [max_def,div_le_div_iff_of_pos_right hR]; split <;> rfl

def NoBoundaryRetraction {M : Type*} [TopologicalSpace M] (b : Set M) : Prop :=
  ¬ ∃ R : M → b, Continuous R ∧ ∀ x : b, R x=x

theorem diamond_coverage {M : Type*} [TopologicalSpace M] (b : Set M) (f v : M → ℝ)
    (hf : Continuous f) (hR : 0<R) (hobs : NoBoundaryRetraction b)
    (e : b ≃ₜ Metric.sphere (0 : ℝ × ℝ) 1)
    (he : ∀ x : b, (e x).val = squareRead R (f x) (v x))
    (G : M → ℝ) (hG : Continuous G) (hg : EqOn G v b)
    (t z : ℝ) (hz : |z| < R-|t|) : ∃ x, f x=t ∧ G x=z := by
  let F (x : M) := squareRead R (f x) (G x)
  have hF : Continuous F := by dsimp [F,squareRead]; fun_prop
  have hob : ¬ ∃ g : M → ℝ × ℝ, Continuous g ∧ (∀ x, ‖g x‖=1) ∧ EqOn g F b := by
    rintro ⟨g,hg',hunit,hb⟩
    let k (x : M) : Metric.sphere (0 : ℝ × ℝ) 1 := ⟨g x,by simpa [Metric.mem_sphere] using hunit x⟩
    apply hobs
    refine ⟨e.symm ∘ k,e.symm.continuous.comp (hg'.subtype_mk _),?_⟩
    intro x
    have hh : k x=e x := by
      apply Subtype.ext
      change g x=_
      rw [hb x.property,he]
      simp [F,hg x.property]
    simp [Function.comp,hh]
  have hnorm (x) (hx : x∈b) : ‖F x‖=1 := by
    have hh := (e ⟨x,hx⟩).property
    rw [Metric.mem_sphere,dist_zero_right,he] at hh
    simpa [F,hg hx] using hh
  have hball : ‖squareRead R t z‖<1 := by
    rw [squareRead_norm _ _ _ hR,div_lt_one hR]; linarith
  obtain ⟨x,hx⟩ := openBall_covered_of_no_extension b F F hF (fun _ _ => rfl) hnorm hob _ hball
  have h1 := congrArg Prod.fst hx
  have h2 := congrArg Prod.snd hx
  simp only [F,squareRead,div_left_inj' hR.ne'] at h1 h2
  exact ⟨x,by linarith,by linarith⟩

end Frozen16
