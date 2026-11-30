import Mathlib.Algebra.Order.ToIntervalMod
import Mathlib.Algebra.Ring.Periodic
import Mathlib.MeasureTheory.Measure.Lebesgue.Complex
import Mathlib.Topology.Homeomorph.Lemmas
import Mathlib.Tactic
open scoped BigOperators
open MeasureTheory
namespace Frozen16

/-- The half difference with the sign convention of the paper. -/
noncomputable def anchorCoordinate {M : Type*} [PseudoMetricSpace M] (a b x : M) : ℝ :=
  (dist x b-dist x a)/2

section Metric
variable {M : Type*} [PseudoMetricSpace M]

theorem anchorCoordinate_lipschitz (a b : M) : LipschitzWith 1 (anchorCoordinate a b) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  simp only [NNReal.coe_one,one_mul,Real.dist_eq,anchorCoordinate]
  apply abs_le.mpr
  constructor <;> linarith [dist_triangle x y a,dist_triangle y x a,
    dist_triangle x y b,dist_triangle y x b,dist_comm y x]

theorem anchorCoordinate_abs (a b x : M) : |anchorCoordinate a b x| ≤ dist a b / 2 := by
  unfold anchorCoordinate
  apply abs_le.mpr
  constructor <;> linarith [dist_triangle x a b,dist_triangle x b a,dist_comm a b]

theorem anchorCoordinate_step (a b c d x : M) {h : ℝ}
    (hac : dist a c ≤ h) (hbd : dist b d ≤ h) :
    |anchorCoordinate a b x-anchorCoordinate c d x| ≤ h := by
  unfold anchorCoordinate
  apply abs_le.mpr
  constructor <;> linarith [dist_triangle x a c,dist_triangle x c a,
    dist_triangle x b d,dist_triangle x d b,dist_comm a c,dist_comm b d]

/-- Arclength parametrization on the two semicircles suffices for the exact
boundary trace. Only this anchor pair must have protected distance. -/
theorem anchorCoordinate_trace (γ : ℝ → M) (a L : ℝ)
    (hper : Function.Periodic γ (2*L)) (hs : LipschitzWith 1 γ)
    (hp : dist (γ a) (γ (a+L))=L) (u : ℝ) (hu : 0≤u) (hv : u≤L) :
    anchorCoordinate (γ a) (γ (a+L)) (γ (a+u))=L/2-u ∧
    anchorCoordinate (γ a) (γ (a+L)) (γ (a+L+u))=u-L/2 := by
  have seg (s t : ℝ) (hh : s≤t) : dist (γ s) (γ t) ≤ t-s := by
    simpa [Real.dist_eq,abs_of_nonpos (sub_nonpos.mpr hh)] using hs.dist_le_mul s t
  have hwrap : γ (a+2*L)=γ a := hper a
  have H1:=seg a (a+u) (by linarith)
  have H2:=seg (a+u) (a+L) (by linarith)
  have H3:=seg (a+L) (a+L+u) (by linarith)
  have H4:=seg (a+L+u) (a+2*L) (by linarith)
  rw [hwrap] at H4
  have T1:=dist_triangle (γ a) (γ (a+u)) (γ (a+L))
  have T2:=dist_triangle (γ (a+L)) (γ (a+L+u)) (γ a)
  rw [hp] at T1
  rw [dist_comm (γ (a+L)) (γ a),hp] at T2
  unfold anchorCoordinate
  rw [dist_comm (γ (a+u)) (γ a),dist_comm (γ (a+L+u)) (γ (a+L))]
  constructor <;> linarith

end Metric

end Frozen16
