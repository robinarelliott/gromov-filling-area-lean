import FillingSignedRows
import Frozen16Certificate
import Frozen16DistanceCoordinates
open scoped BigOperators
open MeasureTheory
namespace Frozen16

def rowDet {n : ℕ} (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :=
  ∑ j, W i j*(x i*y j-y i*x j)

/-- A separate sign on the first or second component at each index still gives
disk vectors. Adding those two tests gives the sum of absolute row Jacobians. -/
theorem absolute_rows {n : ℕ} {W : Fin n → Fin n → ℝ} (hw : ∀ i j,W j i = -W i j)
    {B : ℝ} (h : ∀ u v, inDisks u v → signed W u v ≤ B)
    (x y : Fin n → ℝ) (hv : inDisks x y) :
    (∑ i, |rowDet W x y i|)/2 ≤ B :=
  Certificate.absolute_rows hw h x y hv

theorem word_skew (t : ℕ) (p : Array ℕ) (i j : Fin (width t)) :
    wordW t p j i = -wordW t p i j := by
  unfold wordW wordEntry edge
  rcases lt_trichotomy i.val j.val with hl|he|hg
  · simp [hl,not_lt_of_ge hl.le]
  · simp [he]
  · simp [hg,not_lt_of_ge hg.le]

theorem certified_absolute_rows {t : ℕ} (ht : validTag t) (hcentral : t ≠ 6)
    {p : List ℕ} (hp : Rooted t p) (hn : p.length=width t) (hb : ∀ a ∈ p,a<binsFor t)
    (x y : Fin (width t) → ℝ) (hu : inDisks x y) :
    (∑ i, |rowDet (wordW t p.toArray) x y i|)/2 ≤ 19902141 := by
  apply absolute_rows (word_skew t p.toArray) _ x y hu
  intro u v hd
  have hh := verified_profile ht hp hn hb u v hd
  simp [credit,quad,hcentral] at hh
  linarith

theorem integral_absolute_rows {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {n : ℕ} (W : Ω → Fin n → Fin n → ℝ) (x y : Ω → Fin n → ℝ) (B : ℝ)
    (hw : ∀ᵐ p ∂μ, ∀ i j, W p j i = -W p i j)
    (hc : ∀ᵐ p ∂μ, ∀ u v, inDisks u v → signed (W p) u v ≤ B)
    (hd : ∀ᵐ p ∂μ, inDisks (x p) (y p)) :
    (∫ p, ((∑ i, |rowDet (W p) (x p) (y p) i|)/2) ∂μ) ≤ B*μ.real Set.univ := by
  calc
    _ ≤ ∫ _, B ∂μ := by
      refine integral_mono_of_nonneg ?_ (integrable_const B) ?_
      · exact Filter.Eventually.of_forall fun p => div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (by norm_num)
      · filter_upwards [hw,hc,hd] with p hs ht hu using absolute_rows hs ht _ _ hu
    _ = _ := by rw [integral_const,smul_eq_mul,mul_comm]
end Frozen16
