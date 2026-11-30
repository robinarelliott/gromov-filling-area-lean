import Mathlib.Tactic

open scoped BigOperators
namespace Frozen16
namespace Certificate

def signed {n : Nat} (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :=
  ∑ i, ∑ j, x i*W i j*y j
def inDisks {n : Nat} (x y : Fin n → ℝ) := ∀ i, x i^2+y i^2 ≤ 1

def rowDet {n : ℕ} (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) (i : Fin n) :=
  ∑ j, W i j*(x i*y j-y i*x j)

/-- A separate sign on the first or second component at each index still gives
disk vectors. Adding those two tests gives the sum of absolute row Jacobians. -/
theorem absolute_rows {n : ℕ} {W : Fin n → Fin n → ℝ} (hw : ∀ i j,W j i = -W i j)
    {B : ℝ} (h : ∀ u v, inDisks u v → signed W u v ≤ B)
    (x y : Fin n → ℝ) (hv : inDisks x y) :
    (∑ i, |rowDet W x y i|)/2 ≤ B := by
  classical
  let s (i : Fin n) : ℝ := if 0 ≤ rowDet W x y i then 1 else -1
  have hrow (i) : |rowDet W x y i| = s i*rowDet W x y i := by
    dsimp [s]; split_ifs with hi
    · simp [abs_of_nonneg hi]
    · simp [abs_of_neg (lt_of_not_ge hi)]
  have hsq (i) : s i ^ 2=1 := by dsimp [s]; split <;> norm_num
  have h1 := h (fun i => s i*x i) y (fun i => by simpa [mul_pow,hsq] using hv i)
  have h2 := h x (fun i => s i*y i) (fun i => by simpa [mul_pow,hsq] using hv i)
  have eq : ∑ i, |rowDet W x y i| =
      signed W (fun i => s i*x i) y + signed W x (fun i => s i*y i) := by
    unfold signed
    conv_rhs => rhs; rw [Finset.sum_comm]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [hrow,rowDet,Finset.mul_sum,← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [hw i j]
    ring
  rw [eq]; linarith

end Certificate
end Frozen16
