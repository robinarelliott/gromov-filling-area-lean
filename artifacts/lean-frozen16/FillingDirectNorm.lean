import Frozen16Proof
import FillingSignedRows

open scoped BigOperators
namespace Frozen16.Certificate

/-- Real symmetric block matrix for an integer diagonal and a bilinear form. -/
def chargedMatrix {n : ℕ} (w r : Fin n → Fin n → ℤ) (d : Fin n → ℤ) : ZMat (n+n) :=
  let diagonal (i j : Fin n) := (if i = j then d i else 0) - r i j
  ofFn (Fin.append
    (fun i => Fin.append (diagonal i) (fun j => -w i j))
    (fun i => Fin.append (fun j => -w j i) (diagonal i)))

def chargedCheck {n : ℕ} (w r : Fin n → Fin n → ℤ) (d : Fin n → ℤ) (budget : ℤ) : Bool :=
  let A := chargedMatrix w r d
  decide (∀ i, 0 ≤ d i) && decide ((∑ i, d i) ≤ budget) && decide (∀ i j, r i j = r j i) &&
    pivots (n+n) (ofFn fun i j => 4096 * get A i j)

theorem chargedCheck_sound {n : ℕ} {w r : Fin n → Fin n → ℤ} {d : Fin n → ℤ} {b : ℤ}
    (h : chargedCheck w r d b = true) (x y : Fin n → ℝ) (hu : inDisks x y) :
    2 * signed (fun i j => (w i j : ℝ)) x y + quad (fun i j => (r i j : ℝ)) x +
      quad (fun i j => (r i j : ℝ)) y ≤ (b : ℝ) := by
  simp only [chargedCheck, Bool.and_eq_true, decide_eq_true_eq] at h
  let A := chargedMatrix w r d
  have symm := h.1.2
  have hs (i j) : get A i j = get A j i := by
    refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;>
      refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
        simp only [A,chargedMatrix,get_ofFn,Fin.append_left,Fin.append_right] <;>
          rw [symm i j] <;> split_ifs <;> simp_all
  have hp := scaled_psd A hs h.2 (Fin.append x y)
  let D (i j : Fin n) : ℝ := (if i = j then (d i : ℝ) else 0) - (r i j : ℝ)
  have diagonal (v : Fin n → ℝ) : quad D v = (∑ i, (d i : ℝ)*v i^2) - quad (fun i j => (r i j : ℝ)) v := by
    simp only [quad,D,mul_sub,sub_mul,Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl; intro i _
    simp [mul_ite,ite_mul,pow_two]; ring
  have swap : (∑ i, ∑ j, y i * (w j i : ℝ) * x j) = signed (fun i j => (w i j : ℝ)) x y := by
    rw [Finset.sum_comm]; unfold signed
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _; ring
  have energy : quad (realMat A) (Fin.append x y) =
      quad D x + quad D y - 2*signed (fun i j => (w i j : ℝ)) x y := by
    simp only [quad,Fin.sum_univ_add,Fin.append_left,Fin.append_right, realMat,A,
      chargedMatrix,get_ofFn,Int.cast_sub,Finset.sum_add_distrib,Int.cast_neg,mul_neg,neg_mul,
      Finset.sum_neg_distrib,Int.cast_ite,Int.cast_zero,D]
    rw [swap]; unfold signed; ring
  rw [energy,diagonal,diagonal] at hp
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (hu i) (show 0 ≤ (d i : ℝ) by exact_mod_cast h.1.1.1 i))
  simp only [mul_add,Finset.sum_add_distrib,mul_one] at hsum
  have ht : (∑ i, (d i : ℝ)) ≤ (b:ℝ) := by exact_mod_cast h.1.1.2
  linarith

/-- With zero allowance the diagonal trace pays twice the signed energy. -/
def directCheck {n : ℕ} (w : Fin n → Fin n → ℤ) (d : Fin n → ℤ) (b : ℤ) :=
  chargedCheck w (fun _ _ => 0) d (2*b)

theorem directCheck_sound {n : ℕ} {w : Fin n → Fin n → ℤ} {d : Fin n → ℤ} {b : ℤ}
    (h : directCheck w d b = true) (x y : Fin n → ℝ) (hu : inDisks x y) :
    signed (fun i j => (w i j : ℝ)) x y ≤ (b : ℝ) := by
  have hh := chargedCheck_sound h x y hu
  simp [quad] at hh
  linarith

end Frozen16.Certificate
