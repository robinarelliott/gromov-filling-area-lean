import Mathlib.Tactic
import Frozen16Compute
open scoped BigOperators
namespace Frozen16
theorem grid_verified : gridCheck = true := by native_decide
theorem boundary_action :
    (actionNumerator : ℝ) / (2*48^2*2048) = 587145653/98304 := by
  have h : actionNumerator = 56365982688 := by native_decide
  norm_num [h]

theorem area_from_integral_bounds (area S : ℝ)
    (hboundary : (actionNumerator : ℝ) / (2*48^2*2048) * Real.pi^2 ≤ S)
    (hpointwise : S ≤ (19902141/2048 : ℝ)*area) :
    (587145653/955302768 : ℝ)*Real.pi^2 ≤ area := by
  rw [boundary_action] at hboundary
  linarith only [hboundary,hpointwise]
@[simp] theorem get_ofFn {n : Nat} (f : Fin n → Fin n → Int) (i j) :
    get (ofFn f) i j = f i j := by
  simp [get, ofFn] <;> simp [Vector.get, Fin.cast]
def realMat {n : Nat} (A : ZMat n) (i j : Fin n) : ℝ := get A i j
def quad {n : Nat} (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) : ℝ :=
  ∑ i, ∑ j, v i * A i j * v j

/-- A unit error in each entry costs at most n times the squared vector norm. -/
theorem error_bound {n : Nat} (E : Fin n → Fin n → ℝ) (v : Fin n → ℝ)
    (h : ∀ i j, |E i j| ≤ 1) :
    -(n:ℝ)*(∑ i, v i ^ 2) ≤ quad E v := by
  have hterm (i j : Fin n) : -(v i^2 + v j^2)/2 ≤ v i * E i j * v j := by
    have h0 := neg_abs_le (v i * E i j * v j)
    have h1 : |v i * E i j * v j| ≤ |v i| * |v j| := by
      simp only [abs_mul]
      calc
        |v i| * |E i j| * |v j| ≤ |v i| * 1 * |v j| := by gcongr; exact h i j
        _ = _ := by ring
    have h2 := sq_nonneg (|v i|-|v j|)
    nlinarith [sq_abs (v i),sq_abs (v j)]
  have hs := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    Finset.sum_le_sum (s := Finset.univ) (fun j _ => hterm i j))
  refine le_trans ?_ hs
  simp only [neg_div, ← Finset.sum_div, Finset.sum_neg_distrib, Finset.sum_add_distrib,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← Finset.mul_sum]
  linarith

theorem reduced_symm {n : Nat} (A : ZMat (n+1)) (hs : ∀ i j, get A i j=get A j i)
    (i j : Fin n) : get (reduced A) i j = get (reduced A) j i := by
  simp only [reduced, get_ofFn]
  rw [hs i.succ j.succ,mul_comm (get A i.succ 0)]
  by_cases e : i=j <;> simp_all [eq_comm]

theorem quad_succ {n : ℕ} (A : Fin (n+1) → Fin (n+1) → ℝ)
    (hs : ∀ i j, A i j = A j i) (v : Fin (n+1) → ℝ) :
    quad A v = A 0 0 * (v 0)^2 + 2*v 0*(∑ j : Fin n, A 0 j.succ * v j.succ)
      + quad (fun i j => A i.succ j.succ) (fun i => v i.succ) := by
  have hr : (∑ j : Fin n, v 0 * A 0 j.succ * v j.succ) =
      v 0 * (∑ j : Fin n, A 0 j.succ * v j.succ) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hc : (∑ i : Fin n, v i.succ * A i.succ 0 * v 0) =
      v 0 * (∑ i : Fin n, A 0 i.succ * v i.succ) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [hs i.succ 0]
    ring
  simp only [quad, Fin.sum_univ_succ (n := n), Finset.sum_add_distrib, hr, hc]
  ring



theorem pivots_sound (n : Nat) (A : ZMat n) (hs : ∀ i j, get A i j=get A j i)
    (h : pivots n A=true) (v : Fin n → ℝ) : 0 ≤ quad (realMat A) v := by
  induction n with
  | zero => simp [quad]
  | succ n ih =>
    change (decide (0 < get A 0 0) && pivots n (reduced A))=true at h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    let p : ℝ := get A 0 0
    let w (i : Fin n) : ℝ := get A i.succ 0
    let u (i : Fin n) := v i.succ
    let E (i j : Fin n) : ℝ := -(((get A i.succ 0*get A j.succ 0)%get A 0 0 : Int) : ℝ)/p
    have hp : 0 < p := by dsimp [p]; exact_mod_cast h.1
    have eBound (i j : Fin n) : |E i j| ≤ 1 := by
      dsimp [E]
      rw [abs_div,abs_neg,abs_of_pos hp,abs_of_nonneg (by exact_mod_cast Int.emod_nonneg _ (ne_of_gt h.1))]
      apply (div_le_one hp).mpr
      dsimp [p]
      exact_mod_cast le_of_lt (Int.emod_lt_of_pos _ h.1)
    have he := error_bound E u eBound
    have hb := ih (reduced A) (reduced_symm A hs) h.2 u
    have entry_eq (i j : Fin n) :
        realMat A i.succ j.succ =
        realMat (reduced A) i j + (if i=j then (n:ℝ) else 0) +
        E i j + w i*w j/p := by
      have hd := Int.emod_add_mul_ediv (get A i.succ 0 * get A j.succ 0) (get A 0 0)
      have hd' : (((get A i.succ 0 * get A j.succ 0) % get A 0 0 : Int) : ℝ) +
          p * (((get A i.succ 0 * get A j.succ 0) / get A 0 0 : Int) : ℝ) = w i * w j := by dsimp [p,w]; exact_mod_cast hd
      simp only [realMat,reduced,get_ofFn,Int.cast_sub,Int.cast_ite,Int.cast_natCast,Int.cast_zero]
      dsimp only [E]
      field_simp [hp.ne']
      nlinarith
    have q : quad (fun i j => realMat A i.succ j.succ) u =
        quad (realMat (reduced A)) u + (n:ℝ)*(∑ i,u i^2) + quad E u +
          (∑ i,w i*u i)^2/p := by
      unfold quad
      simp_rw [entry_eq]
      simp only [mul_add,add_mul,Finset.sum_add_distrib]
      have diag : (∑ i, ∑ j, u i*(if i=j then (n:ℝ) else 0)*u j) =
          (n:ℝ)*∑ i,u i^2 := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        simp [mul_ite,ite_mul,pow_two]; ring
      rw [diag]
      have rank1 : (∑ i, ∑ j, u i*(w i*w j/p)*u j) = (∑ i,w i*u i)^2/p := by
        rw [pow_two, Finset.sum_mul_sum, Finset.sum_div]
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.sum_div]
        apply Finset.sum_congr rfl
        intro j _
        ring
      rw [rank1]
    have hsym (i j : Fin (n+1)) : realMat A i j=realMat A j i := by dsimp [realMat]; exact_mod_cast hs i j
    rw [quad_succ _ hsym]
    change 0 ≤ p * v 0^2 + 2*v 0*(∑ j,realMat A 0 j.succ * u j) +
      quad (fun i j => realMat A i.succ j.succ) u
    have row (j : Fin n) : realMat A 0 j.succ = w j := by dsimp [realMat,w]; exact_mod_cast hs 0 j.succ
    simp_rw [row]
    rw [q]
    have ht : 0 ≤ p*v 0^2+2*v 0*(∑ i,w i*u i)+(∑ i,w i*u i)^2/p := by
      have hh := sq_nonneg (p*v 0+(∑ i,w i*u i))
      field_simp [hp.ne']
      nlinarith
    linarith

theorem shared_coupling_psd (v : Fin 24 → ℝ) : 0 ≤ quad (realMat couplingMatrix) v := by
  have hs : ∀ i j, get couplingMatrix i j=get couplingMatrix j i := by native_decide
  let A := ofFn fun i j : Fin 24 => 4096 * get couplingMatrix i j
  have hA : pivots 24 A=true := by native_decide +revert
  have hh := pivots_sound 24 A (by intro i j; simp [A,hs i j]) hA v
  have he : quad (realMat A) v = 4096 * quad (realMat couplingMatrix) v := by
    simp only [quad,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    simp [realMat,A]
    ring
  linarith

theorem scaled_psd {n : Nat} (A : ZMat n) (hs : ∀ i j, get A i j=get A j i)
    (h : pivots n (ofFn fun i j => 4096 * get A i j)=true)
    (x : Fin n → ℝ) : 0 ≤ quad (realMat A) x := by
  let B := ofFn fun i j => 4096 * get A i j
  have hp := pivots_sound _ B (by intro i j; simp [B,hs i j]) h x
  have he : quad (realMat B) x = 4096 * quad (realMat A) x := by
    simp only [quad,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    simp [B,realMat]
    ring
  linarith

theorem localCheck_sound {tag code : Nat} {d : Array Int} (h : localCheck tag code d=true) :
    d.size=width tag ∧ d.sum ≤ (if tag==6 then 19902141 else 39804282) ∧
    ∀ x, 0 ≤ quad (realMat (localMatrix tag code d (width tag))) x := by
  simp only [localCheck,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at h
  simp only [width,beq_iff_eq]
  exact ⟨h.1.1.1,h.1.1.2,scaled_psd _ h.1.2 h.2⟩

theorem batch_sound {tag : Nat} {ws : List Witness} (h : checkBatch tag ws=true)
    (w : Witness) (hw : w ∈ ws) :
    w.diagonal.size=width tag ∧ w.diagonal.sum ≤ (if tag==6 then 19902141 else 39804282) ∧
    ∀ x, 0 ≤ quad (realMat (localMatrix tag w.code w.diagonal (width tag))) x :=
  localCheck_sound (List.all_eq_true.mp h _ hw)

end Frozen16
