import Mathlib.Tactic
import Frozen16Proof
open scoped BigOperators
namespace Frozen16

def diagAt (d : Array Int) (i : Fin n) : ℝ := (d[i.val]! : Int)
def Wmat (tag code : Nat) {n : Nat} (i j : Fin n) : ℝ := skew tag code i j
def charge (tag : Nat) {n : Nat} (i j : Fin n) : ℝ :=
  if tag=6 then (allowance i j : Int) else 0
def realBlock (tag : Nat) (d : Array Int) {n : Nat} (i j : Fin n) : ℝ :=
  (if i=j then diagAt d i else 0) - charge tag i j
def signed {n : Nat} (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :=
  ∑ i, ∑ j, x i*W i j*y j
def inDisks {n : Nat} (x y : Fin n → ℝ) := ∀ i, x i^2+y i^2 ≤ 1

theorem skew_swap (tag code i j : Nat) : skew tag code j i = -skew tag code i j := by
  unfold skew
  rcases lt_trichotomy i j with h|h|h
  · simp [h,not_lt_of_ge h.le,Nat.min_comm,Nat.max_comm]
  · subst j; simp
  · simp [h,not_lt_of_ge h.le,Nat.min_comm,Nat.max_comm]

theorem matrix_blocks {n : Nat} (tag code : Nat) (d : Array Int) (i j : Fin n) :
    let M := realMat (localMatrix tag code d n)
    M (Fin.castAdd n i) (Fin.castAdd n j) = realBlock tag d i j ∧
    M (Fin.natAdd n i) (Fin.natAdd n j) = realBlock tag d i j ∧
    M (Fin.castAdd n i) (Fin.natAdd n j) = -Wmat tag code i j ∧
    M (Fin.natAdd n i) (Fin.castAdd n j) = Wmat tag code i j := by
  have hi := i.isLt
  have hj := j.isLt
  have eqij : (i.val=j.val) ↔ i=j := Fin.val_inj
  simp [localMatrix,realMat,realBlock,diagAt,charge,Wmat,hi,hj,
        Nat.mod_eq_of_lt, getElem!_pos, Array.getElem_map,Array.size_map,
        eqij, Int.cast_ite]

theorem matrix_energy {n : Nat} (tag code : Nat) (d : Array Int) (x y : Fin n → ℝ) :
    quad (realMat (localMatrix tag code d n)) (Fin.append x y) =
    quad (realBlock tag d) x + quad (realBlock tag d) y - 2 * signed (Wmat tag code) x y := by
  have hh (i j : Fin n) : Wmat tag code j i = -Wmat tag code i j := by
    unfold Wmat; exact_mod_cast skew_swap tag code i j
  have hcross : (∑ i, ∑ j, y i * Wmat tag code i j * x j) = -signed (Wmat tag code) x y := by
    rw [Finset.sum_comm]
    simp only [signed, ← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [hh i j]
    ring
  have h:=matrix_blocks (n:=n) tag code d
  simp only [quad,Fin.sum_univ_add,Fin.append_left,Fin.append_right,
      fun i j => (h i j).1,fun i j => (h i j).2.1,fun i j => (h i j).2.2.1,
      fun i j => (h i j).2.2.2,Finset.sum_add_distrib,mul_neg,neg_mul,Finset.sum_neg_distrib]
  rw [hcross]; unfold signed; ring

theorem diag_sum {n : Nat} (d : Array Int) (hn : d.size=n) :
    (∑ i : Fin n, diagAt d i) = (d.sum : ℝ) := by
  unfold diagAt
  rw [← Int.cast_sum]
  congr 1
  rw [← List.sum_ofFn, ← Array.sum_toList]
  apply congrArg List.sum
  apply List.ext_get
  · simp [hn]
  · intro i h1 h2
    simp only [List.get_eq_getElem,List.getElem_ofFn]
    rw [getElem!_pos d i (by simpa [hn] using h2)]
    rfl

theorem real_energy {n : Nat} (tag : Nat) (d : Array Int) (x : Fin n → ℝ) :
    quad (realBlock tag d) x = (∑ i, diagAt d i * x i^2) - quad (charge tag) x := by
  simp only [quad,realBlock,mul_sub,sub_mul,Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  simp [mul_ite,ite_mul,pow_two]; ring

theorem quad_single {n : Nat} (M : Fin n → Fin n → ℝ) (i : Fin n) :
    quad M (fun j => if j=i then 1 else 0) = M i i := by
  simp [quad,ite_mul,mul_ite,Finset.sum_ite_eq']

theorem witness_energy {tag code : Nat} {d : Array Int} (h : localCheck tag code d=true)
    (x y : Fin (width tag) → ℝ) (hu : inDisks x y) :
    2 * signed (Wmat tag code) x y + quad (charge tag) x + quad (charge tag) y ≤
      (if tag=6 then (19902141:ℝ) else 39804282) := by
  obtain ⟨hlen,htr,hpos⟩ := localCheck_sound h
  have hd (i : Fin (width tag)) : 0 ≤ diagAt d i := by
    let e : Fin (width tag) → ℝ := fun j => if j=i then 1 else 0
    have hh := hpos (Fin.append e (fun _ => 0))
    rw [matrix_energy,quad_single] at hh
    have hc : 0 ≤ charge tag i i := by
      by_cases ht : tag=6
      · subst tag
        have ha : ∀ j : Fin 12, 0 ≤ allowance j j := by native_decide
        change (0:ℝ) ≤ (allowance i i : Int)
        exact_mod_cast ha i
      · simp [charge,ht]
    simp [quad,signed,realBlock] at hh
    linarith
  have he := hpos (Fin.append x y)
  rw [matrix_energy,real_energy,real_energy] at he
  have ht : (∑ i,diagAt d i*x i^2)+(∑ i,diagAt d i*y i^2) ≤ (d.sum:ℝ) := by
    rw [← diag_sum d hlen,← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => by
      simpa [mul_add] using mul_le_mul_of_nonneg_left (hu i) (hd i)
  have hreal : (d.sum:ℝ) ≤ (if tag=6 then (19902141:ℝ) else 39804282) := by
    split_ifs with ht <;> simp [ht] at htr <;> exact_mod_cast htr
  linarith

end Frozen16
