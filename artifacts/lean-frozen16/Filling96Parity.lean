import Filling96Kernel
import Filling96Rotations

open scoped BigOperators
namespace Frozen16.Certificate96
open Certificate

abbrev Block := Fin 48 → Fin 48 → ℝ
abbrev Square := Fin (48+48) → Fin (48+48) → ℝ
def evenBlock (W : Square) : Block := fun i j => W (Fin.castAdd 48 i) (Fin.castAdd 48 j)
def oddBlock (W : Square) : Block := fun i j => W (Fin.natAdd 48 i) (Fin.natAdd 48 j)
def crossBlock (W : Square) : Block := fun i j => W (Fin.castAdd 48 i) (Fin.natAdd 48 j)

def original (i : Fin 96) : Fin 96 :=
  ⟨if i.val < 48 then 2*i.val else 2*(i.val-48)+1, by split <;> omega⟩
private noncomputable def reorder := Equiv.ofBijective original (by native_decide : Function.Bijective original)
def sortedWeight (c : Fin 96 → Fin 96) : Square :=
  fun i j => wordWeight c (original i) (original j)

def gate (label : Fin 96) : ℕ := min (label.val/2) (47-label.val/2)
def slot (c : Fin 96 → Fin 96) (i : Fin 96) : Fin 288 :=
  ⟨3*i.val + min 2 (gate (c (original i))), by omega⟩
def amplitude (c : Fin 96 → Fin 96) (i : Fin 96) : ℝ :=
  if gate (c (original i)) < 3 then 1 else 0

def selectedKernel (q k : Array ℤ) (c : Fin 96 → Fin 96) : Square :=
  fun i j => amplitude c i * realMat (gateKernel q k) (slot c i) (slot c j) * amplitude c j

private theorem mixed_transpose (C : Block) (x y : Fin 48 → ℝ) :
    (∑ i, ∑ j, y i * C j i * x j) = signed C x y := by
  rw [Finset.sum_comm]; unfold Certificate.signed
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _; ring

private theorem kernel_energy {q k : Array ℤ} (hc : kernelCheck q k = true)
    (c : Fin 96 → Fin 96) (a b : Fin 48 → ℝ) :
    let K := selectedKernel q k c
    0 ≤ quad (evenBlock K) a + quad (oddBlock K) b + 2*Certificate.signed (crossBlock K) a b := by
  intro K
  have hh := gated_psd _ (kernelCheck_sound hc) (slot c) (amplitude c) (Fin.append a b)
  change 0 ≤ quad K (Fin.append a b) at hh
  have symm (i j) : K j i = K i j := by
    simp only [kernelCheck,Bool.and_eq_true,decide_eq_true_eq] at hc
    unfold K selectedKernel realMat
    rw [hc.1.2 (slot c j) (slot c i)]
    ring
  have tr (i j : Fin 48) : K (Fin.natAdd 48 i) (Fin.castAdd 48 j) = crossBlock K j i := symm _ _
  simp only [quad,Fin.sum_univ_add,Fin.append_left,Fin.append_right,Finset.sum_add_distrib,tr] at hh
  rw [mixed_transpose (crossBlock K) a b] at hh
  unfold evenBlock oddBlock quad Certificate.signed crossBlock at *
  linarith

/-- A half-word diagonal must cover its own signed energy and the selected kernel allowance. -/
def halfBudget (W Q : Block) : Prop :=
  ∀ x y, Certificate.inDisks x y →
    2*Certificate.signed W x y + quad Q x + quad Q y ≤ faBudgetTicks

theorem parity_word_norm {q k : Array ℤ} (hK : kernelCheck q k = true)
    (c : Fin 96 → Fin 96)
    (agree : crossBlock (sortedWeight c) = crossBlock (selectedKernel q k c))
    (he : halfBudget (evenBlock (sortedWeight c)) (evenBlock (selectedKernel q k c)))
    (ho : halfBudget (oddBlock (sortedWeight c)) (oddBlock (selectedKernel q k c))) :
    wordBound c := by
  intro x y hd
  let W := sortedWeight c
  let K := selectedKernel q k c
  let xe (i : Fin 48) := x (original (Fin.castAdd 48 i))
  let ye (i : Fin 48) := y (original (Fin.castAdd 48 i))
  let xo (i : Fin 48) := x (original (Fin.natAdd 48 i))
  let yo (i : Fin 48) := y (original (Fin.natAdd 48 i))
  have h1 := he xe ye (fun i => hd _)
  have h2 := ho xo yo (fun i => hd _)
  have h3 := kernel_energy hK c xe (fun i => -yo i)
  have h4 := kernel_energy hK c ye xo
  change 0 ≤ quad (evenBlock K) xe + quad (oddBlock K) (fun i => -yo i) +
    2*Certificate.signed (crossBlock K) xe (fun i => -yo i) at h3
  have negQuad : quad (oddBlock K) (fun i => -yo i) = quad (oddBlock K) yo := by simp [quad]
  have negSign : Certificate.signed (crossBlock K) xe (fun i => -yo i) = -Certificate.signed (crossBlock K) xe yo := by
    simp [Certificate.signed,Finset.sum_neg_distrib]
  rw [negQuad,negSign] at h3
  have splitW : Certificate.signed (fun i j => (wordWeight c i j : ℝ)) x y =
        Certificate.signed (evenBlock W) xe ye + Certificate.signed (oddBlock W) xo yo +
        Certificate.signed (crossBlock K) xe yo - Certificate.signed (crossBlock K) ye xo := by
    have tr (i j : Fin 48) : W (Fin.natAdd 48 i) (Fin.castAdd 48 j) = -crossBlock W j i := by
      let a := original (Fin.natAdd 48 i)
      let b := original (Fin.castAdd 48 j)
      change (rawWeight a b (c a) (c b) : ℝ) = -(rawWeight b a (c b) (c a) : ℝ)
      rcases lt_trichotomy a b with h|h|h
      · simp [rawWeight,h,not_lt_of_ge h.le]
      · simp [h,rawWeight]
      · simp [rawWeight,h,not_lt_of_ge h.le]
    calc
      _ = ∑ i, ∑ j, x (reorder i)*W i j*y (reorder j) := by
        symm
        trans ∑ i, ∑ j, x (reorder i)*(wordWeight c (reorder i) j : ℝ)*y j
        · exact Finset.sum_congr rfl fun i _ => reorder.sum_comp (fun j => x (reorder i)*(wordWeight c (reorder i) j : ℝ)*y j)
        · exact reorder.sum_comp (fun i => ∑ j, x i*(wordWeight c i j : ℝ)*y j)
      _ = _ := by
        change (∑ i : Fin (48+48), ∑ j : Fin (48+48), x (original i)*W i j*y (original j)) = _
        simp only [Fin.sum_univ_add,Finset.sum_add_distrib,tr,mul_neg,neg_mul,Finset.sum_neg_distrib]
        change ((_ + -(∑ i, ∑ j, xo i * crossBlock W j i * ye j)) + (_ + _)) = _
        rw [mixed_transpose (crossBlock W) ye xo]
        change (Certificate.signed (evenBlock W) xe ye - Certificate.signed (crossBlock W) ye xo) +
          (Certificate.signed (crossBlock W) xe yo + Certificate.signed (oddBlock W) xo yo) = _
        rw [show crossBlock W = crossBlock K from agree]; ring
  rw [splitW]; dsimp only at h4
  change 2*_ + quad (evenBlock K) xe + quad (evenBlock K) ye ≤ _ at h1
  change 2*_ + quad (oddBlock K) xo + quad (oddBlock K) yo ≤ _ at h2
  change 0 ≤ quad (evenBlock K) ye + quad (oddBlock K) xo + 2*Certificate.signed (crossBlock K) ye xo at h4
  change 2*Certificate.signed (evenBlock W) xe ye + _ + _ ≤ _ at h1
  change 2*Certificate.signed (oddBlock W) xo yo + _ + _ ≤ _ at h2
  linarith

end Frozen16.Certificate96
