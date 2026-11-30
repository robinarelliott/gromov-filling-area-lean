import FillingDirectNorm

open scoped BigOperators
namespace Frozen16.Certificate96

/-- Slots 0–143 are even anchors, slots 144–287 are odd anchors.
Each anchor has three slots, one per active gate. -/
def gateKernel (q c : Array ℤ) : ZMat 288 :=
  let within (i j : ℕ) :=
    q[(((i/3-j/3)+(j/3-i/3))*3+i%3)*3+j%3]!
  let cross (i j : ℕ) :=
    if i/3 ≤ j/3 then c[((j/3-i/3)*3+i%3)*3+j%3]!
    else -c[((i/3-j/3-1)*3+i%3)*3+j%3]!
  ofFn fun i j =>
    if i.val < 144 then
      if j.val < 144 then within i.val j.val else cross i.val (j.val-144)
    else
      if j.val < 144 then cross j.val (i.val-144) else within (i.val-144) (j.val-144)

def kernelCheck (q c : Array ℤ) : Bool :=
  let K := gateKernel q c
  q.size == 432 && c.size == 432 && decide (∀ i j, get K i j = get K j i) &&
    pivots 288 (ofFn fun i j => 4096 * get K i j)

theorem kernelCheck_sound {q c : Array ℤ} (h : kernelCheck q c = true) :
    ∀ z, 0 ≤ quad (realMat (gateKernel q c)) z := by
  simp only [kernelCheck,Bool.and_eq_true,decide_eq_true_eq] at h
  exact scaled_psd _ h.1.2 h.2

/-- Positivity survives choosing one gate per anchor and omitting inactive anchors.
The map need not be injective: combine amplitudes at repeated slots. -/
theorem gated_psd {n m : ℕ} (K : Fin m → Fin m → ℝ)
    (hK : ∀ z, 0 ≤ quad K z) (slot : Fin n → Fin m)
    (amp : Fin n → ℝ) (x : Fin n → ℝ) :
    0 ≤ quad (fun i j => amp i * K (slot i) (slot j) * amp j) x := by
  classical
  let z (a : Fin m) := ∑ i : Fin n, if slot i = a then amp i * x i else 0
  have eq : quad K z = quad (fun i j => amp i * K (slot i) (slot j) * amp j) x := by
    unfold quad z
    simp_rw [Finset.sum_mul,Finset.mul_sum]
    calc
      _ = ∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin m, ∑ b : Fin m,
          (if slot i = a then amp i * x i else 0) * K a b *
          (if slot j = b then amp j * x j else 0) := by
            conv_lhs => enter [2,a]; rw [Finset.sum_comm]
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro i _
            conv_lhs => enter [2,a]; rw [Finset.sum_comm]
            exact Finset.sum_comm
      _ = _ := by
        apply Finset.sum_congr rfl; intro i _
        apply Finset.sum_congr rfl; intro j _
        simp [mul_ite,ite_mul]; ring
  rw [← eq]; exact hK z

end Frozen16.Certificate96
