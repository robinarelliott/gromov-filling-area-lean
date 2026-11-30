import Mathlib.Tactic
import Frozen16Norm
import Frozen16Walk
import Frozen16Symmetry
namespace Frozen16
open scoped BigOperators

theorem invariant_coupling_psd (x : Fin 24 → ℝ) : 0 ≤ quad (realMat newCoupling) x := by
  apply scaled_psd
  · native_decide
  · native_decide
theorem allowance_dominates_invariant (x : Fin 12 → ℝ) : 0 ≤ quad (realMat difference) x := by
  apply scaled_psd
  · native_decide
  · native_decide
theorem allowance_symmetries :
    ∀ g : Fin 48, ∀ i j : Fin 12,
      invariantAllowance i j =
      winSign 12 g i * winSign 12 g j *
        invariantAllowance (winIndex 12 g i) (winIndex 12 g j) := by native_decide

def Q (i j : Fin 12) : ℝ := invariantAllowance i j

theorem allowance_le (x : Fin 12 → ℝ) : quad Q x ≤ quad (charge 6) x := by
  have h:=allowance_dominates_invariant x
  have he : quad (realMat difference) x = quad (charge 6) x - quad Q x := by
    simp [quad,realMat,difference,charge,Q,mul_sub,sub_mul,Finset.sum_sub_distrib]
  linarith

def Rooted (tag : Nat) (p : List Nat) : Prop :=
  ∃ f ∈ families tag, ∃ t : List Nat, 0<f.stride ∧ t.length=f.n-1 ∧ ValidTail f f.root t ∧ p=(f.root::t).map (·/f.stride)

theorem all_roots_match {tag : Nat} {ws : List Witness} (h : coversAllRoots tag ws=true)
    {p : List Nat} (hp : Rooted tag p) : ∃ w ∈ ws, SameProfile tag (imageOf tag p).toList w.code := by
  obtain ⟨f,hf,t,hs,hn,hv,rfl⟩ := hp
  unfold coversAllRoots at h
  split at h
  · rename_i hout
    have hh := visit_sound hs hn hv (List.all_eq_true.mp h f hf)
    have hm := Std.HashSet.contains_iff_mem.mp hh
    rw [signatures,Std.HashSet.mem_ofList] at hm
    obtain ⟨w,hw,he⟩ := List.mem_map.mp (List.contains_iff_mem.mp hm)
    exact ⟨w,hw,by simpa [SameProfile,hout] using he.symm⟩
  · rename_i hin
    have hh := visit_sound hs hn hv (List.all_eq_true.mp h f hf)
    have hm := Std.HashSet.contains_iff_mem.mp hh
    rw [codeSet,Std.HashSet.mem_ofList] at hm
    obtain ⟨w,hw,he⟩ := List.mem_map.mp (List.contains_iff_mem.mp hm)
    exact ⟨w,hw,by simpa [SameProfile,hin] using he.symm⟩

end Frozen16
