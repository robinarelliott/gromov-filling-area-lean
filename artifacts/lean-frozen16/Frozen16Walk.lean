import Mathlib.Tactic
import Frozen16Coverage
import Frozen16Proof
open scoped BigOperators
namespace Frozen16
def ValidTail (f : Family) (prev : Nat) : List Nat → Prop
  | [] => prev ≤ f.bins-1-f.root+f.step ∧ f.bins-1-f.root ≤ prev+f.step
  | a::p => f.least ≤ a ∧ a ≤ f.bins-1-f.least ∧ a ≤ prev+f.step ∧ prev ≤ a+f.step ∧ ValidTail f a p

theorem reachable {f : Family} {p : List Nat} {prev : Nat} (h : ValidTail f prev p) :
    prev ≤ f.bins-1-f.root+f.step*(p.length+1) ∧ f.bins-1-f.root ≤ prev+f.step*(p.length+1) := by
  induction p generalizing prev with
  | nil => simpa [ValidTail] using h
  | cons a p ih =>
    obtain ⟨_,_,h1,h2,h3⟩ := h
    obtain ⟨h4,h5⟩ := ih h3
    simp only [List.length_cons,Nat.mul_add,Nat.mul_one] at *
    omega

theorem walk_sound {f : Family} (hs : 0<f.stride) {test : List Nat → Bool}
    (tail : List Nat) (rev : List Nat) (lo hi prev : Nat) (hl : lo ≤ prev) (hr : prev ≤ hi)
    (hv : ValidTail f prev tail) (hw : walk f test tail.length lo hi rev=true) :
    test (rev.reverse ++ tail.map (·/f.stride))=true := by
  induction tail generalizing rev lo hi prev with
  | nil => simpa [walk] using hw
  | cons a p ih =>
    obtain ⟨hmin,hmax,ha,hp,hv⟩ := hv
    obtain ⟨haend,hend⟩ := reachable hv
    let l := lowDigit f lo (p.length+1)
    let h := highDigit f hi (p.length+1)
    have hla : l ≤ a := by dsimp [l,lowDigit]; omega
    have hah : a ≤ h := by dsimp [h,highDigit]; omega
    let q := a/f.stride
    have hlq := Nat.div_le_div_right (c:=f.stride) hla
    have hqh := Nat.div_le_div_right (c:=f.stride) hah
    have diff : l/f.stride+(q-l/f.stride)=q := by dsimp [q]; omega
    have inRange : q-l/f.stride ∈ List.range (h/f.stride+1-l/f.stride) :=
      List.mem_range.mpr (by dsimp [q]; omega)
    change (List.range (h/f.stride+1-l/f.stride)).all _ = true at hw
    have part := List.all_eq_true.mp hw _ inRange
    let j := l/f.stride+(q-l/f.stride)
    change (decide (min h (f.stride*(j+1)-1) < max l (f.stride*j)) ||
      walk f test p.length (max l (f.stride*j)) (min h (f.stride*(j+1)-1)) (j::rev))=true at part
    have hj : j=q := diff
    rw [hj] at part
    have lbound : max l (f.stride*q) ≤ a := by
      apply max_le hla
      simpa [q,Nat.mul_comm] using Nat.div_mul_le_self a f.stride
    have ubound : a ≤ min h (f.stride*(q+1)-1) := by
      apply le_min hah
      have := Nat.lt_mul_div_succ a hs
      dsimp [q]; omega
    have nonempty := le_trans lbound ubound
    simp only [not_lt.mpr nonempty,decide_false,Bool.false_or] at part
    have done := ih (q::rev) _ _ a lbound ubound hv part
    simpa [List.append_assoc,q] using done

theorem visit_sound {f : Family} (hs : 0<f.stride) {test : List Nat → Bool}
    {tail : List Nat} (hn : tail.length=f.n-1) (hv : ValidTail f f.root tail)
    (h : visit f test=true) : test ((f.root::tail).map (·/f.stride))=true := by
  apply walk_sound hs tail [f.root/f.stride] f.root f.root f.root (by rfl) (by rfl) hv
  simpa only [hn,visit] using h

/-- Exactly the rooted profiles covered by the four loops. The path is given
in its finer bins before projection; it therefore witnesses the lift. -/
def Represented (tag : Nat) (p : List Nat) : Prop :=
  ∃ f ∈ families tag, ∃ tail : List Nat,
    0<f.stride ∧ tail.length=f.n-1 ∧ ValidTail f f.root tail ∧
    p=(f.root::tail).map (·/f.stride) ∧
    canonical (if tag==6 then 12 else tag) p.toArray = true

def SameProfile (tag : Nat) (p : List Nat) (code : Nat) : Prop :=
  if tag==48 || tag==24 then
    signatureInput tag p.toArray=signatureInput tag (unpack 24 code)
  else pack p=code

theorem covered_iff_match {tag : Nat} {ws : List Witness} (h : covers tag ws=true)
    {p : List Nat} (hp : Represented tag p) : ∃ w ∈ ws, SameProfile tag p w.code := by
  obtain ⟨f,hf,t,hs,hn,hv,rfl,hcanon⟩ := hp
  unfold covers at h
  split at h
  · rename_i hout
    have hh := visit_sound hs hn hv (List.all_eq_true.mp h f hf)
    simp only [leaf,hcanon,Bool.not_true,Bool.false_or] at hh
    have hm := Std.HashSet.contains_iff_mem.mp hh
    rw [signatures,Std.HashSet.mem_ofList] at hm
    obtain ⟨w,hw,he⟩ := List.mem_map.mp (List.contains_iff_mem.mp hm)
    exact ⟨w,hw,by simpa [SameProfile,hout] using he.symm⟩
  · rename_i hin
    have hh := visit_sound hs hn hv (List.all_eq_true.mp h f hf)
    simp only [leaf,hcanon,Bool.not_true,Bool.false_or] at hh
    have hm := Std.HashSet.contains_iff_mem.mp hh
    rw [codeSet,Std.HashSet.mem_ofList] at hm
    obtain ⟨w,hw,he⟩ := List.mem_map.mp (List.contains_iff_mem.mp hm)
    exact ⟨w,hw,by simpa [SameProfile,hin] using he.symm⟩

theorem represented_matrix_bound {tag : Nat} {ws : List Witness}
    (hc : covers tag ws=true) (hv : checkBatch tag ws=true)
    {p : List Nat} (hp : Represented tag p) :
    ∃ w ∈ ws, SameProfile tag p w.code ∧ w.diagonal.size=width tag ∧
      w.diagonal.sum ≤ (if tag==6 then 19902141 else 39804282) ∧
      ∀ x, 0 ≤ quad (realMat (localMatrix tag w.code w.diagonal (width tag))) x := by
  obtain ⟨w,hw,he⟩ := covered_iff_match hc hp
  exact ⟨w,hw,he,batch_sound hv w hw⟩

end Frozen16
