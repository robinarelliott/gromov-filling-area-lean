import Mathlib.Tactic
import Frozen16Transport
import Frozen16Repair
open scoped BigOperators
namespace Frozen16

def wordW (t : Nat) (p : Array Nat) (i j : Fin (width t)) : ℝ := wordEntry t p i j
def credit (t : Nat) (i j : Fin (width t)) : ℝ :=
  if t=6 then (invariantAllowance i j : Int) else 0
def energy (t : Nat) (p : Array Nat) : Prop :=
  ∀ x y : Fin (width t) → ℝ, inDisks x y →
    2*signed (wordW t p) x y + quad (credit t) x + quad (credit t) y ≤
      (if t=6 then (19902141:ℝ) else 39804282)

theorem skew_unpack (tag code n : Nat) (i j : Fin n) :
    wordEntry tag (unpack n code) i j = skew tag code i j := by
  unfold wordEntry unpack
  simp [getElem!_pos, i.isLt,j.isLt]
  rcases lt_trichotomy i.val j.val with h|h|h
  · simp [skew,edge,h,not_lt_of_ge h.le,min_eq_left h.le,max_eq_right h.le,Nat.mul_comm]
  · simp [skew,edge,h]
  · simp [skew,edge,h,not_lt_of_ge h.le,min_eq_right h.le,max_eq_left h.le,Nat.mul_comm]

theorem table_energy {t c : Nat} {d : Array Int} (hc : localCheck t c d=true) :
    energy t (unpack (width t) c) := by
  intro x y hu
  have hw : wordW t (unpack (width t) c) = Wmat t c := by
    funext i j; unfold wordW Wmat; exact_mod_cast skew_unpack t c (width t) i j
  rw [hw]
  have he := witness_energy hc x y hu
  by_cases ht : t=6
  · subst t
    have hx := allowance_le x
    have hy := allowance_le y
    change 2*_ + quad Q x + quad Q y ≤ _ 
    simp only [if_true] at he ⊢
    exact (add_le_add (add_le_add le_rfl hx) hy).trans he
  · have hqc : credit t = charge t := by funext i j; simp [credit,charge,ht]
    simpa only [hqc] using he

theorem unpack_pack_label (p : List Nat) (hb : ∀ a ∈ p, a<64) (i : Nat) (hi : i<p.length) :
    label (pack p) i = p[i] := by
  induction p generalizing i with
  | nil => simp at hi
  | cons a p ih =>
    have ha := hb a (by simp)
    have hp : ∀ b ∈ p, b<64 := fun b h => hb b (by simp [h])
    cases i with
    | zero => simp [label,pack,Nat.mod_eq_of_lt ha]
    | succ i =>
      have hi' : i < p.length := by simpa using hi
      have hdiv : pack (a::p) / 64 = pack p := by
        simp [pack,Nat.add_mul_div_left, Nat.div_eq_of_lt ha]
      calc
        label (pack (a::p)) (i+1) = label (pack (a::p)/64) i := by
          simp only [label,Nat.div_div_eq_div_mul,pow_succ,Nat.mul_comm]
        _ = p[i] := by rw [hdiv]; exact ih hp i hi'
        _ = _ := rfl

theorem unpack_pack {p : Array Nat} (hb : ∀ x ∈ p, x<64) :
    unpack p.size (pack p.toList)=p := by
  apply Array.ext
  · simp [unpack]
  · intro i hi hj
    cases p with
    | mk l => simpa [unpack] using unpack_pack_label l (by simpa using hb) i (by simpa using hj)

theorem directKey_entry {t : Nat} {a b : Array Nat} (h : directKey t a=directKey t b) (i j : Fin 24) :
    wordEntry t a i j=wordEntry t b i j := by
  let k : Fin 576 := ⟨24*i.val+j.val,by have h1:=i.isLt; have h2:=j.isLt; omega⟩
  have h1 : k.val/24=i.val := by dsimp [k]; have := j.isLt; omega
  have h2 : k.val%24=j.val := by dsimp [k]; have := j.isLt; omega
  have z := congrArg (fun u : Array Int => u[k.val]!) h
  simpa [directKey,getElem!_pos,k.isLt,h1,h2] using z

theorem image_bounded {t : Nat} {p : List Nat} (ht : validTag t) (hn : p.length=width t)
    (hb : ∀ b ∈ p,b<binsFor t) : ∀ a ∈ imageOf t p,a<64 := by
  intro a ha
  simp only [imageOf,wordImage,Array.mem_map,Array.mem_range] at ha
  obtain ⟨i,hi,rfl⟩ := ha
  have hp : 0<width t := by unfold width; split <;> decide
  have hx : winIndex (width t) (imageChoice (width t) (binsFor t) p.toArray % (4*width t)) i < p.length :=
    by rw [hn]; exact Nat.mod_lt _ hp
  have hv := hb p.toArray[winIndex (width t) (imageChoice (width t) (binsFor t) p.toArray % (4*width t)) i]! (by
    rw [getElem!_pos _ _ (by simpa using hx)]; simp)
  have hbins : binsFor t ≤ 48 := by rcases ht with rfl|rfl|rfl|rfl <;> decide
  let g := imageChoice (width t) (binsFor t) p.toArray % (4*width t)
  let v := p.toArray[winIndex (width t) g i]!
  change winLabel (width t) (binsFor t) g i v < 64
  change v < binsFor t at hv
  by_cases hsign : winPos (width t) g i < width t
  · rw [winLabel,if_pos hsign]; omega
  · rw [winLabel,if_neg hsign]; omega

theorem image_energy {t : Nat} {ws : List Witness} (ht : validTag t)
    (h : allPhysicalRoots t ws=true) (hv : checkBatch t ws=true)
    {p : List Nat} (hp : Rooted t p) (hn : p.length=width t) (hb : ∀ a ∈ p,a<binsFor t) :
    energy t (imageOf t p) := by
  have hib := image_bounded ht hn hb
  have hsize : (imageOf t p).size=width t := by simp [imageOf,wordImage]
  unfold allPhysicalRoots at h
  split at h
  · rename_i hout
    obtain ⟨f,hf,tail,hs,hL,hPath,rfl⟩ := hp
    have hh := visit_sound hs hL hPath (List.all_eq_true.mp h f hf)
    have hm := Std.HashSet.contains_iff_mem.mp hh
    rw [directSet,Std.HashSet.mem_ofList] at hm
    obtain ⟨w,hw,he⟩ := List.mem_map.mp (List.contains_iff_mem.mp hm)
    have hwt : width t=24 := by rcases ht with rfl|rfl|rfl|rfl <;> simp_all [width]
    have good := table_energy (List.all_eq_true.mp hv w hw)
    have sameW : wordW t (unpack (width t) w.code) = wordW t (imageOf t ((f.root::tail).map (·/f.stride))) := by
      funext i j
      unfold wordW
      have z := directKey_entry he (Fin.cast hwt i) (Fin.cast hwt j)
      rw [show unpack (width t) w.code=unpack 24 w.code from congrArg (fun n => unpack n w.code) hwt]
      exact_mod_cast z
    simpa only [energy,sameW] using good
  · rename_i hin
    obtain ⟨w,hw,he⟩ := all_roots_match h hp
    simp only [SameProfile,hin] at he
    have eqp := unpack_pack hib
    rw [hsize,he] at eqp
    rw [←eqp]
    exact table_energy (List.all_eq_true.mp hv w hw)

end Frozen16
