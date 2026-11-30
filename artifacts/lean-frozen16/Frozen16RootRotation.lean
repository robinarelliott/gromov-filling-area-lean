import Frozen16Certificate
namespace Frozen16

/-- A doubled word contains both an anchor's label and its antipodal complement. -/
structure BinPath (n bins step : ℕ) where
  val : ℕ → ℕ
  bound : ∀ k, val k < bins
  flip : ∀ k, val (k+n) = bins-1-val k
  near : ∀ k, val (k+1) ≤ val k+step ∧ val k ≤ val (k+1)+step

namespace BinPath
variable {n m s : ℕ}
theorem periodic (p : BinPath n m s) : Function.Periodic p.val (2*n) := by
  intro k
  rw [show k+2*n=k+n+n by omega,p.flip,p.flip]
  have := p.bound k
  omega

theorem at_mod (p : BinPath n m s) (k : ℕ) : p.val (k%(2*n)) = p.val k := by
  have h := p.periodic.nsmul (k/(2*n)) (k%(2*n))
  simp only [nsmul_eq_mul,Nat.cast_id] at h
  rw [Nat.mul_comm (k/(2*n)),Nat.mod_add_div] at h
  exact h.symm

theorem minimum (p : BinPath n m s) (hn : 0<n) :
    ∃ g < 2*n, ∀ k, p.val g ≤ p.val k := by
  obtain ⟨k,hk⟩ := WellFounded.has_min (measure p.val).wf Set.univ Set.univ_nonempty
  refine ⟨k%(2*n),Nat.mod_lt _ (by omega),?_⟩
  intro j
  rw [p.at_mod]
  exact Nat.le_of_not_gt (hk.2 j (Set.mem_univ j))

theorem upper_of_min (p : BinPath n m s) {g : ℕ} (hm : ∀ k, p.val g ≤ p.val k)
    (k : ℕ) : p.val k ≤ m-1-p.val g := by
  have := hm (k+n)
  rw [p.flip] at this
  have := p.bound k
  omega

/-- The exact array consumed by the matrix verifier. -/
def entries (p : BinPath n m s) := Array.ofFn fun i : Fin n => p.val i

theorem rotate_digit (p : BinPath n m s) {g : ℕ} (hg : g < 2*n) (i : Fin n) :
    (wordImage n m g p.entries)[i.val]! = p.val (g+i.val) := by
  have hn : 0<n := Nat.zero_lt_of_lt i.isLt
  let t := (g+i.val)%(2*n)
  have ht : t<2*n := Nat.mod_lt _ (by omega)
  have he : winPos n g i.val=t := by simp [winPos,hg,Nat.mod_eq_of_lt hg,t]
  have hindex : winIndex n g i.val<n := Nat.mod_lt _ hn
  have heq : (wordImage n m g p.entries)[i.val]! =
      winLabel n m g i.val (p.val (winIndex n g i.val)) := by
    simp [wordImage,entries,getElem!_pos,i.isLt,hindex]
  rw [heq,← p.at_mod (g+i.val)]
  change _ = p.val t
  unfold winLabel winIndex
  rw [he]
  by_cases h : t<n
  · simp [h,Nat.mod_eq_of_lt h]
  · have hmod : t%n=t-n := by
      rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]
    rw [if_neg h,hmod,← p.flip (t-n)]
    congr 1;omega

end BinPath

private theorem path_tail (f : Family) (v : ℕ → ℕ) (k len : ℕ)
    (bounds : ∀ i, f.least ≤ v i ∧ v i ≤ f.bins-1-f.least)
    (near : ∀ i, v (i+1) ≤ v i+f.step ∧ v i ≤ v (i+1)+f.step)
    (close : v (k+len+1)=f.bins-1-f.root) :
    ValidTail f (v k) ((List.range' (k+1) len).map v) := by
  induction len generalizing k with
  | zero =>
    have ht := near k
    simp only [Nat.add_zero] at close
    simpa [ValidTail,← close] using ht.symm
  | succ len ih =>
    rw [List.range'_succ,List.map_cons]
    refine ⟨(bounds _).1,(bounds _).2,(near _).1,(near _).2,?_⟩
    exact ih (k+1) (by convert close using 2 <;> omega)

/-- A rotated legal lift beginning at the prescribed root is a word in
the verifier's family, including its terminal antipodal constraint. -/
theorem energy_of_rotated_lift {tag s : ℕ} (ht : validTag tag)
    (p : BinPath (width tag) (binsFor tag) s) (f : Family) (hf : f ∈ families tag)
    (hn : f.n=width tag) (hnpos : 0<f.n) (hs : 0<f.stride)
    (g : ℕ) (hg : g<2*width tag) (v : ℕ → ℕ)
    (root : v 0=f.root) (bounds : ∀ k, f.least ≤ v k ∧ v k ≤ f.bins-1-f.least)
    (near : ∀ k, v (k+1) ≤ v k+f.step ∧ v k ≤ v (k+1)+f.step)
    (close : v f.n=f.bins-1-f.root)
    (proj : ∀ k, p.val (g+k)=v k/f.stride) : energy tag p.entries := by
  let g' : Fin (4*width tag) := ⟨g,by omega⟩
  let w := wordImage (width tag) (binsFor tag) g p.entries
  have len : w.toList.length=width tag := by simp [w,wordImage]
  have get (k : ℕ) (hk : k<width tag) : w.toList[k]'(by omega)=v k/f.stride := by
    have he := p.rotate_digit hg (⟨k,hk⟩ : Fin (width tag))
    simpa [w,getElem!_pos,wordImage,hk] using he.trans (proj k)
  have hrot : Rooted tag w.toList := by
    refine ⟨f,hf,(List.range' 1 (f.n-1)).map v,hs,by simp,?_,?_⟩
    · rw [←root]
      exact path_tail f v 0 (f.n-1) bounds near (by convert close using 2 <;> omega)
    · rw [←root]
      have hr : (v 0 :: (List.range' 1 (f.n-1)).map v) = (List.range' 0 f.n).map v := by
        conv_rhs => rw [show f.n=f.n-1+1 by omega,List.range'_succ,List.map_cons]
      rw [hr]
      apply List.ext_getElem
      · simpa [len] using hn.symm
      · intro k hk hk'
        simpa using get k (by omega)
  refine verified_orbit ht p.entries (by simp [BinPath.entries]) ?_ g' hrot ?_
  · intro x hx
    simpa [BinPath.entries] using (show ∀ x ∈ p.entries, x<binsFor tag by
      simp [BinPath.entries];exact fun i => p.bound i) x hx
  · intro x hx
    obtain ⟨k,hk,hx⟩ := Array.getElem_of_mem hx
    subst x
    have hkw : k<width tag := by simpa [wordImage] using hk
    have he := p.rotate_digit hg (⟨k,hkw⟩ : Fin (width tag))
    rw [getElem!_pos] at he
    · exact he.trans_lt (p.bound _)

end Frozen16
