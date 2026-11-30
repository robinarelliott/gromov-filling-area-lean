import Frozen16Energy
namespace Frozen16
open scoped BigOperators

theorem sum_reindex {n : Nat} (e : Fin n ≃ Fin n) (F : Fin n → Fin n → ℝ) :
    (∑ i, ∑ j, F (e i) (e j)) = ∑ i, ∑ j, F i j := by
  simp only [e.sum_comp]
  exact e.sum_comp (fun k => ∑ j, F k j)

theorem reindex_energy {t : Nat} {p p' : Array Nat} (e : Fin (width t) ≃ Fin (width t))
    (s : Fin (width t) → ℝ) (v : ℝ) (hs : ∀ i, s i^2=1) (hv : v^2=1)
    (hw : ∀ i j, wordW t p' i j = v*s i*s j*wordW t p (e i) (e j))
    (hq : ∀ i j, credit t i j = s i*s j*credit t (e i) (e j))
    (h : energy t p') : energy t p := by
  intro x y hd
  let X := fun i => s i*x (e i)
  let Y := fun i => v*s i*y (e i)
  have hu : inDisks X Y := by
    intro i
    simpa [X,Y,mul_pow,hs,hv] using hd (e i)
  have hW : signed (wordW t p') X Y = signed (wordW t p) x y := by
    unfold signed
    apply Eq.trans _ (sum_reindex e (fun i j => x i*wordW t p i j*y j))
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    rw [hw]; dsimp [X,Y]
    calc
      _ = v^2*(s i)^2*(s j)^2*(x (e i)*wordW t p (e i) (e j)*y (e j)) := by ring
      _ = _ := by simp [hs,hv]
  have hQ (z : Fin (width t) → ℝ) (u : ℝ) (hu' : u^2=1) :
      quad (credit t) (fun i => u*s i*z (e i))=quad (credit t) z := by
    unfold quad
    apply Eq.trans _ (sum_reindex e (fun i j => z i*credit t i j*z j))
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    rw [hq i j]
    calc
      _ = u^2*(s i)^2*(s j)^2*(z (e i)*credit t (e i) (e j)*z (e j)) := by ring
      _ = _ := by simp [hs,hu']
  have hx : quad (credit t) X=quad (credit t) x := by simpa [X] using hQ x 1 (by norm_num)
  have hy : quad (credit t) Y=quad (credit t) y := hQ y v hv
  simpa only [hW,hx,hy] using h X Y hu

theorem perm_injective (t : Nat) (ht : validTag t) :
    ∀ g : Fin (4*width t), Function.Injective (permIx (n:=width t) g.val) := by
  unfold Function.Injective
  rcases ht with rfl|rfl|rfl|rfl <;> native_decide

theorem transport_word {t : Nat} (ht : validTag t) (he : edgeLaw t)
    (g : Fin (4*width t)) (p : Array Nat) (hn : p.size=width t)
    (hb : ∀ a ∈ p, a<binsFor t)
    (h : energy t (wordImage (width t) (binsFor t) g p)) : energy t p := by
  let n := width t
  let e := Equiv.ofBijective (permIx (n:=n) g.val) (Finite.injective_iff_bijective.mp (perm_injective t ht g))
  let s (i : Fin n) : ℝ := winSign n g i
  let v : ℝ := winDir n g
  apply reindex_energy e s v _ _ _ _ h
  · intro i; dsimp [s,winSign]; split <;> norm_num
  · dsimp [v,winDir]; split <;> norm_num
  · intro i j
    let a (k : Fin n) : Fin (binsFor t) := ⟨p[(e k).val]!,by
      apply hb; rw [getElem!_pos _ _ (by rw [hn]; exact (e k).isLt)]; simp⟩
    have z := he g i j (a i) (a j)
    have hg (k : Fin n) : (wordImage n (binsFor t) g p)[k.val]! = winLabel n (binsFor t) g k (a k) := by
      simp [wordImage,getElem!_pos,k.isLt,a,e,permIx]
    unfold wordW wordEntry
    change (edge t i j ((wordImage n (binsFor t) g p)[i.val]!) ((wordImage n (binsFor t) g p)[j.val]!) : ℝ) = _
    rw [hg,hg]
    dsimp only [v,s,a,e,n] at z ⊢
    exact_mod_cast z
  · intro i j
    by_cases ht6 : t=6
    · subst t
      have z := allowance_symmetries g i j
      dsimp [credit,s,e,permIx,n]
      exact_mod_cast z
    · simp [credit,ht6]

theorem rooted_energy {t : Nat} {p : List Nat} (ht : validTag t) (he : edgeLaw t)
    (hn : p.length=width t) (hb : ∀ a ∈ p, a<binsFor t)
    (h : energy t (imageOf t p)) : energy t p.toArray := by
  have hn0 : 0 < width t := by unfold width;split <;> decide
  let g : Fin (4*width t) := ⟨_,Nat.mod_lt (imageChoice (width t) (binsFor t) p.toArray) (by omega)⟩
  exact transport_word ht he g p.toArray (by simpa using hn) (by simpa using hb) h

def crossC (i j : Fin 12) : ℝ := coupling i j

theorem coupling_energy (x y : Fin 12 → ℝ) :
    0 ≤ quad Q x+quad Q y+2*signed crossC x y := by
  have h := invariant_coupling_psd (Fin.append x y)
  have block (i j : Fin 12) :
      let M := realMat newCoupling
      M (Fin.castAdd 12 i) (Fin.castAdd 12 j)=Q i j ∧
      M (Fin.natAdd 12 i) (Fin.natAdd 12 j)=Q i j ∧
      M (Fin.castAdd 12 i) (Fin.natAdd 12 j)=crossC i j ∧
      M (Fin.natAdd 12 i) (Fin.castAdd 12 j)=crossC j i := by
    simp [realMat,newCoupling,Q,crossC,Fin.val_castAdd,i.isLt,j.isLt]
  have swap : (∑ i,∑ j,y i*crossC j i*x j) = signed crossC x y := by
    rw [Finset.sum_comm]; unfold signed
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _; ring
  change 0 ≤ quad (realMat (n:=12+12) newCoupling) (Fin.append x y) at h
  simp only [quad,Fin.sum_univ_add,Fin.append_left,Fin.append_right,
    fun i j => (block i j).1,fun i j => (block i j).2.1,
    fun i j => (block i j).2.2.1,fun i j => (block i j).2.2.2,Finset.sum_add_distrib] at h
  rw [swap] at h
  unfold signed quad at *
  linarith

theorem join_parities {p q : Array Nat} (hp : energy 6 p) (hq : energy 6 q)
    (xe ye xo yo : Fin 12 → ℝ) (he : inDisks xe ye) (ho : inDisks xo yo) :
    signed (wordW 6 p) xe ye + signed (wordW 6 q) xo yo +
    signed crossC xe yo - signed crossC ye xo ≤ 19902141 := by
  have h1 := hp xe ye he
  have h2 := hq xo yo ho
  change 2*_ + quad Q xe + quad Q ye ≤ 19902141 at h1
  change 2*_ + quad Q xo + quad Q yo ≤ 19902141 at h2
  have h3 := coupling_energy xe (fun i => -yo i)
  have h4 := coupling_energy ye xo
  have hneg : quad Q (fun i => -yo i) = quad Q yo := by simp [quad]
  have hsign : signed crossC xe (fun i => -yo i) = - signed crossC xe yo := by
    simp [signed,Finset.sum_neg_distrib]
  rw [hneg,hsign] at h3
  linarith

/-- Reading an occupied half-grid cell at the resolutions used in the paper. -/
theorem occupied_cell_grids : ∀ d : Fin 24, ∀ a b : Fin 48,
    0<d.val → 0<cellArea d a b →
    (4≤cellDepth a b → halfTable[cell 48 d a b]! = unitTable[cell 24 d (a.val/2) (b.val/2)]!) ∧
    (6≤cellDepth a b → halfTable[cell 48 d a b]! = coarseTable[cell 12 d (a.val/4) (b.val/4)]!) ∧
    (12≤cellDepth a b → d.val%2=1 → halfTable[cell 48 d a b]! = coarseTable[cell 12 d 5 5]!) := by
  native_decide

end Frozen16
