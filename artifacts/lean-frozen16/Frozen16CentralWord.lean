import Frozen16BinPaths
namespace Frozen16
open scoped BigOperators

def evenAnchor (i : Fin 12) : Fin 24 := ⟨2*i.val,by omega⟩
def oddAnchor (i : Fin 12) : Fin 24 := ⟨2*i.val+1,by omega⟩

private theorem parity_sum (f : Fin 24 → ℝ) :
    ∑ i, f i = (∑ i, f (evenAnchor i)) + ∑ i, f (oddAnchor i) := by
  let τ (i : Fin 24) : Fin 24 :=
    if h : i.val<12 then evenAnchor ⟨i.val,h⟩ else oddAnchor ⟨i.val-12,by omega⟩
  let e := Equiv.ofBijective τ (by decide : Function.Bijective τ)
  have he := e.sum_comp f
  rw [←he,Fin.sum_univ_add (fun k : Fin (12+12) => f (e k))]
  congr 1


private theorem mixed_weight {c : Fin 24 → Fin 48} (h : LegalWord c)
    (hd : ∀ i j, 12≤cellDepth (c i) (c j)) (i j : Fin 12) :
    rawWeight (evenAnchor i) (oddAnchor j) (c (evenAnchor i)) (c (oddAnchor j)) = coupling i j := by
  let e := evenAnchor i
  let o := oddAnchor j
  have hx : e ≠ o := by
    intro he
    have := congrArg Fin.val he
    dsimp [e,o,evenAnchor,oddAnchor] at this
    omega
  have cd (k l : Fin 24) (hl : k<l) (ho : (l.val-k.val)%2=1) :=
    (occupied_cell_grids (⟨l.val-k.val,by omega⟩ : Fin 24) (c k) (c l)
      (by change 0<l.val-k.val;have := Fin.lt_def.mp hl;omega)
      (legal_pair_occupied c h.step h.last h.first k l hl)).2.2 (hd k l) ho
  have en : e.val=2*i.val := rfl
  have on' : o.val=2*j.val+1 := rfl
  change rawWeight e o _ _ = _
  by_cases hl : e<o
  · have ho : (o.val-e.val)%2=1 := by have := Fin.lt_def.mp hl;omega
    have hh := cd e o hl ho
    have hi : (0:ℤ)<2*(j.val:ℤ)+1-2*i.val := by have := Fin.lt_def.mp hl;omega
    have he : ((2*(j.val:ℤ)+1)-2*i.val).natAbs=o.val-e.val := by omega
    simpa [rawWeight,coupling,hl,hi,he,show i≤j by change i.val≤j.val;have := Fin.lt_def.mp hl;omega] using hh
  · have hl' : o<e := lt_of_le_of_ne (le_of_not_gt hl) hx.symm
    have ho : (e.val-o.val)%2=1 := by have := Fin.lt_def.mp hl';omega
    have hh := cd o e hl' ho
    have hi : ¬(0:ℤ)<2*(j.val:ℤ)+1-2*i.val := by have := Fin.lt_def.mp hl';omega
    have he : ((2*(j.val:ℤ)+1)-2*i.val).natAbs=e.val-o.val := by omega
    simpa [rawWeight,coupling,hl,hl',hi,he,show ¬i≤j by change ¬i.val≤j.val;have := Fin.lt_def.mp hl';omega] using congrArg Neg.neg hh

/-- Both parity blocks use the same coarse entry at twice the anchor gap. -/
private theorem parity_edge : ∀ (r : Fin 2) (i j a b : Fin 12),
    edge 12 (2*i.val+r) (2*j.val+r) a b = edge 6 i j a b := by native_decide

theorem central_signed {c : Fin 24 → Fin 48} (h : LegalWord c)
    (hd : ∀ i j, 12≤cellDepth (c i) (c j))
    (he : energy 6 ((finePath h).parity 0).entries)
    (ho : energy 6 ((finePath h).parity 1).entries)
    (X Y : Fin 24 → ℝ) (hv : inDisks X Y) :
    signed (fun i j => (rawWeight i j (c i) (c j):ℝ)) X Y ≤ 19902141 := by
  let W (i j : Fin 24) : ℝ := rawWeight i j (c i) (c j)
  have same (r : Fin 2) (i j : Fin 12) :
      let ix := fun k : Fin 12 => (⟨2*k.val+r.val,by omega⟩ : Fin 24)
      W (ix i) (ix j) = wordW 6 ((finePath h).parity r.val).entries i j := by
    intro ix
    have hw := (legal_weight_grids c h.step h.last h.first (ix i) (ix j)).2 (by have := hd (ix i) (ix j);omega)
    have val (k : Fin 12) : (((finePath h).parity r.val).entries)[k.val]! = (c (ix k)).val/4 := by
      simp only [BinPath.entries,getElem!_pos,Array.size_ofFn,k.isLt,Array.getElem_ofFn,BinPath.parity]
      rw [Nat.add_comm]
      exact congrArg (·/4) (finePath_at h (ix k))
    unfold wordW wordEntry
    rw [val i,val j]
    exact congrArg (fun z : ℤ => (z:ℝ)) (hw.trans (parity_edge r i j ⟨(c (ix i)).val/4,by omega⟩ ⟨(c (ix j)).val/4,by omega⟩))
  have ee (i j) : W (evenAnchor i) (evenAnchor j) = wordW 6 ((finePath h).parity 0).entries i j := same 0 i j
  have oo (i j) : W (oddAnchor i) (oddAnchor j) = wordW 6 ((finePath h).parity 1).entries i j := same 1 i j
  have eo (i j) : W (evenAnchor i) (oddAnchor j) = crossC i j := congrArg (fun z : ℤ => (z:ℝ)) (mixed_weight h hd i j)
  have oe (i j) : W (oddAnchor i) (evenAnchor j) = -crossC j i := by
    rw [←eo]
    have skew (k l) : W k l = -W l k := by
      rcases lt_trichotomy k l with hh|rfl|hh
      · simp [W,rawWeight,hh,not_lt_of_ge hh.le]
      · simp [W,rawWeight]
      · simp [W,rawWeight,hh,not_lt_of_ge hh.le]
    exact skew _ _
  let xe := X ∘ evenAnchor
  let xo := X ∘ oddAnchor
  let ye := Y ∘ evenAnchor
  let yo := Y ∘ oddAnchor
  have hb := join_parities he ho xe ye xo yo (fun i => hv _) (fun i => hv _)
  change signed W X Y ≤ _
  have swap : (∑ i,∑ j,xo i*(-crossC j i)*ye j) = -signed crossC ye xo := by
    rw [Finset.sum_comm]
    simp only [signed,←Finset.sum_neg_distrib]
    simp [signed,mul_comm,mul_left_comm,mul_assoc,Finset.sum_neg_distrib]
  unfold signed
  rw [parity_sum]
  simp_rw [parity_sum (fun j : Fin 24 => _ * W _ j * Y j)]
  simp only [ee,oo,eo,oe,Finset.sum_add_distrib]
  dsimp only [signed,xe,xo,ye,yo,Function.comp_apply] at hb swap
  rw [swap]
  let a := signed (wordW 6 ((finePath h).parity 0).entries) xe ye
  let b := signed (wordW 6 ((finePath h).parity 1).entries) xo yo
  let u := signed crossC xe yo
  let v := signed crossC ye xo
  change a+b+u-v ≤ 19902141 at hb
  change (a+u)+(-v+b) ≤ 19902141
  linarith only [hb]

end Frozen16
