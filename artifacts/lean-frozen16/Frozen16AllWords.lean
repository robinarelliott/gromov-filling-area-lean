import Frozen16DepthFamilies
import Frozen16CentralWord
namespace Frozen16

private theorem fine_edge (i j : Fin 24) (a b : Fin 48) :
    edge 48 i j a b = rawWeight i j a b := by
  rcases lt_trichotomy i j with hl|rfl|hl
  · simp [edge,cell,rawWeight,hl,Fin.lt_def.mp hl]
  · simp [edge,cell,rawWeight]
  · simp [edge,cell,rawWeight,hl,not_lt_of_ge hl.le,Fin.lt_def.mp hl,not_lt_of_ge (Fin.lt_def.mp hl).le]

/-- Every legal finest-grid word satisfies the signed norm bound. -/
theorem signed_word_budget_24 : SignedWordBudget := by
  intro c hs hlast hfirst X Y hv
  let h : LegalWord c := ⟨hs,hlast,hfirst⟩
  let p := finePath h
  obtain ⟨g,hg,hm⟩ := p.minimum (by decide)
  have pairDepth (i j : Fin 24) : p.val g ≤ cellDepth (c i) (c j) := by
    have hf (k : Fin 24) : p.val k=(c k).val := finePath_at h k
    have hb (k : Fin 24) : p.val (k.val+24)=47-(c k).val := by rw [p.flip,hf]
    unfold cellDepth
    exact le_min (le_min (hf i ▸ hm i.val) (hf j ▸ hm j.val))
      (le_min (hb i ▸ hm (i.val+24)) (hb j ▸ hm (j.val+24)))
  let W (i j : Fin 24) : ℝ := rawWeight i j (c i) (c j)
  change signed W X Y ≤ _
  have bound {t : ℕ} (hn : width t=24) (ht : t≠6) (q : Array ℕ)
      (he : energy t q) (hw : ∀ i j : Fin (width t),
        wordW t q i j = W (Fin.cast hn i) (Fin.cast hn j)) :
      signed W X Y ≤ 19902141 := by
    have hh := he (X ∘ Fin.cast hn) (Y ∘ Fin.cast hn) (fun i => hv _)
    simp only [credit,if_neg ht,quad,mul_zero,zero_mul,Finset.sum_const_zero,add_zero] at hh
    have hsign : signed (wordW t q) (X ∘ Fin.cast hn) (Y ∘ Fin.cast hn) = signed W X Y := by
      unfold signed
      simp only [hw,Function.comp_apply]
      let e := finCongr hn
      calc
        _ = ∑ i : Fin (width t), ∑ j : Fin 24, X (e i)*W (e i) j*Y j := Finset.sum_congr rfl fun i _ => e.sum_comp _
        _ = _ := e.sum_comp (fun i => ∑ j : Fin 24, X i*W i j*Y j) 
    rw [hsign] at hh
    linarith
  by_cases h₄ : p.val g<4
  · apply bound (t:=48) rfl (by decide) _ (outer_energy p g hg hm h₄)
    intro i j
    have val (k : Fin 24) : p.entries[k.val]! = (c k).val := by
      simp [p,BinPath.entries,getElem!_pos,k.isLt]
    unfold wordW wordEntry
    rw [val i,val j]
    change (edge 48 i j (c i) (c j) : ℝ) = (rawWeight i j (c i) (c j) : ℝ)
    apply congrArg (fun z : ℤ => (z:ℝ))
    exact fine_edge i j (c i) (c j)
  by_cases h₆ : p.val g<6
  · let u := p.half (m:=24) (by decide)
    apply bound (t:=24) rfl (by decide) _ (unit_energy p g hg hm (by omega) h₆)
    intro i j
    have val (k : Fin 24) : u.entries[k.val]! = (c k).val/2 := by
      simp [p,u,BinPath.entries,BinPath.half,getElem!_pos,k.isLt]
    unfold wordW wordEntry
    rw [val i,val j]
    exact congrArg (fun z : ℤ => (z:ℝ)) ((legal_weight_grids c hs hlast hfirst i j).1 (by have := pairDepth i j;omega)).symm
  by_cases h₁₂ : p.val g<12
  · let q := (p.half (m:=24) (by decide)).half (m:=12) (by decide)
    apply bound (t:=12) rfl (by decide) _ (coarse_energy p g hg hm (by omega) h₁₂)
    intro i j
    have val (k : Fin 24) : q.entries[k.val]! = (c k).val/4 := by
      simp [p,q,BinPath.entries,BinPath.half,getElem!_pos,k.isLt,Nat.div_div_eq_div_mul]
    unfold wordW wordEntry
    rw [val i,val j]
    exact congrArg (fun z : ℤ => (z:ℝ)) ((legal_weight_grids c hs hlast hfirst i j).2 (by have := pairDepth i j;omega)).symm
  · have hd (k) : 12≤p.val k := by have := hm k;omega
    exact central_signed h (fun i j => le_trans (by omega : 12≤p.val g) (pairDepth i j))
      (parity_energy p hd 0) (parity_energy p hd 1) X Y hv

theorem fine_word_budget : FineWordBudget := fine_word_budget_of_signed signed_word_budget_24

end Frozen16
#print axioms Frozen16.fine_word_budget
