import Frozen16CellMaps

namespace Frozen16
open Set

/-- At an integer height choose the adjacent bin toward the center. Either
choice is legal at the center itself. Reflection exchanges the choices. -/
def CenteredCell (z : ℝ) (b : Fin faBins) : Prop :=
  (b.val : ℝ) ≤ z ∧ z ≤ (b.val:ℝ)+1 ∧
  (z < faMid → z < (b.val:ℝ)+1) ∧ (faMid < z → (b.val:ℝ) < z)

def reflectBin (b : Fin faBins) : Fin faBins := ⟨faLastBin-b.val,by omega⟩

theorem reflect_centered {z : ℝ} {b : Fin faBins} (hb : CenteredCell z b) :
    CenteredCell (faBins-z) (reflectBin b) := by
  obtain ⟨hl,hu,hlo,hhi⟩ := hb
  unfold CenteredCell reflectBin
  simp only [Nat.cast_sub (show b.val ≤ faLastBin by omega),Nat.cast_ofNat]
  refine ⟨by linarith,by linarith,fun h => ?_,fun h => ?_⟩
  · linarith [hhi (by linarith)]
  · linarith [hlo (by linarith)]

private theorem exists_lower_cell {z : ℝ} (hz : 0 ≤ z) (hm : z ≤ faMid) :
    ∃ b, CenteredCell z b := by
  have hb : ⌊z⌋₊ < faBins := (Nat.floor_lt hz).2 (by norm_num;linarith)
  refine ⟨⟨⌊z⌋₊,hb⟩,Nat.floor_le hz,(Nat.lt_floor_add_one z).le,
    fun _ => Nat.lt_floor_add_one _,fun h => (not_lt_of_ge hm h).elim⟩

theorem exists_centered_cell {z : ℝ} (hz : z ∈ Icc 0 faBins) : ∃ b, CenteredCell z b := by
  by_cases hm : z ≤ faMid
  · exact exists_lower_cell hz.1 hm
  · obtain ⟨b,hb⟩ := exists_lower_cell (z := faBins-z) (sub_nonneg.mpr hz.2) (by linarith)
    exact ⟨_,by simpa only [sub_sub_cancel] using reflect_centered hb⟩

/-- Two compatible tie choices cannot increase a height step of two to
a bin step of three, even if both heights are grid lines. -/
theorem centered_step_le {z w : ℝ} {b c : Fin faBins}
    (hb : CenteredCell z b) (hc : CenteredCell w c) (hw : w ≤ z+faStride) :
    c.val ≤ b.val+faStride := by
  obtain ⟨bl,bu,blo,_⟩ := hb
  obtain ⟨cl,cu,_,chi⟩ := hc
  by_contra h
  have hg : (b.val:ℝ)+faNextStride ≤ (c.val:ℝ) := by exact_mod_cast (show b.val+faNextStride ≤ c.val by omega)
  by_cases hz : z < faMid
  · linarith [blo hz]
  · have hw' : faMid < w := by linarith
    linarith [chi hw']

/-- A closed bin chosen by this rule contains every open-bin membership
of the same height. Thus active derivatives keep their actual bin. -/
theorem centered_unique_open {z : ℝ} {b c : Fin faBins}
    (hb : CenteredCell z b) (hc : z ∈ Ioo (c.val:ℝ) (c.val+1)) : c = b := by
  have h₁ : (c.val:ℝ) < (b.val:ℝ)+1 := hc.1.trans_le hb.2.1
  have h₂ : (b.val:ℝ) < (c.val:ℝ)+1 := hb.1.trans_lt hc.2
  have h₃ : c.val < b.val+1 := by exact_mod_cast h₁
  have h₄ : b.val < c.val+1 := by exact_mod_cast h₂
  exact Fin.ext (by omega)

/-- A legal fine-grid word from an actual point. Its last step goes to
the reflected first label. The protected-distance hypotheses are not
needed for this direction of the estimate. -/
theorem physical_fine_profile {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    {h : ℝ} (hh : 0 < h) (per : Function.Periodic γ (faPeriod*h))
    (lip : LipschitzWith 1 γ) (x : M) :
    ∃ c : Fin faPairs → Fin faBins,
      (∀ i, CenteredCell (heightAt γ h i x) (c i)) ∧
      (∀ i j : Fin faPairs, j.val = i.val+1 →
        (c i).val ≤ (c j).val+faStride ∧ (c j).val ≤ (c i).val+faStride) ∧
      (c faLastPair).val ≤ (reflectBin (c 0)).val+faStride ∧
      (reflectBin (c 0)).val ≤ (c faLastPair).val+faStride := by
  let A (k : ℕ) := anchorCoordinate (γ (faStride*(k:ℝ)*h)) (γ (faStride*k*h+faBins*h)) x
  let z (k : ℕ) := A k/h+faMid
  have seg (t u : ℝ) (htu : t ≤ u) : dist (γ t) (γ u) ≤ u-t := by
    simpa [Real.dist_eq,abs_of_nonpos (sub_nonpos.mpr htu)] using lip.dist_le_mul t u
  have hr (k : ℕ) : z k ∈ Icc 0 faBins := by
    have ha := anchorCoordinate_abs (γ (faStride*(k:ℝ)*h)) (γ (faStride*k*h+faBins*h)) x
    have hd := seg (faStride*(k:ℝ)*h) (faStride*k*h+faBins*h) (by linarith)
    change |A k| ≤ _ at ha
    have hv : |A k| ≤ faMid*h := by linarith
    obtain ⟨hl,hu⟩ := abs_le.mp hv
    have h₁ : -faMid ≤ A k/h := (le_div_iff₀ hh).2 (by linarith)
    have h₂ : A k/h ≤ faMid := (div_le_iff₀ hh).2 hu
    change 0 ≤ A k/h+faMid ∧ A k/h+faMid ≤ faBins
    constructor <;> linarith
  have hs (k : ℕ) : z k ≤ z (k+1)+faStride ∧ z (k+1) ≤ z k+faStride := by
    have htime : faStride*((k+1:ℕ):ℝ)*h = faStride*k*h+faStride*h := by push_cast;ring
    have hA : |A k-A (k+1)| ≤ faStride*h := by
      unfold A
      rw [htime]
      apply anchorCoordinate_step
      · linarith only [seg (faStride*k*h) (faStride*k*h+faStride*h) (by linarith)]
      · linarith only [seg (faStride*k*h+faBins*h) (faStride*k*h+faStride*h+faBins*h) (by linarith)]
    have hv : |(A k-A (k+1))/h| ≤ faStride := by
      rw [abs_div,abs_of_pos hh]; exact (div_le_iff₀ hh).2 hA
    rw [sub_div] at hv
    rcases abs_le.mp hv with ⟨hl,hu⟩
    dsimp only [z];constructor <;> linarith
  have hlast : z faPairs = faBins-z 0 := by
    have hγ : γ (faPeriod*h) = γ 0 := by simpa using per 0
    have href : A faPairs = -A 0 := by
      dsimp [A,anchorCoordinate]
      norm_num
      rw [show faBins*h+faBins*h=faPeriod*h by ring,hγ]
      ring
    dsimp only [z];rw [href,neg_div];ring
  choose c hc using fun i : Fin faPairs => exists_centered_cell (hr i.val)
  refine ⟨c,hc,?_,?_⟩
  · intro i j hij
    have s := hs i.val
    rw [← hij] at s
    exact ⟨centered_step_le (hc j) (hc i) s.1,centered_step_le (hc i) (hc j) s.2⟩
  · have endcell : CenteredCell (z faPairs) (reflectBin (c 0)) := by
      rw [hlast]; exact reflect_centered (hc 0)
    exact ⟨centered_step_le endcell (hc faLastPair) (hs faLastPair).1,
      centered_step_le (hc faLastPair) endcell (hs faLastPair).2⟩

end Frozen16
