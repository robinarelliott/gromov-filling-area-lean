import Filling96Outer

open scoped BigOperators
namespace Frozen16.Certificate96
open Certificate

def nextIndex (i : Fin 96) : Fin 96 := if h : i.val < 95 then ⟨i.val+1, by omega⟩ else 0
def nextWord (c : Fin 96 → Fin 96) (i : Fin 96) :=
  if i.val < 95 then c (nextIndex i) else reflectBin (c 0)
def wrapSign (i : Fin 96) : ℤ := if i.val < 95 then 1 else -1

private theorem skew (i j : Fin 96) (a b : Fin 96) : rawWeight j i b a = -rawWeight i j a b := by
  rcases lt_trichotomy i j with h|rfl|h
  · simp [rawWeight,h,not_lt_of_ge h.le]
  · simp [rawWeight]
  · simp [rawWeight,h,not_lt_of_ge h.le]

/-- Rotation past the last anchor swaps the order and reflects its label. -/
private theorem wrap_entry : ∀ i : Fin 96, i.val < 95 → ∀ a b : Fin 96,
    rawWeight i 95 a (reflectBin b) = -rawWeight (nextIndex i) 0 a b := by native_decide

private theorem interior_entry (i j : Fin 96) (hi : i.val < 95) (hj : j.val < 95) (a b : Fin 96) :
    rawWeight i j a b = rawWeight (nextIndex i) (nextIndex j) a b := by
  simp only [rawWeight,nextIndex,dif_pos hi,dif_pos hj,Fin.lt_def,Nat.add_lt_add_iff_right,Nat.add_sub_add_right]

private theorem next_entry (c : Fin 96 → Fin 96) (i j : Fin 96) :
    wordWeight (nextWord c) i j = wrapSign i * wrapSign j * wordWeight c (nextIndex i) (nextIndex j) := by
  by_cases hi : i.val < 95 <;> by_cases hj : j.val < 95
  · simpa [wordWeight,nextWord,wrapSign,hi,hj] using interior_entry i j hi hj (c (nextIndex i)) (c (nextIndex j))
  · have he : j=95 := Fin.ext (by change j.val=95; omega)
    subst j; simpa [wordWeight,nextWord,wrapSign,hi,show nextIndex 95 = 0 by decide] using wrap_entry i hi (c (nextIndex i)) (c 0)
  · have he : i=95 := Fin.ext (by change i.val=95; omega)
    subst i
    simp only [wordWeight,nextWord,wrapSign,hj,if_pos,show ¬(95 : Fin 96).val < 95 by decide,
      if_false,show nextIndex 95 = 0 by decide,neg_mul,one_mul]
    rw [skew j 95,wrap_entry j hj,skew 0 (nextIndex j)]; ring
  · have he : i=j := Fin.ext (by omega)
    subst j; simp [wordWeight,rawWeight]

theorem bound_of_shift {c : Fin 96 → Fin 96} (hc : wordBound (nextWord c)) : wordBound c := by
  let e := Equiv.ofBijective nextIndex (by native_decide : Function.Bijective nextIndex)
  let s (i : Fin 96) : ℝ := wrapSign i
  have hs (i) : s i ^ 2 = 1 := by dsimp [s,wrapSign]; split <;> norm_num
  intro x y hd
  let X i := s i * x (e i)
  let Y i := s i * y (e i)
  have h := hc X Y (fun i => by simpa [X,Y,mul_pow,hs] using hd (e i))
  have eq : signed (fun i j => (wordWeight (nextWord c) i j : ℝ)) X Y =
      signed (fun i j => (wordWeight c i j : ℝ)) x y := by
    unfold signed
    trans ∑ i, ∑ j, x (e i)*(wordWeight c (e i) (e j):ℝ)*y (e j)
    · apply Finset.sum_congr rfl; intro i _
      apply Finset.sum_congr rfl; intro j _
      dsimp only
      rw [next_entry,Int.cast_mul,Int.cast_mul]
      change (s i*x (e i))*(s i*s j*(wordWeight c (e i) (e j):ℝ))*(s j*y (e j)) = _
      linear_combination (x (e i)*(wordWeight c (e i) (e j):ℝ)*y (e j)) *
        ((s j)^2*(hs i)+(hs j))
    · trans ∑ i, ∑ j, x (e i)*(wordWeight c (e i) j:ℝ)*y j
      · exact Finset.sum_congr rfl fun i _ => e.sum_comp (fun j => x (e i)*(wordWeight c (e i) j:ℝ)*y j)
      · exact e.sum_comp (fun i => ∑ j, x i*(wordWeight c i j:ℝ)*y j)
  rwa [eq] at h

def Legal96 (c : Fin 96 → Fin 96) : Prop :=
  (∀ i j : Fin 96, j.val=i.val+1 →
    (c i).val ≤ (c j).val+1 ∧ (c j).val ≤ (c i).val+1) ∧
  (c 95).val ≤ (reflectBin (c 0)).val+1 ∧ (reflectBin (c 0)).val ≤ (c 95).val+1

private theorem reflect_near (a b : Fin 96)
    (h : a.val ≤ b.val+1 ∧ b.val ≤ a.val+1) :
    (reflectBin a).val ≤ (reflectBin b).val+1 ∧ (reflectBin b).val ≤ (reflectBin a).val+1 := by
  simp only [reflectBin]; have := a.isLt; have := b.isLt; omega

private theorem legal_shift {c} (h : Legal96 c) : Legal96 (nextWord c) := by
  obtain ⟨step,last,first⟩ := h
  constructor
  · intro i j hj
    have hi : i.val < 95 := by omega
    by_cases hj' : j.val < 95
    · simpa only [nextWord,if_pos hi,if_pos hj'] using
        step (nextIndex i) (nextIndex j) (by simp only [nextIndex,dif_pos hi,dif_pos hj']; omega)
    · have hn : nextIndex i = 95 := Fin.ext (by simp [nextIndex,hi]; omega)
      simpa only [nextWord,if_neg hj',if_pos hi,hn] using And.intro last first
  · have he := reflect_near _ _ (step 0 1 (by decide))
    exact he

private theorem reflected_table : ∀ d a b : Fin 96,
    certificateTable[(d.val*96+(reflectBin a).val)*96+(reflectBin b).val]! =
    certificateTable[(d.val*96+a.val)*96+b.val]! := by native_decide

private theorem flipped_entry (c : Fin 96 → Fin 96) (i j : Fin 96) :
    wordWeight (reflectBin ∘ c) i j = wordWeight c i j := by
  have eq (d : ℕ) (hd : d < 96) (a b : Fin 96) := reflected_table ⟨d,hd⟩ a b
  unfold wordWeight rawWeight
  simp only [Function.comp_apply]
  split_ifs
  · exact eq _ (by omega) _ _
  · rw [eq _ (by omega)]
  · rfl

private theorem flip_flip (a : Fin 96) : reflectBin (reflectBin a) = a := by
  apply Fin.ext; simp [reflectBin]; omega

private theorem legal_flip {c} (h : Legal96 c) : Legal96 (reflectBin ∘ c) := by
  refine ⟨fun i j hij => reflect_near _ _ (h.1 i j hij), ?_⟩
  simpa only [Function.comp_apply] using reflect_near _ _ h.2

/-- A root at any anchor can be moved to the first anchor without changing the norm. -/
theorem all_endpoint_words
    (base : ∀ c, Legal96 c → (c 0).val = 0 → wordBound c)
    (c : Fin 96 → Fin 96) (h : Legal96 c)
    (touch : ∃ i, (c i).val = 0 ∨ (c i).val = 95) : wordBound c := by
  have zero (k : ℕ) : ∀ (v : Fin 96 → Fin 96) (i : Fin 96), i.val=k →
      Legal96 v → (v i).val=0 → wordBound v := by
    induction k with
    | zero =>
      intro v i hi hl hv
      have he : i=0 := Fin.ext hi
      exact base v hl (he ▸ hv)
    | succ k ih =>
      intro v i hi hl hv
      let j : Fin 96 := ⟨k,by omega⟩
      have hj : j.val < 95 := by dsimp [j];omega
      have eq : nextIndex j = i := Fin.ext (by simp [nextIndex,hj,j,hi])
      apply bound_of_shift
      apply ih _ j rfl (legal_shift hl)
      simpa only [nextWord,if_pos hj,eq] using hv
  obtain ⟨i,hi|hi⟩ := touch
  · exact zero i.val c i rfl h hi
  · have hf : ((reflectBin ∘ c) i).val = 0 := by simp [reflectBin,hi]
    have hb := zero i.val _ i rfl (legal_flip h) hf
    intro x y hu
    simpa only [flipped_entry] using hb x y hu

end Frozen16.Certificate96
