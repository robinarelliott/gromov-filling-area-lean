import Frozen16BoundaryIntegral
namespace Frozen16
open Set MeasureTheory
open scoped NNReal
section
variable {M : Type*} [PseudoMetricSpace M]

private theorem lip_scale {f : M → ℝ} {K : ℝ≥0} (hf : LipschitzWith K f) (c : ℝ) :
    ∃ L : ℝ≥0, LipschitzWith L (fun x => c*f x) :=
  ⟨_,((c • ContinuousLinearMap.id ℝ ℝ).lipschitz.comp hf)⟩

private theorem lip_sum {ι : Type*} [DecidableEq ι] (s : Finset ι) (f : ι → M → ℝ)
    (hf : ∀ i, ∃ K : ℝ≥0, LipschitzWith K (f i)) :
    ∃ K : ℝ≥0, LipschitzWith K (fun x => ∑ i ∈ s, f i x) := by
  induction s using Finset.induction_on with
  | empty => simpa using (show ∃ K : ℝ≥0, LipschitzWith K (fun _ : M => (0:ℝ)) from ⟨_,LipschitzWith.const _⟩)
  | insert i s hi ih =>
    obtain ⟨K,hK⟩ := hf i
    obtain ⟨L,hL⟩ := ih
    exact ⟨_,by simpa [Finset.sum_insert hi] using hK.add hL⟩

theorem fiberPotential_lipschitz (γ : ℝ → M) (h : ℝ) (i : Fin faPairs) (a : Fin faBins) :
    ∃ K : ℝ≥0, LipschitzWith K (fiberPotential γ h i a) := by
  have hH (j : Fin faPairs) : ∃ K : ℝ≥0, LipschitzWith K (heightAt γ h j) := by
    obtain ⟨K,hK⟩ := lip_scale (anchorCoordinate_lipschitz (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))) h⁻¹
    refine ⟨K,?_⟩
    change LipschitzWith K (fun x => anchorCoordinate _ _ x / h+faMid)
    simpa only [div_eq_inv_mul,add_zero] using hK.add (LipschitzWith.const (faMid:ℝ))
  have hw (j : Fin faPairs) (b : Fin faBins) :
      ∃ L : ℝ≥0, LipschitzWith L (fun x => (rawWeight i j a b : ℝ)*pulse b (heightAt γ h j x)) := by
    obtain ⟨K,hK⟩:=hH j
    have hd:=hK.add (LipschitzWith.const (-(b.val:ℝ)))
    have hp : LipschitzWith K (fun x => pulse b (heightAt γ h j x)) := by
      simpa [pulse,sub_eq_add_neg] using ((hd.const_min 1).const_max 0)
    exact lip_scale hp _
  obtain ⟨K,hK⟩ := lip_sum Finset.univ _ (fun j => lip_sum Finset.univ _ (hw j))
  exact lip_scale hK (h/2048)

noncomputable def levelLo (a : Fin faBins) (h : ℝ) := ((a.val:ℝ)-faMid)*h
noncomputable def levelHi (a : Fin faBins) (h : ℝ) := ((a.val:ℝ)-faMid+1)*h

noncomputable def cellMap (γ : ℝ → M) (h : ℝ) (i : Fin faPairs) (a : Fin faBins) (x : M) : ℂ :=
  ⟨max (levelLo a h) (min (levelHi a h) (anchorCoordinate (γ (faStride*i.val*h)) (γ (faStride*i.val*h+faBins*h)) x)),
    fiberPotential γ h i a x⟩

theorem cellMap_lipschitz (γ : ℝ → M) (h : ℝ) (i : Fin faPairs) (a : Fin faBins) :
    ∃ K : ℝ≥0, LipschitzWith K (cellMap γ h i a) := by
  obtain ⟨K,hK⟩:=fiberPotential_lipschitz γ h i a
  have hX:=((anchorCoordinate_lipschitz (γ (faStride*i.val*h)) (γ (faStride*i.val*h+faBins*h))).const_min (levelHi a h)).const_max (levelLo a h)
  exact ⟨_,Complex.equivRealProdCLM.symm.toContinuousLinearMap.lipschitz.comp (hX.prodMk hK)⟩
theorem quarter_protected (γ : ℝ → M) (h : ℝ) (per : Function.Periodic γ (faPeriod*h))
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h)
    (i : Fin faPairs) : dist (γ (faStride*i.val*h+faMid*h)) (γ (faStride*i.val*h+faMid*h+faBins*h))=faBins*h := by
  by_cases hi : i.val<faHalfPairs
  · let j : Fin faPairs := ⟨i.val+faHalfPairs,by omega⟩
    have he : faStride*(j.val:ℝ)*h=faStride*i.val*h+faMid*h := by dsimp [j];push_cast;ring
    simpa only [he] using prot j
  · let j : Fin faPairs := ⟨i.val-faHalfPairs,by omega⟩
    have he : faStride*(j.val:ℝ)*h=faStride*i.val*h-faMid*h := by
      dsimp [j];rw [Nat.cast_sub (show faHalfPairs ≤ i.val by omega)];push_cast;ring
    have hx := prot j
    rw [he] at hx
    rw [show faStride*(i.val:ℝ)*h+faMid*h+faBins*h=(faStride*i.val*h-faMid*h)+faPeriod*h by ring,per,dist_comm]
    convert hx using 2 <;> congr 1 <;> ring

theorem gap_continuous (γ : ℝ → M) (h : ℝ) (hg : Continuous γ) (i : Fin faPairs) (a : Fin faBins) :
    Continuous (boundaryGap γ h i a) := by
  obtain ⟨_,hK⟩:=fiberPotential_lipschitz γ h i a
  exact (hK.continuous.comp (hg.comp (show Continuous (fun t : ℝ => (faStride*i.val+faMid)*h-t) by fun_prop))).sub
    (hK.continuous.comp (hg.comp (show Continuous (fun t : ℝ => (faStride*i.val+faThreeQuarters)*h+t) by fun_prop)))

theorem absolute_boundary_lower (γ : ℝ → M)
    (per : Function.Periodic γ (faPeriod*halfStep)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*halfStep)) (γ (faStride*j.val*halfStep+faBins*halfStep))=faBins*halfStep) :
    ENNReal.ofReal (2*(faActionNum/faActionDen : ℝ)*Real.pi^2) ≤
    ∑ i : Fin faPairs, ∑ a : Fin faBins, ∫⁻ t in Ioo (levelLo a halfStep) (levelHi a halfStep),
      ENNReal.ofReal |boundaryGap γ halfStep i a t| := by
  let P (i : Fin faPairs) (a : Fin faBins) := ∫ t in levelLo a halfStep..levelHi a halfStep,
    |boundaryGap γ halfStep i a t|
  have hh : 0<halfStep := by unfold halfStep;positivity
  have hab (a : Fin faBins) : levelLo a halfStep ≤ levelHi a halfStep := by
    unfold levelLo levelHi; apply mul_le_mul_of_nonneg_right _ hh.le; linarith
  have hp (i a) : 0≤P i a := intervalIntegral.integral_nonneg_of_forall (hab a) (fun _ => abs_nonneg _)
  have hs := physical_boundary_action γ per lip prot
  have hle : (∑ i : Fin faPairs,∑ a : Fin faBins,
        ∫ t in levelLo a halfStep..levelHi a halfStep, boundaryGap γ halfStep i a t) ≤ ∑ i,∑ a,P i a :=
    Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun a _ =>
      intervalIntegral.integral_mono (hab a) ((gap_continuous γ _ lip.continuous i a).intervalIntegrable _ _)
        ((gap_continuous γ _ lip.continuous i a).abs.intervalIntegrable _ _) (fun t => le_abs_self _)
  have hreal : 2*(faActionNum/faActionDen : ℝ)*Real.pi^2 ≤ ∑ i,∑ a,P i a := by
    unfold levelLo levelHi at hle; linarith only [hs,hle]
  apply (ENNReal.ofReal_le_ofReal hreal).trans_eq
  rw [ENNReal.ofReal_sum_of_nonneg (fun i _ => Finset.sum_nonneg (fun a _ => hp i a))]
  apply Finset.sum_congr rfl; intro i _
  rw [ENNReal.ofReal_sum_of_nonneg (fun a _ => hp i a)]
  apply Finset.sum_congr rfl; intro a _
  dsimp only [P]
  rw [intervalIntegral.integral_of_le (hab a),integral_Ioc_eq_integral_Ioo]
  apply ofReal_integral_eq_lintegral_ofReal
  · exact (gap_continuous γ _ lip.continuous i a).abs.integrableOn_Icc.mono_set Ioo_subset_Icc_self
  · exact Filter.Eventually.of_forall (fun t => abs_nonneg _)

end
end Frozen16
