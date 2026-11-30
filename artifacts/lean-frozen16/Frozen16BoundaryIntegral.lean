import Frozen16AnchorInterpolation
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
namespace Frozen16
open MeasureTheory Set
open scoped BigOperators Interval

/-- The paper's fiber potential in physical units; each clipped coordinate
has height h and each integer weight is measured in units of 1/2048. -/
noncomputable def fiberPotential {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    (h : ℝ) (i : Fin faPairs) (a : Fin faBins) (x : M) : ℝ :=
  h/2048 * ∑ j : Fin faPairs, ∑ b : Fin faBins, (rawWeight i j a b : ℝ)*pulse b (heightAt γ h j x)

noncomputable def boundaryGap {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    (h : ℝ) (i : Fin faPairs) (a : Fin faBins) (t : ℝ) : ℝ :=
  fiberPotential γ h i a (γ ((faStride*i.val+faMid)*h-t)) -
  fiberPotential γ h i a (γ ((faStride*i.val+faThreeQuarters)*h+t))

theorem branch_parameters (i : Fin faPairs) (a : Fin faBins) (u h : ℝ) :
    let t := ((a.val:ℝ)-faMid+u)*h
    (faStride*i.val+faMid)*h-t=branchArg true i a u*h ∧
    (faStride*i.val+faThreeQuarters)*h+t=branchArg false i a u*h := by
  have ha:=a.isLt
  simp only [branchArg, branchPos, if_true, if_false, Bool.false_eq_true, Nat.cast_sub (show a.val≤faBins+faStride*i.val by omega),
    Nat.cast_sub (show a.val+1≤faBins+faStride*i.val by omega)]
  push_cast
  constructor <;> ring

theorem endpoint_real (i : Fin faPairs) (a : Fin faBins) (q : ℕ) :
    (endpointDifference i a q : ℝ) =
    ∑ j : Fin faPairs, ∑ b : Fin faBins, (rawWeight i j a b : ℝ)*
      (mark b (traceHeight (branchPos true i q) j)-mark b (traceHeight (branchPos false i q) j)) := by
  unfold endpointDifference
  push_cast
  apply Finset.sum_congr rfl; intro j _
  apply Finset.sum_congr rfl; intro b _
  simp only [mark,branchPos,if_true,if_false,Bool.false_eq_true]

theorem boundaryGap_affine {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    {h : ℝ} (hh : 0<h) (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h)
    (i : Fin faPairs) (a : Fin faBins) {u : ℝ} (hu : 0≤u) (hv : u≤1) :
    boundaryGap γ h i a (((a.val:ℝ)-faMid+u)*h) =
    h/2048*((1-u)*(endpointDifference i a a.val : ℝ)+u*(endpointDifference i a (a.val+1) : ℝ)) := by
  obtain ⟨h1,h2⟩ := branch_parameters i a u h
  unfold boundaryGap; rw [h1,h2]
  simp only [fiberPotential,branch_pulse γ hh per lip prot _ _ _ _ _ hu hv,
    endpoint_real,←mul_sub,Finset.mul_sum,←Finset.sum_sub_distrib,←Finset.sum_add_distrib]
  apply Finset.sum_congr rfl; intro j _
  apply Finset.sum_congr rfl; intro b _
  ring

theorem integral_affine (A B : ℝ) :
    (∫ u in (0:ℝ)..1, (1-u)*A+u*B)=(A+B)/2 := by
  have he : (fun u : ℝ => (1-u)*A+u*B)=(fun u => A+(B-A)*u) := by funext u;ring
  rw [he,intervalIntegral.integral_add (continuous_const.intervalIntegrable 0 1)
    ((show Continuous (fun u : ℝ => (B-A)*u) by fun_prop).intervalIntegrable 0 1)]
  rw [intervalIntegral.integral_const,intervalIntegral.integral_const_mul,integral_id]
  simp;ring

theorem rescale_cell (f : ℝ → ℝ) (v h : ℝ) :
    (∫ t in v*h..(v+1)*h, f t) = h * ∫ u in (0:ℝ)..1, f ((v+u)*h) := by
  have q:=intervalIntegral.integral_comp_add_left (fun t : ℝ => f (t*h)) v (a:=0) (b:=1)
  simp only [add_zero] at q
  rw [q]; exact (intervalIntegral.smul_integral_comp_mul_right (a:=v) (b:=v+1) f h).symm

theorem cell_boundary_integral {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    {h : ℝ} (hh : 0<h) (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h)
    (i : Fin faPairs) (a : Fin faBins) :
    (∫ t in ((a.val:ℝ)-faMid)*h..((a.val:ℝ)-faMid+1)*h, boundaryGap γ h i a t) =
    h^2/4096 * ((endpointDifference i a a.val : ℝ)+endpointDifference i a (a.val+1)) := by
  rw [rescale_cell]
  have he := intervalIntegral.integral_congr (μ:=volume) (a:=(0:ℝ)) (b:=1)
    (f:=fun u => boundaryGap γ h i a ((a.val-faMid+u)*h))
    (g:=fun u => h/2048*((1-u)*(endpointDifference i a a.val : ℝ)+u*(endpointDifference i a (a.val+1) : ℝ)))
    (by intro u hu; rw [uIcc_of_le zero_le_one] at hu
        exact boundaryGap_affine γ hh per lip prot i a hu.1 hu.2)
  rw [he,intervalIntegral.integral_const_mul,integral_affine];ring

theorem summed_boundary_integral {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    {h : ℝ} (hh : 0<h) (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h) :
    (∑ i : Fin faPairs, ∑ a : Fin faBins,
      ∫ t in ((a.val:ℝ)-faMid)*h..((a.val:ℝ)-faMid+1)*h, boundaryGap γ h i a t)/2 =
      (certificateActionSum : ℝ)*h^2/4096 := by
  have hz := congrArg (fun z : ℤ => (z : ℝ)) boundary_trapezoids
  push_cast at hz
  simp_rw [cell_boundary_integral γ hh per lip prot,← Finset.mul_sum]
  rw [hz];ring

noncomputable def halfStep : ℝ := Real.pi/faBins

theorem physical_boundary_action {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    (per : Function.Periodic γ (faPeriod*halfStep)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*halfStep)) (γ (faStride*j.val*halfStep+faBins*halfStep))=faBins*halfStep) :
    (∑ i : Fin faPairs, ∑ a : Fin faBins, ∫ t in ((a.val:ℝ)-faMid)*halfStep..((a.val:ℝ)-faMid+1)*halfStep,
      boundaryGap γ halfStep i a t)/2 = (faActionNum/faActionDen : ℝ)*Real.pi^2 := by
  rw [summed_boundary_integral γ (by unfold halfStep; positivity) per lip prot]
  have hz : certificateActionSum=faExpectedSum := rfl
  rw [hz]; unfold halfStep; push_cast; ring

end Frozen16

