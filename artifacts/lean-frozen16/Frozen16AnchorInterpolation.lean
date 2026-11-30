import Frozen16BoundaryTrapezoids
import Frozen16DistanceCoordinates
namespace Frozen16
open scoped BigOperators
open Set MeasureTheory

/-- Distances in units of one distance bin. -/
noncomputable def heightAt {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    (h : ℝ) (j : Fin faPairs) (x : M) :=
  anchorCoordinate (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h)) x / h + faMid

theorem grid_height {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M)
    {h : ℝ} (hh : 0<h) (period : Function.Periodic γ (faPeriod*h))
    (lip : LipschitzWith 1 γ) (j : Fin faPairs)
    (prot : dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h) (s : ℕ) :
    heightAt γ h j (γ (s*h))=traceHeight s j := by
  let n := s+faPeriod-faStride*j.val
  let k := n%faPeriod
  have hj := j.isLt
  have hn : faStride*j.val+n=s+faPeriod := by dsimp [n];omega
  have hk : k<faPeriod := Nat.mod_lt _ (by decide)
  have he : s+faPeriod = faStride*j.val+k+(n/faPeriod)*faPeriod := by have := Nat.mod_add_div n faPeriod; dsimp [k];omega
  have hc : ((s:ℝ)+faPeriod)*h=(faStride*j.val*h+(k:ℝ)*h)+(n/faPeriod:ℕ) • (faPeriod*h) := by
    have hz := congrArg (fun m : ℕ => (m:ℝ)) he
    push_cast at hz
    rw [nsmul_eq_mul]; linear_combination hz*h
  have hγ : γ (s*h)=γ (faStride*j.val*h+k*h) := by
    calc
      _ = γ (((s:ℝ)+faPeriod)*h) := by rw [add_mul,period]
      _ = _ := by rw [hc,period.nsmul]
  have hper : Function.Periodic γ (2*(faBins*h)) := by convert period using 1; ring
  rw [hγ]; unfold heightAt traceHeight
  change _ = ((faBins-min k (faPeriod-k):ℕ):ℝ)
  by_cases hl : k ≤ faBins
  · rw [min_eq_left (by omega : k ≤ faPeriod-k),Nat.cast_sub hl]
    have ht := (anchorCoordinate_trace γ (faStride*j.val*h) (faBins*h) hper lip prot (k*h)
      (by positivity) (by nlinarith [show (k:ℝ)≤faBins by exact_mod_cast hl])).1
    rw [ht]; field_simp; ring
  · have hAboveMidpoint : faBins≤k := by omega
    have hWithinPeriod : k≤faPeriod := hk.le
    rw [min_eq_right (by omega : faPeriod-k≤k),Nat.cast_sub (by omega : faPeriod-k≤faBins),Nat.cast_sub hWithinPeriod]
    have ht := (anchorCoordinate_trace γ (faStride*j.val*h) (faBins*h) hper lip prot ((k-faBins:ℝ)*h)
      (by apply mul_nonneg _ hh.le; exact sub_nonneg.mpr (by exact_mod_cast hAboveMidpoint))
      (by nlinarith [show (k:ℝ)≤faPeriod by exact_mod_cast hWithinPeriod])).2
    rw [show faStride*j.val*h+faBins*h+((k:ℝ)-faBins)*h=faStride*j.val*h+k*h by ring] at ht
    rw [ht];field_simp;ring

noncomputable def pulse (b : ℕ) (x : ℝ) := max 0 (min 1 (x-b))
def mark (b u : ℕ) : ℝ := if b<u then 1 else 0

/-- Between adjacent integral heights the graph never crosses a clipping
threshold in the open segment. The Lipschitz bounds force the interpolation. -/
theorem pulse_on_step {A B b : ℕ} {u z : ℝ} (hu : 0≤u) (hu' : u≤1)
    (hstep : B=A+1 ∨ A=B+1) (ha : |z-A|≤u) (hb : |z-B|≤1-u) :
    pulse b z = (1-u)*mark b A+u*mark b B := by
  obtain ⟨h1,h2⟩ := abs_le.mp ha
  obtain ⟨h3,h4⟩ := abs_le.mp hb
  rcases hstep with h|h
  · subst B; push_cast at h3 h4
    have hz : z=(A:ℝ)+u := by linarith
    rcases lt_trichotomy b A with h|h|h
    · have ht : (b:ℝ)+1≤A := by exact_mod_cast (show b+1≤A by omega)
      simp [pulse,mark,h,show b<A+1 by omega,min_eq_left (by linarith : 1≤z-b)]
    · subst b
      rw [pulse,min_eq_right (by linarith),max_eq_right (by linarith)]
      simp [mark,hz]
    · have ht : (A:ℝ)+1≤b := by exact_mod_cast (show A+1≤b by omega)
      simp [mark,not_lt_of_ge h.le,show ¬b<A+1 by omega,pulse,min_eq_right (by linarith : z-b≤1),max_eq_left (by linarith : z-b≤0)]
  · subst A; push_cast at h1 h2
    have hz : z=(B:ℝ)+1-u := by linarith
    rcases lt_trichotomy b B with h|h|h
    · have ht : (b:ℝ)+1≤B := by exact_mod_cast (show b+1≤B by omega)
      simp [pulse,mark,h,show b<B+1 by omega,min_eq_left (by linarith : 1≤z-b)]
    · subst b
      rw [pulse,min_eq_right (by linarith),max_eq_right (by linarith)]
      simp [mark,hz] <;> ring
    · have ht : (B:ℝ)+1≤b := by exact_mod_cast (show B+1≤b by omega)
      simp [mark,not_lt_of_ge h.le,show ¬b<B+1 by omega,pulse,min_eq_right (by linarith : z-b≤1),max_eq_left (by linarith : z-b≤0)]

theorem height_change {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M) {h : ℝ}
    (hh : 0<h) (lip : LipschitzWith 1 γ) (j : Fin faPairs) (s t : ℝ) :
    |heightAt γ h j (γ (s*h))-heightAt γ h j (γ (t*h))| ≤ |s-t| := by
  let F := anchorCoordinate (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))
  have h1 := (anchorCoordinate_lipschitz (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))).dist_le_mul (γ (s*h)) (γ (t*h))
  have h2 := lip.dist_le_mul (s*h) (t*h)
  change |F (γ (s*h))/h+faMid-(F (γ (t*h))/h+faMid)| ≤ _
  rw [show F (γ (s*h))/h+faMid-(F (γ (t*h))/h+faMid)=(F (γ (s*h))-F (γ (t*h)))/h by ring,abs_div,abs_of_pos hh,div_le_iff₀ hh]
  simp only [NNReal.coe_one,one_mul,Real.dist_eq] at h1 h2
  rw [← sub_mul,abs_mul,abs_of_pos hh] at h2
  simpa only [F,one_mul] using h1.trans h2

def branchPos (upper : Bool) (i : Fin faPairs) (q : ℕ) :=
  if upper then faBins+faStride*i.val-q else faBins+faStride*i.val+q

theorem branch_steps : ∀ upper : Bool, ∀ i j : Fin faPairs, ∀ a : Fin faBins,
    let s := branchPos upper i a.val
    let t := branchPos upper i (a.val+1)
    (s=t+1 ∨ t=s+1) ∧ (traceHeight s j=traceHeight t j+1 ∨ traceHeight t j=traceHeight s j+1) := by native_decide

noncomputable def branchArg (upper : Bool) (i : Fin faPairs) (a : Fin faBins) (u : ℝ) :=
  (1-u)*(branchPos upper i a.val : ℕ)+u*(branchPos upper i (a.val+1) : ℕ)

theorem branch_pulse {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M) {h : ℝ} (hh : 0<h)
    (per : Function.Periodic γ (faPeriod*h)) (lip : LipschitzWith 1 γ)
    (prot : ∀ j : Fin faPairs, dist (γ (faStride*j.val*h)) (γ (faStride*j.val*h+faBins*h))=faBins*h)
    (upper : Bool) (i j : Fin faPairs) (a b : Fin faBins) {u : ℝ} (hu : 0≤u) (hv : u≤1) :
    pulse b (heightAt γ h j (γ (branchArg upper i a u*h))) =
    (1-u)*mark b (traceHeight (branchPos upper i a.val) j)+
      u*mark b (traceHeight (branchPos upper i (a.val+1)) j) := by
  let s := branchPos upper i a.val
  let t := branchPos upper i (a.val+1)
  obtain ⟨hab,hAB⟩ := branch_steps upper i j a
  apply pulse_on_step hu hv hAB.symm
  all_goals
    first | rw [← grid_height γ hh per lip j (prot j) s] | rw [← grid_height γ hh per lip j (prot j) t]
    apply (height_change γ hh lip j _ _).trans
    change |(1-u)*(s:ℝ)+u*(t:ℝ)-_|≤_
  · rcases hab with h1|h1
    · have he : (s:ℝ)=(t:ℝ)+1 := by exact_mod_cast h1
      rw [he]; ring_nf; simp [abs_of_nonneg hu]
    · have he : (t:ℝ)=(s:ℝ)+1 := by exact_mod_cast h1
      rw [he]; ring_nf; simp [abs_of_nonneg hu]
  · rcases hab with h1|h1
    · have he : (s:ℝ)=(t:ℝ)+1 := by exact_mod_cast h1
      rw [he]; ring_nf; rw [abs_of_nonneg (by linarith)]
    · have he : (t:ℝ)=(s:ℝ)+1 := by exact_mod_cast h1
      rw [he]; ring_nf; rw [abs_of_nonpos (by linarith)]; linarith

end Frozen16

