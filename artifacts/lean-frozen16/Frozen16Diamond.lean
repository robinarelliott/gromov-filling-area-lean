import Frozen16DistanceCoordinates
import Frozen16SquareCoverage
import Frozen16FiberCoverage
namespace Frozen16
open Set
section
variable {M : Type*} [PseudoMetricSpace M] (γ : ℝ → M) (a R : ℝ)

noncomputable def diamondX := anchorCoordinate (γ a) (γ (a+2*R))
noncomputable def diamondY := anchorCoordinate (γ (a+R)) (γ (a+R+2*R))
def upperArc (u : ℝ) := γ (a+R-u)
def lowerArc (u : ℝ) := γ (a+3*R+u)

/-- Quarter-separated protected anchor pairs produce the complete diamond
trace in signed distance coordinates. Arclength is measured from a. -/
theorem diamond_arcs (hR : 0<R) (hperiod : Function.Periodic γ (4*R))
    (hs : LipschitzWith 1 γ)
    (ha : dist (γ a) (γ (a+2*R))=2*R)
    (hb : dist (γ (a+R)) (γ (a+R+2*R))=2*R) (u : ℝ) (hu : |u|≤R) :
    let A := upperArc γ a R u
    let B := lowerArc γ a R u
    diamondX γ a R A=u ∧ diamondY γ a R A=R-|u| ∧
    diamondX γ a R B=u ∧ diamondY γ a R B= -(R-|u|) := by
  dsimp only [upperArc,lowerArc,diamondX,diamondY]
  have hwrap : Function.Periodic γ (2*(2*R)) := by convert hperiod using 1 <;> ring
  have bounds:=abs_le.mp hu
  have h1:=anchorCoordinate_trace γ a (2*R) hwrap hs ha (R-u) (by linarith) (by linarith)
  have h2:=anchorCoordinate_trace γ a (2*R) hwrap hs ha (R+u) (by linarith) (by linarith)
  have xu : anchorCoordinate (γ a) (γ (a+2*R)) (γ (a+R-u))=u := by
    convert h1.1 using 2 <;> congr 1 <;> ring
  have xl : anchorCoordinate (γ a) (γ (a+2*R)) (γ (a+3*R+u))=u := by
    convert h2.2 using 2 <;> congr 1 <;> ring
  refine ⟨xu,?_,xl,?_⟩
  · by_cases h : u≤0
    · have hy := (anchorCoordinate_trace γ (a+R) (2*R) hwrap hs hb (-u) (by linarith) (by linarith)).1
      rw [abs_of_nonpos h,show a+R-u=a+R+(-u) by ring]; linarith [hy]
    · have hy := (anchorCoordinate_trace γ (a+R) (2*R) hwrap hs hb (2*R-u) (by linarith) (by linarith)).2
      rw [show a+R+2*R+(2*R-u)=a+R-u+4*R by ring,hperiod] at hy
      rw [abs_of_nonneg (by linarith : 0≤u)]; linarith
  · by_cases h : u≤0
    · have hy := (anchorCoordinate_trace γ (a+R) (2*R) hwrap hs hb (2*R+u) (by linarith) (by linarith)).1
      rw [abs_of_nonpos h,show a+3*R+u=a+R+(2*R+u) by ring]; linarith [hy]
    · have hy := (anchorCoordinate_trace γ (a+R) (2*R) hwrap hs hb u (by linarith) (by linarith)).2
      rw [abs_of_nonneg (by linarith : 0≤u),show a+3*R+u=a+R+2*R+u by ring]; linarith [hy]

end
end Frozen16
