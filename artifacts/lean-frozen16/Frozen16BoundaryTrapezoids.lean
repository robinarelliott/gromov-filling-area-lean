import FillingCertificateInput
import Mathlib.Tactic
namespace Frozen16
open scoped BigOperators
/-- Boundary height in bin units, shifted so that the smallest height is zero. -/
def traceHeight (s : ℕ) (j : Fin faPairs) : ℕ :=
  let k := (s+faPeriod-faStride*j.val)%faPeriod
  faBins-min k (faPeriod-k)

def rawWeight (i j : Fin faPairs) (a b : Fin faBins) : ℤ :=
  if i < j then certificateTable[((j.val-i.val)*faBins+a.val)*faBins+b.val]! else
  if j < i then -certificateTable[((i.val-j.val)*faBins+b.val)*faBins+a.val]! else 0

def endpointDifference (i : Fin faPairs) (a : Fin faBins) (q : ℕ) : ℤ :=
  let upper := faBins+faStride*i.val-q
  let lower := faBins+faStride*i.val+q
  ∑ j : Fin faPairs, ∑ b : Fin faBins,
    rawWeight i j a b * ((if b.val < traceHeight upper j then 1 else 0) -
                         (if b.val < traceHeight lower j then 1 else 0))
theorem certificate_table_size : certificateTable.size = faPairs*faBins*faBins := by native_decide

/-- The sign convention is fixed by increasing arclength between anchors.
Integrating a linear piece gives half the sum of these endpoint differences. -/
theorem boundary_trapezoids :
    (∑ i : Fin faPairs, ∑ a : Fin faBins,
      (endpointDifference i a a.val+endpointDifference i a (a.val+1))) =
      2*certificateActionSum := by native_decide
end Frozen16