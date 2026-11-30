import Frozen16Compute
import FillingCertificateInput

namespace Frozen16

/-- The 24-pair Schur witnesses refer to the same integer array as the surface proof. -/
@[simp] theorem certificateTable_eq_halfTable : certificateTable = halfTable := by native_decide

end Frozen16
