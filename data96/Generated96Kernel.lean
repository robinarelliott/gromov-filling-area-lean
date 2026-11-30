import Filling96Kernel
namespace Frozen16.Certificate96

private def integers (text : String) : Array Int :=
  let lines := (text.splitOn "\n").filter (!·.isEmpty)
  match lines.mapM String.toInt? with
  | some xs => xs.toArray
  | none => #[]

def allowance96 := integers (include_str "mode-allowance.txt")
def coupling96 := integers (include_str "mode-coupling.txt")
theorem checkedKernel : kernelCheck allowance96 coupling96 = true := by native_decide

theorem rounded_kernel_psd (z : Fin 288 → ℝ) :
    0 ≤ quad (realMat (gateKernel allowance96 coupling96)) z :=
  kernelCheck_sound checkedKernel z

end Frozen16.Certificate96
#print axioms Frozen16.Certificate96.rounded_kernel_psd
