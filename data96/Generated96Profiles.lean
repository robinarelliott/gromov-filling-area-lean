import Filling96Profiles
import Generated96Kernel
namespace Frozen16.Certificate96

def directRows := readProfiles (include_str "direct-profiles.txt")
def parityRows := readProfiles (include_str "parity-profiles.txt")
def parityWeights := (((include_str "parity-weights.txt").splitOn "\n").filter (!·.isEmpty)
  |>.mapM String.toInt?).getD [] |>.toArray
private theorem batchChecked :
    directRows.length = 3 ∧ parityRows.length = 3 ∧ parityWeights.size = 48^3 ∧
    directRows.all directWitness = true ∧ parityRows.all (halfWitness parityWeights allowance96) = true := by
  native_decide

theorem direct_batch_norm (p : ProfileWitness) (hp : p ∈ directRows) : wordBound (p.word 96) :=
  directWitness_sound (List.all_eq_true.mp batchChecked.2.2.2.1 _ hp)

theorem parity_batch_norm (p : ProfileWitness) (hp : p ∈ parityRows) :
    halfBudget (fun i j => (halfWeight parityWeights (p.word 48) i j : ℝ))
      (fun i j => (halfCharge allowance96 (p.word 48) i j : ℝ)) :=
  halfWitness_sound (List.all_eq_true.mp batchChecked.2.2.2.2 _ hp)

end Frozen16.Certificate96
#print axioms Frozen16.Certificate96.direct_batch_norm
#print axioms Frozen16.Certificate96.parity_batch_norm
