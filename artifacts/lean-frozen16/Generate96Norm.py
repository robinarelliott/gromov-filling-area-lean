"""Generate exact Lean norm checks for endpoint words, the parity kernel and interior batches."""


def propose_diagonal(scaled, word, trace):
    import numpy as np
    from nested24 import precise

    for smoothing in (0.002, 0.0002, 0.00002):
        estimate, _, _ = precise(scaled, word, smoothing)
        diagonal = np.maximum(0, np.ceil(2048 * estimate)).astype(np.int64)
        slack = trace - sum(map(int, diagonal))
        if slack >= 0:
            return diagonal + slack // len(word)
    raise ArithmeticError("Could not generate a diagonal within the certified trace budget")


def generate_outer(destination, weights, budget):
    import numpy as np
    n = 96
    indices = np.arange(n)
    scaled = (weights / 2048, np.zeros(weights.shape))
    trace = 2 * budget * 2048
    if trace.denominator != 1:
        raise ValueError("The direct diagonal trace must be integral")
    diagonals = []
    for t in range(n):
        word = indices - (indices > t)
        diagonals.append(propose_diagonal(scaled, word, int(trace)))
    np.savetxt(destination / "outer-diagonals.txt", diagonals, fmt="%d")


OUTER_PROOF = '''import Filling96Rotations
namespace Frozen16.Certificate96

private def diagonals : Array (Array Int) :=
  let lines := ((include_str "outer-diagonals.txt").splitOn "\\n").filter (!·.isEmpty)
  match lines.mapM (fun line => (line.splitOn " ").mapM String.toInt?) with
  | some rows => (rows.map List.toArray).toArray
  | none => #[]

private theorem checked : diagonals.size = 96 ∧
    ∀ t : Fin 96, diagonalCheck t diagonals[t.val]! = true := by native_decide

theorem root_zero_norm (c : Fin 96 → Fin 96) (root : (c 0).val = 0)
    (step : ∀ i j : Fin 96, j.val = i.val+1 → (c j).val ≤ (c i).val+1)
    (close : 95 ≤ (c 95).val+1) : wordBound c := by
  obtain ⟨t, rfl⟩ := root_zero_shape c root step close
  exact diagonalCheck_sound (checked.2 t)

theorem endpoint_norm (c : Fin 96 → Fin 96) (h : Legal96 c)
    (touch : ∃ i, (c i).val = 0 ∨ (c i).val = 95) : wordBound c :=
  all_endpoint_words (fun v hv h0 => root_zero_norm v h0 (fun i j hij => (hv.1 i j hij).2)
    (by simpa [reflectBin,h0] using hv.2.2)) c h touch

end Frozen16.Certificate96
#print axioms Frozen16.Certificate96.endpoint_norm
run_cmd do
  let deps ← Lean.collectAxioms ``Frozen16.Certificate96.endpoint_norm
  if deps.contains ``sorryAx then throwError "The outer-word norm proof uses an admitted declaration."
'''


def generate_kernel(destination, document):
    import numpy as np
    # In the replay, Q and C are already rounded integer angular kernels.
    from level96 import C, H, L, P, Q

    factors = np.asarray(document["factors"], dtype=object)
    gram = factors @ factors.transpose(0, 1, 3, 2)
    denominator = L * H**2

    def rounded(numerator):
        if document.get("symmetric_ties", False):
            return np.sign(numerator) * ((abs(numerator) + denominator // 2) // denominator)
        return (numerator + denominator // 2) // denominator

    def coefficients(angular, matrices):
        # Python integers keep every product exact even before division.
        return rounded(P * (angular.T.astype(object) @ matrices.reshape(24, 9))).reshape(48, 3, 3)

    allowance = coefficients(Q, gram[:, 0] + gram[:, 1])
    coupling = coefficients(C[:, 1::2], gram[:, 0] - gram[:, 1])
    for gate in range(3):
        allowance[0, gate, gate] += 24
    np.savetxt(destination / "mode-allowance.txt", allowance.flatten(), fmt="%d")
    np.savetxt(destination / "mode-coupling.txt", coupling.flatten(), fmt="%d")


KERNEL_PROOF = '''import Filling96Kernel
namespace Frozen16.Certificate96

private def integers (text : String) : Array Int :=
  let lines := (text.splitOn "\\n").filter (!·.isEmpty)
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
'''


def generate_profile_batch(destination, model, full, half, charges, budget, start=0, count=1):
    """Export the requested slice of each of the three interior lists on each side."""
    import numpy as np
    if start < 0 or count < 1:
        raise ValueError("A profile slice needs a nonnegative start and a positive count")
    np.savetxt(destination / "parity-weights.txt", half.reshape(-1), fmt="%d")
    for name, table, real, pools, trace in (
        ("direct", full, np.zeros_like(full), model.pools[0][1:], 2 * budget * 2048),
        ("parity", half, charges, model.pools[1], budget * 2048),
    ):
        if len(pools) != 3:
            raise ValueError(f"Expected three archived {name} profile lists")
        scaled = (table / 2048, real / 2048)
        with (destination / f"{name}-profiles.txt").open("w") as rows:
            for pool in pools:
                for word in pool[start:start + count]:
                    diagonal = propose_diagonal(scaled, word, int(trace))
                    labels = " ".join(map(str, map(int, word)))
                    print(labels + "|" + " ".join(map(str, diagonal)), file=rows)


def write_proofs(destination):
    counts = {}
    for family in ("direct", "parity"):
        with (destination / f"{family}-profiles.txt").open() as rows:
            counts[family] = sum(1 for row in rows if row.strip())
    if not any(counts.values()):
        raise ValueError("The requested slice contains no profiles")

    (destination / "Generated96Outer.lean").write_text(OUTER_PROOF)
    (destination / "Generated96Kernel.lean").write_text(KERNEL_PROOF)
    (destination / "Generated96Profiles.lean").write_text(PROFILES_PROOF.replace("DIRECT_COUNT", str(counts["direct"])).replace("PARITY_COUNT", str(counts["parity"])))


PROFILES_PROOF = '''import Filling96Profiles
import Generated96Kernel
namespace Frozen16.Certificate96

def directRows := readProfiles (include_str "direct-profiles.txt")
def parityRows := readProfiles (include_str "parity-profiles.txt")
def parityWeights := (((include_str "parity-weights.txt").splitOn "\\n").filter (!·.isEmpty)
  |>.mapM String.toInt?).getD [] |>.toArray
private theorem batchChecked :
    directRows.length = DIRECT_COUNT ∧ parityRows.length = PARITY_COUNT ∧ parityWeights.size = 48^3 ∧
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
'''

