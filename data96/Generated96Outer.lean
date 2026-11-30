import Filling96Rotations
namespace Frozen16.Certificate96

private def diagonals : Array (Array Int) :=
  let lines := ((include_str "outer-diagonals.txt").splitOn "\n").filter (!·.isEmpty)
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
