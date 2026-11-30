import Frozen16LegalCells
import Frozen16SurfaceRows

namespace Frozen16
open scoped BigOperators

/-- For every occupied ordered pair the stored fine weight can be read
on each allowed coarser grid. All weights are in integer units. -/
theorem legal_weight_grids (c : Fin 24 → Fin 48)
    (hs : ∀ i j : Fin 24, j.val = i.val+1 →
      (c i).val ≤ (c j).val+2 ∧ (c j).val ≤ (c i).val+2)
    (he₁ : (c 23).val ≤ (reflectBin (c 0)).val+2)
    (he₂ : (reflectBin (c 0)).val ≤ (c 23).val+2)
    (i j : Fin 24) :
    (4 ≤ cellDepth (c i) (c j) →
      rawWeight i j (c i) (c j) = edge 24 i j ((c i).val/2) ((c j).val/2)) ∧
    (6 ≤ cellDepth (c i) (c j) →
      rawWeight i j (c i) (c j) = edge 12 i j ((c i).val/4) ((c j).val/4)) := by
  have tab (k l : Fin 24) (hlt : k < l) :=
    occupied_cell_grids (⟨l.val-k.val,by omega⟩ : Fin 24) (c k) (c l)
      (by change 0 < l.val-k.val; have := Fin.lt_def.mp hlt;omega)
      (legal_pair_occupied c hs he₁ he₂ k l hlt)
  rcases lt_trichotomy i j with hl|rfl|hl
  · obtain ⟨hu,hc,_⟩ := tab i j hl
    simpa [rawWeight,edge,hl,Fin.lt_def.mp hl] using And.intro hu hc
  · simp [rawWeight,edge]
  · obtain ⟨hu,hc,_⟩ := tab j i hl
    have hrev : cellDepth (c i) (c j) = cellDepth (c j) (c i) := by
      simp [cellDepth,min_comm]
    simp only [hrev]
    constructor
    · intro hd
      simpa [rawWeight,edge,hl,not_lt_of_ge hl.le,Fin.lt_def.mp hl,
        not_lt_of_ge (Fin.lt_def.mp hl).le] using congrArg Neg.neg (hu hd)
    · intro hd
      simpa [rawWeight,edge,hl,not_lt_of_ge hl.le,Fin.lt_def.mp hl,
        not_lt_of_ge (Fin.lt_def.mp hl).le] using congrArg Neg.neg (hc hd)

end Frozen16
