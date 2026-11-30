import Frozen16RootRotation
import Frozen16WeightGrids
namespace Frozen16

/-- The hypotheses shared by the physical word and the finite bound. -/
structure LegalWord (c : Fin 24 → Fin 48) : Prop where
  step : ∀ i j : Fin 24, j.val=i.val+1 →
    (c i).val ≤ (c j).val+2 ∧ (c j).val ≤ (c i).val+2
  last : (c 23).val ≤ (reflectBin (c 0)).val+2
  first : (reflectBin (c 0)).val ≤ (c 23).val+2

def finePath {c : Fin 24 → Fin 48} (h : LegalWord c) : BinPath 24 48 2 where
  val k := let a := (c ⟨k%24,by omega⟩).val
           if k%48<24 then a else 47-a
  bound k := by dsimp; split <;> omega
  flip k := by
    simp only [Nat.add_mod_right]
    have ha := (c ⟨k%24,by omega⟩).isLt
    split_ifs <;> omega
  near k := by
    let i : Fin 24 := ⟨k%24,by omega⟩
    let j : Fin 24 := ⟨(k+1)%24,by omega⟩
    change (if (k+1)%48<24 then (c j).val else 47-(c j).val) ≤
      (if k%48<24 then (c i).val else 47-(c i).val)+2 ∧ _
    change _ ∧ (if k%48<24 then (c i).val else 47-(c i).val) ≤
      (if (k+1)%48<24 then (c j).val else 47-(c j).val)+2
    by_cases hi : k%24=23
    · have hi' : i=23 := Fin.ext hi
      have hj : j=0 := Fin.ext (by dsimp [j];omega)
      rw [hi',hj]
      have h₁:=h.last
      have h₂:=h.first
      change (c 23).val ≤ 47-(c 0).val+2 at h₁
      change 47-(c 0).val ≤ (c 23).val+2 at h₂
      have h₃:=(c 0).isLt
      have h₄:=(c 23).isLt
      split_ifs <;> omega
    · obtain ⟨h₁,h₂⟩ := h.step i j (by dsimp [i,j];omega)
      have h₃:=(c i).isLt
      have h₄:=(c j).isLt
      split_ifs <;> omega

@[simp] theorem finePath_at {c : Fin 24 → Fin 48} (h : LegalWord c) (i : Fin 24) :
    (finePath h).val i = (c i).val := by
  simp [finePath,Nat.mod_eq_of_lt i.isLt,Nat.mod_eq_of_lt (show i.val<48 by omega),i.isLt]

def BinPath.half {n m s : ℕ} (p : BinPath n (2*m) s) (hs : s≤2) : BinPath n m 1 where
  val k := p.val k/2
  bound k := by have := p.bound k;omega
  flip k := by rw [p.flip];have := p.bound k;omega
  near k := by obtain ⟨_,_⟩ := p.near k;omega

/-- Each parity block has 12 positions and advances two original anchors
at a time, hence by at most four finest bins. -/
def BinPath.parity (p : BinPath 24 48 2) (r : ℕ) : BinPath 12 12 1 where
  val k := p.val (r+2*k)/4
  bound k := by have := p.bound (r+2*k);omega
  flip k := by
    rw [show r+2*(k+12)=r+2*k+24 by omega,p.flip]
    have := p.bound (r+2*k);omega
  near k := by
    obtain ⟨h₁,h₂⟩:=p.near (r+2*k)
    obtain ⟨h₃,h₄⟩:=p.near (r+2*k+1)
    rw [show r+2*(k+1)=r+2*k+1+1 by omega]
    omega

end Frozen16
