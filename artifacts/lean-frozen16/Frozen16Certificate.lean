import Frozen16Assembly
import Frozen16Physical48
import Frozen16Physical24
import Frozen16Physical12
import Frozen16Physical6
namespace Frozen16

theorem verified_image {t : Nat} (ht : validTag t) {p : List Nat}
    (hp : Rooted t p) (hn : p.length=width t) (hb : ∀ a ∈ p, a<binsFor t) :
    energy t (imageOf t p) := by
  rcases ht with rfl|rfl|rfl|rfl
  · exact image_energy (by simp [validTag] : validTag 48) allPhysical48 Frozen16Band48.all_checked hp hn hb
  · exact image_energy (by simp [validTag] : validTag 24) allPhysical24 Frozen16Band24.all_checked hp hn hb
  · exact image_energy (by simp [validTag] : validTag 12) allPhysical12 Frozen16Band12.all_checked hp hn hb
  · exact image_energy (by simp [validTag] : validTag 6) allPhysical6 Frozen16Band6.all_checked hp hn hb

theorem verified_edges {t : Nat} (ht : validTag t) : edgeLaw t := by
  rcases ht with rfl|rfl|rfl|rfl
  · exact of_decide_eq_true edgeProof48
  · exact of_decide_eq_true edgeProof24
  · exact of_decide_eq_true edgeProof12
  · exact of_decide_eq_true edgeProof6

theorem verified_profile {t : Nat} (ht : validTag t) {p : List Nat}
    (hp : Rooted t p) (hn : p.length=width t) (hb : ∀ a ∈ p, a<binsFor t) :
    energy t p.toArray :=
  rooted_energy ht (verified_edges ht) hn hb (verified_image ht hp hn hb)

theorem verified_orbit {t : Nat} (ht : validTag t) (p : Array Nat) (hn : p.size=width t)
    (hb : ∀ a ∈ p, a<binsFor t) (g : Fin (4*width t))
    (hr : Rooted t (wordImage (width t) (binsFor t) g p).toList)
    (hl : ∀ a ∈ wordImage (width t) (binsFor t) g p, a<binsFor t) : energy t p := by
  apply transport_word ht (verified_edges ht) g p hn hb
  simpa using verified_profile ht hr (by simp [wordImage]) (by simpa using hl)

theorem central_profile_bound {p q : List Nat} (hp : Rooted 6 p) (hq : Rooted 6 q)
    (np : p.length=12) (nq : q.length=12)
    (bp : ∀ a ∈ p,a<12) (bq : ∀ a ∈ q,a<12)
    (xe ye xo yo : Fin 12 → ℝ) (he : inDisks xe ye) (ho : inDisks xo yo) :
    signed (wordW 6 p.toArray) xe ye + signed (wordW 6 q.toArray) xo yo +
    signed crossC xe yo - signed crossC ye xo ≤ 19902141 :=
  join_parities (verified_profile (by simp [validTag]) hp np bp)
    (verified_profile (by simp [validTag]) hq nq bq) xe ye xo yo he ho

/-- The single finite certificate used by the geometric argument. Coefficients in
the pointwise bounds are integer numerators measured in units of 1/2048. -/
theorem frozen16_certificate :
    (∀ t, validTag t → ∀ p : List Nat, Rooted t p → p.length=width t →
      (∀ a ∈ p,a<binsFor t) → energy t p.toArray) ∧
    (∀ x : Fin 24 → ℝ, 0 ≤ quad (realMat newCoupling) x) ∧
    gridCheck=true ∧
    (actionNumerator : ℝ)/(2*48^2*2048) = 587145653/98304 := by
  exact ⟨fun _ ht _ hp hn hb => verified_profile ht hp hn hb,
    invariant_coupling_psd,grid_verified,boundary_action⟩

#print axioms frozen16_certificate
#print axioms area_from_integral_bounds
end Frozen16
