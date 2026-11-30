import Frozen16BinPaths
namespace Frozen16

theorem outer_energy (p : BinPath 24 48 2) (g : ℕ) (hg : g<48)
    (hm : ∀ k, p.val g ≤ p.val k) (hd : p.val g<4) : energy 48 p.entries := by
  let f : Family := ⟨24,48,2,p.val g,p.val g,1⟩
  have hf : f ∈ families 48 := List.mem_map.mpr ⟨p.val g,List.mem_range.mpr hd,rfl⟩
  apply energy_of_rotated_lift (tag:=48) (by simp [validTag]) p f hf rfl (by norm_num [f]) (by norm_num [f])
    g hg (fun k => p.val (g+k))
  · simp [f]
  · intro k;exact ⟨hm _,p.upper_of_min hm _⟩
  · intro k;simpa [Nat.add_assoc] using p.near (g+k)
  · exact p.flip g
  · simp [f]

theorem unit_energy (p : BinPath 24 48 2) (g : ℕ) (hg : g<48)
    (hm : ∀ k, p.val g ≤ p.val k) (hd : 4≤p.val g) (he : p.val g<6) :
    energy 24 (p.half (m:=24) (by decide)).entries := by
  let u := p.half (m:=24) (by decide)
  have hroot : u.val g=2 := by change p.val g/2=2;omega
  have hmin (k) : u.val g ≤ u.val k := Nat.div_le_div_right (hm k)
  let f : Family := ⟨24,24,1,2,2,1⟩
  apply energy_of_rotated_lift (tag:=24) (by simp [validTag]) u f (by decide) rfl (by decide) (by decide)
    g hg (fun k => u.val (g+k))
  · simpa [f] using hroot
  · intro k;simpa only [f,hroot] using And.intro (hmin (g+k)) (u.upper_of_min hmin (g+k))
  · intro k;simpa [Nat.add_assoc] using u.near (g+k)
  · simpa [f,hroot] using u.flip g
  · simp [f]

theorem coarse_energy (p : BinPath 24 48 2) (g : ℕ) (hg : g<48)
    (hm : ∀ k, p.val g ≤ p.val k) (hd : 6≤p.val g) (he : p.val g<12) :
    energy 12 ((p.half (m:=24) (by decide)).half (m:=12) (by decide)).entries := by
  let u := p.half (m:=24) (by decide)
  let q := u.half (m:=12) (by decide)
  have hmin (k) : u.val g ≤ u.val k := Nat.div_le_div_right (hm k)
  have hroot : 3≤u.val g ∧ u.val g≤5 := by change 3≤p.val g/2 ∧ p.val g/2≤5;omega
  by_cases h₃ : u.val g=3
  · let f : Family := ⟨24,24,1,3,3,2⟩
    apply energy_of_rotated_lift (tag:=12) (by simp [validTag]) q f (by decide) rfl (by decide) (by decide)
      g hg (fun k => u.val (g+k))
    · simpa [f] using h₃
    · intro k;simpa only [h₃] using And.intro (hmin (g+k)) (u.upper_of_min hmin (g+k))
    · intro k;simpa [Nat.add_assoc] using u.near (g+k)
    · simpa [h₃,f] using u.flip g
    · intro k;rfl
  · let f : Family := ⟨24,24,1,4,5,2⟩
    let v (k : ℕ) := max 5 (min 18 (u.val (g+k)))
    apply energy_of_rotated_lift (tag:=12) (by simp [validTag]) q f (by decide) rfl (by decide) (by decide)
      g hg v
    · simp only [v,Nat.add_zero];change max 5 (min 18 (u.val g))=5;omega
    · intro k;change 4 ≤ max 5 (min 18 (u.val (g+k))) ∧ max 5 (min 18 (u.val (g+k))) ≤ 19;omega
    · intro k
      have hh:=u.near (g+k)
      dsimp [v,f];rw [←Nat.add_assoc];omega
    · have hh := u.flip g
      change max 5 (min 18 (u.val (g+24)))=18
      omega
    · intro k
      have hlo:=hmin (g+k)
      have hhi:=u.upper_of_min hmin (g+k)
      change u.val (g+k)/2=max 5 (min 18 (u.val (g+k)))/2
      omega

/-- The two parity words can be rooted independently in the central range. -/
theorem parity_energy (p : BinPath 24 48 2) (hd : ∀ k, 12≤p.val k) (r : ℕ) :
    energy 6 (p.parity r).entries := by
  let q := p.parity r
  obtain ⟨g,hg,hm⟩ := q.minimum (by decide)
  have lo : 3≤q.val g := by change 3≤p.val (r+2*g)/4;have := hd (r+2*g);omega
  have hi : q.val g≤5 := by have := q.upper_of_min hm g;omega
  let f : Family := ⟨12,12,1,q.val g,q.val g,1⟩
  have hf : f ∈ families 6 := by
    change (⟨12,12,1,q.val g,q.val g,1⟩ : Family) ∈ _
    interval_cases h : q.val g <;> decide
  apply energy_of_rotated_lift (tag:=6) (by simp [validTag]) q f hf rfl (by norm_num [f]) (by norm_num [f])
    g hg (fun k => q.val (g+k))
  · simp [f]
  · intro k;exact ⟨hm _,q.upper_of_min hm _⟩
  · intro k;simpa [Nat.add_assoc] using q.near (g+k)
  · exact q.flip g
  · simp [f]

end Frozen16
