import Frozen16Diamond
namespace Frozen16
open Set MeasureTheory
open scoped ENNReal

theorem diamond_boundary_chart {M : Type*} [TopologicalSpace M]
    (b : Set M) [CompactSpace b] (f v : M → ℝ) (U D : ℝ → M) 
    (hf : Continuous (f : M → ℝ)) (hv : Continuous (v : M → ℝ))
    {R : ℝ} (hR : 0<R)
    (cover : b= (U : ℝ→M) '' Icc (-R) R ∪ (D : ℝ→M) '' Icc (-R) R)
    (h : ∀ u, |u| ≤ R → f (U u)=u ∧ v (U u)=R-|u| ∧
        f (D u)=u ∧ v (D u)= -(R-|u|))
    (hend : ∀ u, |u|=R → U u=D u) :
    ∃ e : b ≃ₜ Metric.sphere (0 : ℝ × ℝ) 1,
        ∀ x : b, (e x).val=squareRead R (f x) (v x) := by
  have casesOn (x : b) : x.val ∈ U '' Icc (-R) R ∪ D '' Icc (-R) R := by rw [←cover]; exact x.property
  let read (x : M) := squareRead R (f x) (v x)
  have hc : Continuous read := by dsimp [read,squareRead]; fun_prop
  have hn (x : b) : ‖read x‖=1 := by
    obtain hu|hu := casesOn x
    all_goals obtain ⟨u,hu,he⟩ := hu
    all_goals have hb := abs_le.mpr hu
    all_goals obtain ⟨h1,h2,h3,h4⟩ := h u hb
    all_goals dsimp [read]; rw [squareRead_norm _ _ _ hR,←he]
    · rw [h1,h2,abs_of_nonneg (sub_nonneg.mpr hb)]; field_simp; ring
    · rw [h3,h4,abs_neg,abs_of_nonneg (sub_nonneg.mpr hb)]; field_simp; ring
  let k (x : b) : Metric.sphere (0 : ℝ × ℝ) 1 := ⟨read x,by simpa [Metric.mem_sphere] using hn x⟩
  have hcont : Continuous k := (hc.comp continuous_subtype_val).subtype_mk _
  have hinj : Function.Injective k := by
    intro x y hxy
    have hxy' := congrArg Subtype.val hxy
    change squareRead R (f x) (v x)=squareRead R (f y) (v y) at hxy'
    have ha:=congrArg Prod.fst hxy'
    have hb:=congrArg Prod.snd hxy'
    simp only [squareRead,div_left_inj' hR.ne'] at ha hb
    have hfxy : f x = f y := by linarith
    have hvxy : v x = v y := by linarith
    apply Subtype.ext
    obtain hx|hx := casesOn x <;> obtain hy|hy := casesOn y
    all_goals obtain ⟨u,hu,he⟩:=hx; obtain ⟨w,hw,he'⟩:=hy
    all_goals have hu':=h u (abs_le.mpr hu); have hw':=h w (abs_le.mpr hw)
    all_goals rw [←he,←he'] at hfxy hvxy ⊢
    all_goals simp only [hu'.1,hu'.2.2.1,hw'.1,hw'.2.2.1] at hfxy
    all_goals subst w
    · rfl
    · rw [hu'.2.1,hu'.2.2.2] at hvxy; exact hend u (by linarith)
    · rw [hu'.2.1,hu'.2.2.2] at hvxy; exact (hend u (by linarith)).symm
    · rfl
  have hsurj : Function.Surjective k := by
    intro z
    let u := (z.val.1+z.val.2)*R/2
    let w := (z.val.1-z.val.2)*R/2
    have hz : squareRead R u w=z.val := by
      apply Prod.ext <;> dsimp [squareRead,u,w] <;> field_simp <;> ring
    have hnorm : ‖z.val‖=1 := by simpa [Metric.mem_sphere] using z.property
    have hsum := squareRead_norm R u w hR
    rw [hz,hnorm] at hsum
    have H : |u|+|w|=R := by simpa using (div_eq_iff hR.ne').mp hsum.symm
    have hu : |u|≤R := by linarith [abs_nonneg w]
    have hh := h u hu
    by_cases hw : 0≤w
    · have hx : U u∈b := cover ▸ Or.inl ⟨u,abs_le.mp hu,rfl⟩
      refine ⟨⟨U u,hx⟩,Subtype.ext ?_⟩
      change squareRead R (f (U u)) (v (U u))=z.val
      rw [hh.1,hh.2.1,show R-|u|=w by rw [abs_of_nonneg hw] at H;linarith,hz]
    · have hx : D u∈b := cover ▸ Or.inr ⟨u,abs_le.mp hu,rfl⟩
      refine ⟨⟨D u,hx⟩,Subtype.ext ?_⟩
      change squareRead R (f (D u)) (v (D u))=z.val
      rw [hh.2.2.1,hh.2.2.2,show -(R-|u|)=w by rw [abs_of_neg (lt_of_not_ge hw)] at H;linarith,hz]
  let e := Equiv.ofBijective k ⟨hinj,hsurj⟩
  exact ⟨Continuous.homeoOfEquivCompactToT2 (f:=e) hcont,fun _ => rfl⟩

theorem arc_union {M : Type*} (γ : ℝ → M) (a R : ℝ) (hR : 0<R)
    (hper : Function.Periodic γ (4*R)) :
    range γ = upperArc γ a R '' Icc (-R) R ∪ lowerArc γ a R '' Icc (-R) R := by
  ext x
  constructor
  · rintro ⟨s,rfl⟩
    have hp : 0<4*R := by linarith
    let w := toIcoMod hp a s
    have hw := toIcoMod_mem_Ico hp a s
    change a≤w ∧ w<a+4*R at hw
    have he : γ w=γ s := by
      conv_rhs => rw [← toIcoMod_add_toIcoDiv_zsmul hp a s]
      exact (hper.zsmul (toIcoDiv hp a s) w).symm
    rw [← he]
    by_cases h : w≤a+2*R
    · left; refine ⟨a+R-w,⟨by linarith [hw.1],by linarith [hw.1]⟩,?_⟩
      unfold upperArc; congr 1; ring
    · right; refine ⟨w-(a+3*R),⟨by linarith [hw.2],by linarith [hw.2]⟩,?_⟩
      unfold lowerArc; congr 1; ring
  · rintro (⟨u,_,rfl⟩|⟨u,_,rfl⟩) <;> exact ⟨_,rfl⟩

/-- A crossing-allowed boundary area inequality for arbitrary scalar potentials.
Only two quarter-separated antipodal tests occur in the hypotheses. -/
theorem projected_strip_area {M : Type*} [PseudoMetricSpace M]
    (γ : ℝ → M) [CompactSpace (range γ)] (a R : ℝ) (hR : 0<R)
    (hper : Function.Periodic γ (4*R)) (hs : LipschitzWith 1 γ)
    (ha : dist (γ a) (γ (a+2*R))=2*R) (hb : dist (γ (a+R)) (γ (a+R+2*R))=2*R)
    (hobs : NoBoundaryRetraction (range γ)) (H : M→ℝ) (hH : Continuous H)
    (s : Set ℝ) (hs' : MeasurableSet s) (hsR : s ⊆ Ioo (-R) R) :
    (∫⁻ t in s, ENNReal.ofReal (|H (upperArc γ a R t)-H (lowerArc γ a R t)|)) ≤
      volume ((fun x => (diamondX γ a R x,H x)) ''
        {x | diamondX γ a R x ∈ s ∧ x ∉ range γ}) := by
  let U := upperArc γ a R
  let D := lowerArc γ a R
  let f := diamondX γ a R
  let v := diamondY γ a R
  let r (t : ℝ) := R-|t|
  let m (t : ℝ) := (H (U t)+H (D t))/2
  let d (t : ℝ) := (H (U t)-H (D t))/2
  have hf : Continuous f := (anchorCoordinate_lipschitz _ _).continuous
  have hv : Continuous v := (anchorCoordinate_lipschitz _ _).continuous
  have hU : Continuous U := hs.continuous.comp (show Continuous (fun t : ℝ => a+R-t) by fun_prop)
  have hD : Continuous D := hs.continuous.comp (show Continuous (fun t : ℝ => a+3*R+t) by fun_prop)
  have hh := diamond_arcs γ a R hR hper hs ha hb
  have hcu := arc_union γ a R hR hper
  have hend (u : ℝ) (hu : |u|=R) : U u=D u := by
    dsimp [U,D,upperArc,lowerArc]
    rcases le_total 0 u with hp|hn
    · rw [abs_of_nonneg hp] at hu; subst u
      rw [show a+R-R=a by ring,show a+3*R+R=a+4*R by ring,hper]
    · rw [abs_of_nonpos hn] at hu; congr 1; linarith
  obtain ⟨e,he⟩ := diamond_boundary_chart (range γ) f v U D hf hv hR hcu hh hend
  have htr (x : M) (hx : x∈range γ) :
      (v x=r (f x) ∧ H x=m (f x)+d (f x)) ∨
      (v x= -r (f x) ∧ H x=m (f x)-d (f x)) := by
    rw [hcu] at hx
    rcases hx with ⟨t,ht,rfl⟩|⟨t,ht,rfl⟩
    · obtain ⟨h1,h2,_,_⟩ := hh t (abs_le.mpr ht)
      left; change v (U t)=r (f (U t)) ∧ H (U t)=m (f (U t))+d (f (U t))
      change f (U t)=t at h1
      rw [h1]; refine ⟨h2,?_⟩; dsimp [m,d]; ring
    · obtain ⟨_,_,h1,h2⟩ := hh t (abs_le.mpr ht)
      right; change v (D t)= -r (f (D t)) ∧ H (D t)=m (f (D t))-d (f (D t))
      change f (D t)=t at h1
      rw [h1]; refine ⟨h2,?_⟩; dsimp [m,d]; ring
  have hh' := strip_area_le_image (range γ) f v H r m d hf hv hH
    (by dsimp [r]; fun_prop) (by dsimp [m]; fun_prop) (by dsimp [d]; fun_prop)
    htr s hs' (fun t ht => sub_pos.mpr (abs_lt.mpr (hsR ht)))
    (fun t _ G hG hg z hz => diamond_coverage _ _ _ hf hR hobs e he G hG hg t z hz)
  simpa [d,abs_div,abs_of_pos (by norm_num : 0<(2:ℝ)),mul_div_cancel₀] using hh'

end Frozen16
