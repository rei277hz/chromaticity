import PerceptualGrade.Curves
namespace PerceptualGrade
noncomputable section

-- Polar coordinates (J_A, C, h). On the neutral axis the hue tag is
-- immaterial and retained. Hue splines act on one unwrapped revolution.
abbrev Pixel := ℝ × ℝ × ℝ
def energy (p : Pixel) := p.1^2 + 66*p.2.1
def hk (p : Pixel) := Real.sqrt (energy p)

theorem hk_square {p : Pixel} (hc : 0 ≤ p.2.1) : hk p ^ 2 = energy p := by
  exact Real.sq_sqrt (by unfold energy; positivity)

theorem ray_unique {x y : Pixel} {k : ℝ} (hp : 0 < k) (hc : 0 ≤ x.2.1)
    (hj : y.1 = k*x.1) (hr : y.2.1 = k*x.2.1) (hh : y.2.2 = x.2.2)
    (he : energy y = energy x) : y = x := by
  have hz : (k-1)*((k+1)*x.1^2+66*x.2.1) = 0 := by
    unfold energy at he
    rw [hj, hr] at he
    linarith
  rcases mul_eq_zero.mp hz with u|u
  · rw [sub_eq_zero.mp u, one_mul] at hj hr
    exact Prod.ext hj (Prod.ext hr hh)
  · have hv : (k+1)*x.1^2 = 0 :=
      le_antisymm (by linarith) (by positivity)
    have hj0 : x.1 = 0 := by
      have h := (mul_eq_zero.mp hv).resolve_left (by positivity)
      nlinarith
    have hc0 : x.2.1 = 0 := by linarith
    exact Prod.ext (by rw [hj, hj0, mul_zero]) (Prod.ext (by rw [hr, hc0, mul_zero]) hh)

-- Closed-form H–K rescaling, before the implementation's overflow
-- rescaling by target. Works at J_A = 0 or C = 0 separately.
theorem ray_formula {j c h : ℝ} (hc : 0 ≤ c) (hh : 0 < h) (hn : 0 < j^2 + 66*c) :
    let d := Real.sqrt ((j*h)^2+(33*c)^2) + 33*c
    let k := h^2/d
    0 < k ∧ (k*j)^2 + 66*k*c = h^2 := by
  have h0 : 0 < (j*h)^2+(33*c)^2 := by
    by_cases h1 : c = 0
    · have h2 : 0 < j^2 := by linarith
      rw [mul_pow]
      positivity
    · have h2 := lt_of_le_of_ne hc (Ne.symm h1)
      positivity
  have hs := Real.sq_sqrt h0.le
  have hr := Real.sqrt_pos.mpr h0
  dsimp
  constructor
  · positivity
  · generalize Real.sqrt ((j*h)^2+(33*c)^2) = r at *
    have hd : 0 < r+33*c := by positivity
    field_simp
    nlinarith [hs]

def follow (f e : ℝ) := (2 : ℝ) ^ (f*((e^2-1)/(e^2+1)))

theorem squared_follow_inverse (f e : ℝ) : follow (-f) e * follow f e = 1 := by
  unfold follow
  rw [neg_mul, Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2), inv_mul_cancel₀ (by positivity)]

def rayStage (domain : Set ℝ) (angle magnitude : ℝ → ℝ) (gain : ℝ → ℝ → ℝ)
    (x y : Pixel) : Prop :=
  0 ≤ x.2.1 ∧ x.2.2 ∈ domain ∧ 0 ≤ y.2.1 ∧
  y.2.2 = (if x.2.1 = 0 then x.2.2 else angle x.2.2) ∧
  hk y = magnitude (hk x) ∧
  ∃ k : ℝ, 0 < k ∧ y.1 = k*x.1 ∧ y.2.1 = k*(gain x.2.2 (hk x)*x.2.1)

theorem ray_forward {domain : Set ℝ} {angle magnitude : ℝ → ℝ} {gain : ℝ → ℝ → ℝ}
    {x y z : Pixel} (a : rayStage domain angle magnitude gain x y)
    (b : rayStage domain angle magnitude gain x z) : y = z := by
  obtain ⟨_,_,hy,ay,ey,k,hk0,ky,cy⟩ := a
  obtain ⟨_,_,hz,az,ez,l,hl0,lz,cz⟩ := b
  apply ray_unique (div_pos hk0 hl0) hz _ _ (ay.trans az.symm)
  · rw [← hk_square hy, ← hk_square hz, ey, ez]
  · rw [ky, lz, ← mul_assoc, div_mul_cancel₀ _ hl0.ne']
  · rw [cy, cz, ← mul_assoc (k/l) l, div_mul_cancel₀ _ hl0.ne']

theorem ray_inverse {domain : Set ℝ} {angle magnitude : ℝ → ℝ} {gain : ℝ → ℝ → ℝ}
    (ha : StrictMonoOn angle domain) (hm : StrictMonoOn magnitude (Set.Ici 0))
    (hg : ∀ h t, 0 < gain h t)
    {x y z : Pixel} (a : rayStage domain angle magnitude gain x z)
    (b : rayStage domain angle magnitude gain y z) : x = y := by
  obtain ⟨cx,dx,_,ax,ex,k,hk0,kx,rx⟩ := a
  obtain ⟨cy,dy,_,ay,ey,l,hl0,ly,ry⟩ := b
  have eh : hk x = hk y := hm.injOn (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) (ex.symm.trans ey)
  have ar := rx.symm.trans ry
  have ae : x.2.2 = y.2.2 := by
    by_cases c : x.2.1 = 0
    · have d : y.2.1 = 0 := by
        by_contra d
        have hy := lt_of_le_of_ne cy (Ne.symm d)
        have u := mul_pos hl0 (mul_pos (hg y.2.2 (hk y)) hy)
        rw [c, mul_zero, mul_zero] at ar
        exact u.ne ar
      simpa [c,d] using ax.symm.trans ay
    · have d : y.2.1 ≠ 0 := by
        intro d
        have hx := lt_of_le_of_ne cx (Ne.symm c)
        have u := mul_pos hk0 (mul_pos (hg x.2.2 (hk x)) hx)
        rw [d, mul_zero, mul_zero] at ar
        exact u.ne' ar
      apply ha.injOn dx dy
      simpa [c,d] using ax.symm.trans ay
  rw [ae, eh] at ar
  apply ray_unique (div_pos hl0 hk0) cy _ _ ae
  · rw [← hk_square cx, ← hk_square cy, eh]
  · rw [div_mul_eq_mul_div, eq_div_iff hk0.ne', mul_comm x.1, ← kx, ly]
  · rw [div_mul_eq_mul_div, eq_div_iff hk0.ne']
    apply mul_left_cancel₀ (hg y.2.2 (hk y)).ne'
    linarith

-- The native graph postpones the first H–K normalization until Tone.
-- Warp preserves the input magnitude and Tone never changes the hue.
theorem warp_tone_fused {D : Set ℝ} {angle density tone gain : ℝ → ℝ} {x y z : Pixel}
    (warp : rayStage D angle id (fun h _ => density h) x y)
    (remap : rayStage Set.univ id tone (fun _ t => gain t) y z) :
    rayStage D angle tone (fun h t => density h * gain t) x z := by
  obtain ⟨hx,dx,_,hy,ey,k,hk0,ky,cy⟩ := warp
  obtain ⟨_,_,hz,az,ez,l,hl0,lz,cz⟩ := remap
  change hk y = hk x at ey
  refine ⟨hx, dx, hz, ?_, ?_, l*k, mul_pos hl0 hk0, ?_, ?_⟩
  · simpa only [id_eq, ite_self, hy] using az
  · rw [ez, ey]
  · rw [lz, ky, mul_assoc]
  · rw [cz, cy, ey]; ring

theorem fused_matches_stages {D : Set ℝ} {angle density tone gain : ℝ → ℝ}
    {x y z result : Pixel}
    (warp : rayStage D angle id (fun h _ => density h) x y)
    (remap : rayStage Set.univ id tone (fun _ t => gain t) y z)
    (fused : rayStage D angle tone (fun h t => density h * gain t) x result) :
    result = z :=
  ray_forward fused (warp_tone_fused warp remap)

end
end PerceptualGrade
