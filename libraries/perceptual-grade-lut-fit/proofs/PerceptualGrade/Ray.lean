import PerceptualGrade.Curves
namespace PerceptualGrade
noncomputable section

-- Polar coordinates (signed J, M, h). Retain the hue tag on neutrals.
abbrev Pixel := ℝ × ℝ × ℝ

-- Both half-sectors are measured from the same midpoint. The positive
-- convex weights keep density invertible, including either endpoint.
def centeredGain (a b c x : ℝ) := b + max (-x) 0 * (a-b) + max x 0 * (c-b)

theorem centered_gain_pos {a b c x : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (hx : x ∈ Set.Icc (-1:ℝ) 1) : 0 < centeredGain a b c x := by
  unfold centeredGain
  rcases le_total x 0 with h|h
  · rw [max_eq_left (neg_nonneg.mpr h), max_eq_right h]
    rcases h.eq_or_lt with rfl|h'
    · simpa using hb
    nlinarith [mul_pos ha (neg_pos.mpr h'), mul_nonneg hb.le (show 0 ≤ 1+x by linarith [hx.1])]
  · rw [max_eq_right (neg_nonpos.mpr h), max_eq_left h]
    rcases h.eq_or_lt with rfl|h'
    · simpa using hb
    nlinarith [mul_pos hc h', mul_nonneg hb.le (sub_nonneg.mpr hx.2)]

-- A positive common scale preserves the sign of J. On the chromatic
-- J = 0 plane it cancels the requested gain, leaving M unchanged.
def densityRay (g j m u v : ℝ) : Prop :=
  0 ≤ m ∧ u^2 + 50*v = j^2 + 50*m ∧ ∃ s : ℝ, 0 < s ∧ u = s*j ∧ v = s*(g*m)

def densityScale (g j m : ℝ) :=
  let r := Real.sqrt (j^2 + 50*m)
  let t := 25 * (g*m) / r
  if r = 0 then 1 else r / (Real.sqrt (j^2 + t^2) + t)

theorem density_root {g j m : ℝ} (hg : 0 < g) (hm : 0 ≤ m) :
    densityRay g j m (densityScale g j m * j) (densityScale g j m * (g*m)) := by
  let r := Real.sqrt (j^2 + 50*m)
  have hr : r^2 = j^2 + 50*m := Real.sq_sqrt (by positivity)
  by_cases h : r = 0
  · have hj : j = 0 := by nlinarith [sq_nonneg j]
    have hz : m = 0 := by nlinarith
    exact ⟨hm, by simp [hj, hz], 1, by norm_num, by simp [hj], by simp [hz]⟩
  have rp : 0 < r := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm h)
  let t := 25 * (g*m) / r
  let w := Real.sqrt (j^2 + t^2)
  have ht : t*r = 25 * (g*m) := div_mul_cancel₀ _ h
  have hw : w^2 = j^2 + t^2 := Real.sq_sqrt (by positivity)
  have hp : 0 < w+t := by
    rcases hm.eq_or_lt with hz|hz
    · have hj : j ≠ 0 := by intro e; rw [e, ← hz] at hr; nlinarith
      have wp : 0 < w := Real.sqrt_pos.mpr (by positivity)
      exact add_pos_of_pos_of_nonneg wp (by unfold t; positivity)
    · exact add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by unfold t; positivity)
  have hs : densityScale g j m = r / (w+t) := ite_eq_right h
  rw [hs]
  refine ⟨hm, ?_, _, div_pos rp hp, rfl, rfl⟩
  rw [← hr]
  field_simp
  linear_combination -r * hw - 2*(w+t) * ht

-- A positive Density edit on a chromatic, positive-J pixel trades
-- lightness for colorfulness. A hue rotation has no part in this law.
theorem density_deepens {g j m u v : ℝ} (hg : 1 < g) (hj : 0 < j) (hm : 0 < m)
    (a : densityRay g j m u v) : 0 < u ∧ u < j ∧ m < v := by
  obtain ⟨_, e, s, hs, rfl, rfl⟩ := a
  have hp := mul_pos hs hj
  have hu : s*j < j := by
    by_contra! h
    have hs1 : 1 ≤ s := le_of_mul_le_mul_right (by simpa using h : 1*j ≤ s*j) hj
    have hgm : m < g*m := by simpa using mul_lt_mul_of_pos_right hg hm
    have hmg : g*m ≤ s*(g*m) := by
      simpa using mul_le_mul_of_nonneg_right hs1 (hm.trans hgm).le
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (add_pos hp hj).le]
  exact ⟨hp, hu, by nlinarith [mul_pos (sub_pos.mpr hu) (add_pos hj hp)]⟩

theorem density_unique {g j m u v w z : ℝ} (hg : 0 < g)
    (a : densityRay g j m u v) (b : densityRay g j m w z) : u = w ∧ v = z := by
  obtain ⟨hm, ha, s, hs, rfl, rfl⟩ := a
  obtain ⟨_, hb, t, ht, rfl, rfl⟩ := b
  by_cases h : j = 0 ∧ m = 0
  · simp [h.1, h.2]
  have pos : 0 < (s+t)*j^2 + 50*(g*m) := by
    by_cases hj : j = 0
    · have hm' : 0 < m := lt_of_le_of_ne hm (fun e => h ⟨hj, e.symm⟩)
      positivity
    · positivity
  have eq : s = t := by
    apply mul_right_cancel₀ pos.ne'
    linear_combination ha - hb
  simp [eq]

theorem density_reciprocal {g j m u v : ℝ} (hg : 0 < g) (a : densityRay g j m u v) :
    densityRay g⁻¹ u v j m := by
  obtain ⟨hm, e, s, hs, rfl, rfl⟩ := a
  exact ⟨by positivity, e.symm, s⁻¹, inv_pos.mpr hs, by field_simp, by field_simp⟩

theorem density_round_trip {g j m : ℝ} (hg : 0 < g) (hm : 0 ≤ m) :
    let s := densityScale g j m
    let u := s*j
    let v := s*(g*m)
    let t := densityScale g⁻¹ u v
    t*u = j ∧ t*(g⁻¹*v) = m := by
  have h := density_reciprocal hg (density_root (j := j) hg hm)
  exact density_unique (inv_pos.mpr hg) (density_root (inv_pos.mpr hg) h.1) h

def warpStage (domain : Set ℝ) (angle gain : ℝ → ℝ) (x y : Pixel) : Prop :=
  x.2.2 ∈ domain ∧ densityRay (gain x.2.2) x.1 x.2.1 y.1 y.2.1 ∧
    y.2.2 = (if x.2.1 = 0 then x.2.2 else angle x.2.2)

theorem warp_forward {domain : Set ℝ} {angle gain : ℝ → ℝ} (hg : ∀ h, 0 < gain h) {x y z : Pixel}
    (a : warpStage domain angle gain x y) (b : warpStage domain angle gain x z) : y = z := by
  obtain ⟨j, m⟩ := density_unique (hg _) a.2.1 b.2.1
  exact Prod.ext j (Prod.ext m (a.2.2.trans b.2.2.symm))

theorem warp_inverse {domain : Set ℝ} {angle gain : ℝ → ℝ}
    (ha : StrictMonoOn angle domain) (hg : ∀ h, 0 < gain h) {x y z : Pixel}
    (a : warpStage domain angle gain x z) (b : warpStage domain angle gain y z) : x = y := by
  obtain ⟨dx,rx,ax⟩ := a
  obtain ⟨dy,ry,ay⟩ := b
  have zero : x.2.1 = 0 ↔ y.2.1 = 0 := by
    obtain ⟨s, hs, _, hx⟩ := rx.2.2
    obtain ⟨t, ht, _, hy⟩ := ry.2.2
    simpa [hs.ne', ht.ne', (hg x.2.2).ne', (hg y.2.2).ne'] using
      (show s * (gain x.2.2 * x.2.1) = 0 ↔ t * (gain y.2.2 * y.2.1) = 0 by rw [← hx, ← hy])
  have hue : x.2.2 = y.2.2 := by
    by_cases h : x.2.1 = 0
    · simpa [h, zero.mp h] using ax.symm.trans ay
    · apply ha.injOn dx dy
      simpa [h, mt zero.mpr h] using ax.symm.trans ay
  rw [hue] at rx
  obtain ⟨j,m⟩ := density_unique (inv_pos.mpr (hg _))
    (density_reciprocal (hg _) rx) (density_reciprocal (hg _) ry)
  exact Prod.ext j (Prod.ext m hue)

-- Tone scales both coordinates. At zero J, M can be nonzero, and the
-- limiting gain is the initial secant of the rational quadratic.
def toneGain (tone : ℝ → ℝ) (initial j : ℝ) :=
  if j = 0 then initial else tone |j| / |j|

theorem tone_gain_pos {tone : ℝ → ℝ} {initial : ℝ}
    (ht : StrictMonoOn tone (Set.Ici 0)) (h0 : tone 0 = 0)
    (hi : 0 < initial) (j : ℝ) : 0 < toneGain tone initial j := by
  unfold toneGain
  split
  · exact hi
  · rename_i h
    have hp := abs_pos.mpr h
    have he := ht (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hp.le) hp
    rw [h0] at he
    exact div_pos he hp

theorem tone_height {tone : ℝ → ℝ} {initial : ℝ}
    (ht : StrictMonoOn tone (Set.Ici 0)) (h0 : tone 0 = 0)
    (hi : 0 < initial) (j : ℝ) : |toneGain tone initial j * j| = tone |j| := by
  rw [abs_mul, abs_of_pos (tone_gain_pos ht h0 hi j)]
  by_cases h : j = 0
  · simp [h, h0]
  · rw [toneGain, ite_eq_right h, div_mul_cancel₀ _ (abs_pos.mpr h).ne']

def tonePixel (tone : ℝ → ℝ) (initial : ℝ) (x : Pixel) : Pixel :=
  (toneGain tone initial x.1 * x.1, toneGain tone initial x.1 * x.2.1, x.2.2)

theorem tone_injective {tone : ℝ → ℝ} {initial : ℝ}
    (ht : StrictMonoOn tone (Set.Ici 0)) (h0 : tone 0 = 0) (hi : 0 < initial) :
    Function.Injective (tonePixel tone initial) := by
  intro x y he
  simp only [tonePixel, Prod.mk.injEq] at he
  obtain ⟨hj,hm,hh⟩ := he
  have e := congrArg abs hj
  rw [tone_height ht h0 hi, tone_height ht h0 hi] at e
  have a := ht.injOn (Set.mem_Ici.mpr (abs_nonneg x.1)) (Set.mem_Ici.mpr (abs_nonneg y.1)) e
  have k : toneGain tone initial x.1 = toneGain tone initial y.1 := by
    have z : x.1 = 0 ↔ y.1 = 0 := by simpa only [abs_eq_zero] using (show |x.1| = 0 ↔ |y.1| = 0 by rw [a])
    simp only [toneGain, z, a]
  rw [k] at hj hm
  have h := (tone_gain_pos ht h0 hi y.1).ne'
  exact Prod.ext (mul_left_cancel₀ h hj) (Prod.ext (mul_left_cancel₀ h hm) hh)

end
end PerceptualGrade
