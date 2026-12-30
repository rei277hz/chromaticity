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

def warpStage (domain : Set ℝ) (angle gain : ℝ → ℝ) (x y : Pixel) : Prop :=
  x.2.2 ∈ domain ∧ y.1 = x.1 ∧ y.2.1 = gain x.2.2 * x.2.1 ∧
    y.2.2 = (if x.2.1 = 0 then x.2.2 else angle x.2.2)

theorem warp_forward {domain : Set ℝ} {angle gain : ℝ → ℝ} {x y z : Pixel}
    (a : warpStage domain angle gain x y) (b : warpStage domain angle gain x z) : y = z :=
  Prod.ext (a.2.1.trans b.2.1.symm)
    (Prod.ext (a.2.2.1.trans b.2.2.1.symm) (a.2.2.2.trans b.2.2.2.symm))

theorem warp_inverse {domain : Set ℝ} {angle gain : ℝ → ℝ}
    (ha : StrictMonoOn angle domain) (hg : ∀ h, 0 < gain h) {x y z : Pixel}
    (a : warpStage domain angle gain x z) (b : warpStage domain angle gain y z) : x = y := by
  obtain ⟨dx,jx,mx,ax⟩ := a
  obtain ⟨dy,jy,my,ay⟩ := b
  have zero : x.2.1 = 0 ↔ y.2.1 = 0 := by
    simpa [(hg x.2.2).ne', (hg y.2.2).ne'] using (show gain x.2.2 * x.2.1 = 0 ↔ gain y.2.2 * y.2.1 = 0 by rw [← mx, ← my])
  have hue : x.2.2 = y.2.2 := by
    by_cases h : x.2.1 = 0
    · simpa [h, zero.mp h] using ax.symm.trans ay
    · apply ha.injOn dx dy
      simpa [h, mt zero.mpr h] using ax.symm.trans ay
  rw [hue] at mx
  exact Prod.ext (jx.symm.trans jy) (Prod.ext (mul_left_cancel₀ (hg _).ne' (mx.symm.trans my)) hue)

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
