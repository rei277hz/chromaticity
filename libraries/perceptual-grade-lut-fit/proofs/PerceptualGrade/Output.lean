import PGDependencies

namespace PerceptualGrade
noncomputable section

-- Historical PG 0.1.3 half-power shoulder. See Compression.lean for PG 0.1.4.
-- This forward-only bound describes the
-- retained excess against the calibrated capacity, not an exact RGB cone.
def retained (e w : ℝ) :=
  min e w / (1 + Real.sqrt (min e w / max e w))^2

theorem retained_bounds {e w : ℝ} (he : 0 ≤ e) (hw : 0 ≤ w) :
    0 ≤ retained e w ∧ retained e w ≤ min e w := by
  have h := le_min he hw
  unfold retained
  constructor
  · exact div_nonneg h (sq_nonneg _)
  · apply div_le_self h
    nlinarith [Real.sqrt_nonneg (min e w / max e w)]

def shoulder (c start capacity : ℝ) :=
  start + retained (c - start) (capacity - start)

theorem shoulder_bounds {c start capacity : ℝ} (hs : 0 ≤ start)
    (hc : start ≤ c) (hb : start ≤ capacity) :
    0 ≤ shoulder c start capacity ∧ shoulder c start capacity ≤ min c capacity := by
  have h := retained_bounds (sub_nonneg.mpr hc) (sub_nonneg.mpr hb)
  unfold shoulder
  exact ⟨add_nonneg hs h.1, le_min (by linarith [(le_min_iff.mp h.2).1])
    (by linarith [(le_min_iff.mp h.2).2])⟩

theorem strength_bounds {c target s : ℝ} (hs : s ∈ Set.Icc 0 1) (hc : target ≤ c) :
    target ≤ (1-s)*c+s*target ∧ (1-s)*c+s*target ≤ c := by
  constructor
  · linarith [mul_nonneg (sub_nonneg.mpr hs.2) (sub_nonneg.mpr hc)]
  · linarith [mul_nonneg hs.1 (sub_nonneg.mpr hc)]

-- b and moved are the two capacity lookups, at the incoming and outgoing
-- lightness. Their ratio can vary with hue, Density and Strength.
def relativeTarget (c start b : ℝ) :=
  if c ≤ start then c else shoulder c start b

def relativeBlend (c start b s : ℝ) :=
  (1-s)*c + s*relativeTarget c start b

def relativeChroma (c start b moved s : ℝ) :=
  if b = 0 then (1-s)*c else relativeBlend c start b s / b * moved

theorem relative_target_bounds {c start b : ℝ} (hc : 0 ≤ c) (hk : start ∈ Set.Icc 0 b) :
    0 ≤ relativeTarget c start b ∧ relativeTarget c start b ≤ min c b := by
  by_cases h : c ≤ start
  · rw [relativeTarget, ite_eq_left h]
    exact ⟨hc, le_min le_rfl (h.trans hk.2)⟩
  · rw [relativeTarget, ite_eq_right h]
    exact shoulder_bounds hk.1 (lt_of_not_ge h).le hk.2

theorem relative_ratio {c start b moved s : ℝ} (hb : 0 < b) (hm : 0 < moved) :
    relativeChroma c start b moved s / moved = relativeBlend c start b s / b := by
  apply (div_eq_iff hm.ne').mpr
  rw [relativeChroma, ite_eq_right hb.ne']

theorem relative_contraction {c start b moved s : ℝ} (hc : 0 ≤ c) (hk : start ∈ Set.Icc 0 b)
    (hb : 0 < b) (hm : 0 < moved) (hs : s ∈ Set.Icc 0 1) :
    relativeChroma c start b moved s / moved ∈ Set.Icc 0 (c/b) := by
  have h := relative_target_bounds hc hk
  have r := strength_bounds hs (le_min_iff.mp h.2).1
  rw [relative_ratio hb hm]
  exact ⟨div_nonneg (h.1.trans r.1) hb.le, div_le_div_of_nonneg_right r.2 hb.le⟩

-- The two strengths may produce different lightnesses. Normalizing each
-- by its own capacity makes the response nonincreasing across the slider.
theorem relative_strength {c start b m₁ m₂ s₁ s₂ : ℝ} (hc : 0 ≤ c) (hk : start ∈ Set.Icc 0 b)
    (hb : 0 < b) (h₁ : 0 < m₁) (h₂ : 0 < m₂) (hs : s₁ ≤ s₂) :
    relativeChroma c start b m₂ s₂ / m₂ ≤ relativeChroma c start b m₁ s₁ / m₁ := by
  rw [relative_ratio hb h₂, relative_ratio hb h₁]
  apply div_le_div_of_nonneg_right _ hb.le
  have h := (le_min_iff.mp (relative_target_bounds hc hk).2).1
  unfold relativeBlend
  linarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr h)]

theorem relative_full_bound {c start b moved : ℝ} (hc : 0 ≤ c) (hk : start ∈ Set.Icc 0 b)
    (hm : 0 ≤ moved) : relativeChroma c start b moved 1 ∈ Set.Icc 0 moved := by
  rcases (hk.1.trans hk.2).eq_or_lt with hz | hb
  · rw [relativeChroma, ite_eq_left hz.symm, sub_self, zero_mul]
    exact ⟨le_rfl, hm⟩
  have h := relative_target_bounds hc hk
  have bound : relativeTarget c start b / b ≤ 1 :=
    (div_le_iff₀ hb).mpr (by simpa using (le_min_iff.mp h.2).2)
  rw [relativeChroma, ite_eq_right hb.ne', relativeBlend, sub_self, zero_mul, zero_add, one_mul]
  exact ⟨mul_nonneg (div_nonneg h.1 hb.le) hm, by simpa using mul_le_mul_of_nonneg_right bound hm⟩

-- The cancellation-resistant displacement in the kernel is exactly the
-- difference of two compact chroma coordinates.
def relativeDelta (c b u : ℝ) := -((c-u)/(c+b)) * (b/(u+b))

theorem relative_delta_formula {c b u : ℝ} (hc : 0 ≤ c) (hb : 0 < b) (hu : 0 ≤ u) :
    relativeDelta c b u = u/(u+b) - c/(c+b) := by
  unfold relativeDelta
  field_simp
  ring

theorem relative_density {c b u d₁ d₂ : ℝ} (hb : 0 ≤ b) (hu : u ∈ Set.Icc 0 c) (hd : d₁ ≤ d₂) :
    0 < (2:ℝ)^(4*d₂*relativeDelta c b u) ∧
    (2:ℝ)^(4*d₂*relativeDelta c b u) ≤ (2:ℝ)^(4*d₁*relativeDelta c b u) := by
  have h : relativeDelta c b u ≤ 0 := mul_nonpos_of_nonpos_of_nonneg
    (neg_nonpos.mpr (div_nonneg (sub_nonneg.mpr hu.2) (add_nonneg (hu.1.trans hu.2) hb)))
    (div_nonneg hb (add_nonneg hu.1 hb))
  refine ⟨Real.rpow_pos_of_pos (by norm_num) _, ?_⟩
  apply Real.rpow_le_rpow_of_exponent_le (by norm_num : (1:ℝ) ≤ 2)
  exact mul_le_mul_of_nonpos_right (mul_le_mul_of_nonneg_left hd (by norm_num)) h

def clip (x : ℝ) := max x 0

theorem clip_idempotent (x : ℝ) : clip (clip x) = clip x := by simp [clip]

theorem clip_nonnegative (x : ℝ) : 0 ≤ clip x := le_max_right _ _

end
end PerceptualGrade
