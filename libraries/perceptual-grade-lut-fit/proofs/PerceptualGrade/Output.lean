import PGDependencies

namespace PerceptualGrade
noncomputable section

-- A forward-only bound on the fixed half-power shoulder. It bounds the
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

def clip (x : ℝ) := max x 0

theorem clip_idempotent (x : ℝ) : clip (clip x) = clip x := by simp [clip]

theorem clip_nonnegative (x : ℝ) : 0 ≤ clip x := le_max_right _ _

end
end PerceptualGrade
