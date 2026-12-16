import PerceptualGrade.Basic

namespace PerceptualGrade
noncomputable section
open Set

/-- The reciprocal tails and central unit-slope segment of pg_chroma_axis. -/
def directFocusAxis (shadow highlight white x : ℝ) : ℝ :=
  if x < shadow then shadow + shadow * (x - shadow) / x
  else if highlight < x then
    highlight + (white - highlight) * (x - highlight) / (white - x)
  else x

/-- Subtracting the identity leaves two signed tail corrections. -/
theorem direct_focus_axis_corrections (shadow highlight white x : ℝ)
    (horder : shadow ≤ highlight) (hx : x ∈ Ioo (0 : ℝ) white) :
    directFocusAxis shadow highlight white x =
      x - (max (shadow - x) 0)^2 / x + (max (x - highlight) 0)^2 / (white - x) := by
  obtain ⟨hx0, hxw⟩ := hx
  unfold directFocusAxis
  by_cases hs : x < shadow
  · simp only [hs, ↓reduceIte]
    rw [max_eq_left (sub_nonneg.mpr hs.le),
      max_eq_right (sub_nonpos.mpr (hs.le.trans horder)), zero_pow (by decide : 2 ≠ 0),
      zero_div, add_zero]
    field_simp
    ring
  simp only [hs, ↓reduceIte]
  rw [max_eq_right (sub_nonpos.mpr (le_of_not_gt hs)),
    zero_pow (by decide : 2 ≠ 0), zero_div, sub_zero]
  by_cases hh : highlight < x
  · simp only [hh, ↓reduceIte]
    rw [max_eq_left (sub_nonneg.mpr hh.le)]
    have hd : 0 < white - x := sub_pos.mpr hxw
    field_simp
    ring
  simp only [hh, ↓reduceIte]
  rw [max_eq_right (sub_nonpos.mpr (le_of_not_gt hh)),
    zero_pow (by decide : 2 ≠ 0), zero_div, add_zero]

private theorem correction_le {a b d e : ℝ} (hab : a ≤ b)
    (hd : 0 < d) (hde : d ≤ e) :
    (max a 0)^2 / e ≤ (max b 0)^2 / d := by
  have hsquare : (max a 0)^2 ≤ (max b 0)^2 :=
    pow_le_pow_left₀ (le_max_right a 0) (max_le_max hab le_rfl) 2
  have he : 0 < e := lt_of_lt_of_le hd hde
  apply (div_le_div_iff₀ he hd).2
  calc
    (max a 0)^2 * d ≤ (max b 0)^2 * d :=
      mul_le_mul_of_nonneg_right hsquare hd.le
    _ ≤ (max b 0)^2 * e :=
      mul_le_mul_of_nonneg_left hde (sq_nonneg (max b 0))

/-- The measured axis expands every interval by at least its input width. -/
theorem direct_focus_axis_expands_interval (shadow highlight white : ℝ)
    (horder : shadow ≤ highlight) {x y : ℝ}
    (hx : x ∈ Ioo (0 : ℝ) white) (hy : y ∈ Ioo (0 : ℝ) white)
    (hxy : x ≤ y) :
    y - x ≤ directFocusAxis shadow highlight white y -
      directFocusAxis shadow highlight white x := by
  have hlow : (max (shadow - y) 0)^2 / y ≤
      (max (shadow - x) 0)^2 / x := by
    exact correction_le (sub_le_sub_left hxy shadow) hx.1 hxy
  have hhigh : (max (x - highlight) 0)^2 / (white - x) ≤
      (max (y - highlight) 0)^2 / (white - y) := by
    exact correction_le (sub_le_sub_right hxy highlight)
      (sub_pos.mpr hy.2) (sub_le_sub_left hxy white)
  rw [direct_focus_axis_corrections _ _ _ x horder hx,
    direct_focus_axis_corrections _ _ _ y horder hy]
  linarith only [hlow, hhigh]

/-- This covers both the height inversion (rate = 0) and the path's
    intersection with the knee (rate = slope * knee, bounded above by 0.9). -/
theorem direct_focus_axis_strict_mono (shadow highlight white rate : ℝ)
    (horder : shadow ≤ highlight) (hrate : rate < 1) :
    StrictMonoOn (fun x => directFocusAxis shadow highlight white x - rate * x)
      (Ioo (0 : ℝ) white) := by
  intro x hx y hy hxy
  have hexpand := direct_focus_axis_expands_interval shadow highlight white horder hx hy hxy.le
  have hlinear := mul_pos (sub_pos.mpr hrate) (sub_pos.mpr hxy)
  change directFocusAxis shadow highlight white x - rate * x <
    directFocusAxis shadow highlight white y - rate * y
  linarith only [hexpand, hlinear]

theorem direct_focus_axis_intersection_unique (shadow highlight white rate position : ℝ)
    (horder : shadow ≤ highlight) (hrate : rate < 1)
    {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) white) (hy : y ∈ Ioo (0 : ℝ) white)
    (hxeq : directFocusAxis shadow highlight white x - rate * x = position)
    (hyeq : directFocusAxis shadow highlight white y - rate * y = position) :
    x = y := by
  apply (direct_focus_axis_strict_mono shadow highlight white rate horder hrate).injOn hx hy
  exact hxeq.trans hyeq.symm

/-- The exact inverse is specified by the path equation on the open interval. -/
def directFocusAxisIntersection
    (shadow highlight white rate position : ℝ) : ℝ :=
  Classical.epsilon (fun x => x ∈ Ioo (0 : ℝ) white ∧
    directFocusAxis shadow highlight white x - rate * x = position)

theorem direct_focus_axis_intersection_spec
    (shadow highlight white rate position : ℝ)
    (hExists : ∃ x, x ∈ Ioo (0 : ℝ) white ∧
      directFocusAxis shadow highlight white x - rate * x = position) :
    directFocusAxisIntersection shadow highlight white rate position ∈
        Ioo (0 : ℝ) white ∧
      directFocusAxis shadow highlight white
          (directFocusAxisIntersection shadow highlight white rate position) -
        rate * directFocusAxisIntersection shadow highlight white rate position =
          position := by
  exact Classical.epsilon_spec hExists

/-- Multiplying by x * (white - x) removes the two poles. The resulting
    continuous equation has opposite signs at the endpoints for every position. -/
theorem direct_focus_axis_intersection_exists_unique
    (shadow highlight white rate position : ℝ)
    (hshadow : 0 < shadow) (horder : shadow ≤ highlight)
    (hhighlight : highlight < white) (hrate : rate < 1) :
    ∃! x, x ∈ Ioo (0 : ℝ) white ∧
      directFocusAxis shadow highlight white x - rate * x = position := by
  let f (x : ℝ) :=
    (x - rate * x - position) * x * (white - x)
      - (max (shadow - x) 0)^2 * (white - x) + (max (x - highlight) 0)^2 * x
  have hw := (hshadow.trans_le horder).trans hhighlight
  have hc : Continuous f := by unfold f; fun_prop
  have h0 : f 0 < 0 := by
    simp only [f, mul_zero, zero_mul, sub_zero, max_eq_left hshadow.le,
      zero_sub, add_zero]
    exact neg_neg_of_pos (by positivity)
  have h1 : 0 < f white := by
    have hh := sub_pos.mpr hhighlight
    simp only [f, sub_self, mul_zero, zero_add, max_eq_left hh.le]
    positivity
  obtain ⟨x, hx', hf⟩ := intermediate_value_Icc hw.le hc.continuousOn
    (show (0 : ℝ) ∈ Icc (f 0) (f white) from ⟨h0.le, h1.le⟩)
  have hx : x ∈ Ioo (0 : ℝ) white := by
    refine ⟨lt_of_le_of_ne hx'.1 ?_, lt_of_le_of_ne hx'.2 ?_⟩
    · intro heq
      exact h0.ne (heq ▸ hf)
    · intro heq
      exact h1.ne' (heq ▸ hf)
  have he : directFocusAxis shadow highlight white x - rate * x = position := by
    rw [direct_focus_axis_corrections _ _ _ x horder hx]
    have hx0 := hx.1
    have hxw := sub_pos.mpr hx.2
    unfold f at hf
    field_simp
    linarith only [hf]
  refine ⟨x, ⟨hx, he⟩, ?_⟩
  intro y hy
  exact direct_focus_axis_intersection_unique shadow highlight white rate position
    horder hrate hy.1 hx hy.2 he

theorem direct_focus_axis_intersection_left
    (shadow highlight white rate : ℝ)
    (horder : shadow ≤ highlight) (hrate : rate < 1)
    {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) white) :
    directFocusAxisIntersection shadow highlight white rate
        (directFocusAxis shadow highlight white x - rate * x) = x := by
  have hExists : ∃ y, y ∈ Ioo (0 : ℝ) white ∧
      directFocusAxis shadow highlight white y - rate * y =
        directFocusAxis shadow highlight white x - rate * x :=
    ⟨x, hx, rfl⟩
  have hspec := direct_focus_axis_intersection_spec shadow highlight white rate
    (directFocusAxis shadow highlight white x - rate * x) hExists
  exact direct_focus_axis_intersection_unique shadow highlight white rate
    (directFocusAxis shadow highlight white x - rate * x) horder hrate
    hspec.1 hx hspec.2 rfl

end
end PerceptualGrade
