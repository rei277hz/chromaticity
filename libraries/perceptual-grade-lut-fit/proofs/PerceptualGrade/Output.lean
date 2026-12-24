import PGDependencies
namespace PerceptualGrade
noncomputable section

-- Channel and reach are normalized by the positive peak. w = 1-threshold.
def mapped (x w r : ℝ) :=
  if r = 0 ∨ w = 0 then max x 0 else
  if w ≤ x then x else if x ≤ -r then 0 else
  max x 0 + (w*r/(2*(w+r))) * (if x < 0 then 1+x/r else 1-x/w)^2

theorem output_bounds {x w r : ℝ} (hx : x ≤ 1) (hw : w ∈ Set.Icc (0:ℝ) 1)
    (hr : 0 ≤ r) : mapped x w r ∈ Set.Icc (0:ℝ) 1 := by
  unfold mapped
  by_cases h : r = 0 ∨ w = 0
  · rw [ite_eq_left h]
    exact ⟨le_max_right _ _, max_le hx zero_le_one⟩
  rw [ite_eq_right h]
  have wp := lt_of_le_of_ne hw.1 (Ne.symm (fun e => h (Or.inr e)))
  have rp := lt_of_le_of_ne hr (Ne.symm (fun e => h (Or.inl e)))
  by_cases a : w ≤ x
  · rw [ite_eq_left a]
    exact ⟨hw.1.trans a, hx⟩
  rw [ite_eq_right a]
  by_cases b : x ≤ -r
  · rw [ite_eq_left b]
    exact ⟨le_rfl, zero_le_one⟩
  rw [ite_eq_right b]
  have join : w*r/(2*(w+r)) ≤ w := by
    apply (div_le_iff₀ (by positivity)).mpr
    nlinarith [mul_pos wp rp]
  constructor
  · exact add_nonneg (le_max_right _ _) (by positivity)
  apply le_trans _ hw.2
  by_cases n : x < 0
  · rw [ite_eq_left n, max_eq_right n.le, zero_add]
    have u : -1 ≤ x/r := (le_div_iff₀ rp).mpr (by linarith)
    have v : x/r ≤ 0 := div_nonpos_of_nonpos_of_nonneg n.le hr
    exact le_trans (mul_le_of_le_one_right (by positivity) (by nlinarith)) join
  rw [ite_eq_right n, max_eq_left (le_of_not_gt n)]
  have u : 0 ≤ x/w := div_nonneg (le_of_not_gt n) wp.le
  have v : x/w ≤ 1 := (div_le_iff₀ wp).mpr (by linarith)
  have bound := mul_le_mul join (show (1-x/w)^2 ≤ 1-x/w by nlinarith)
    (sq_nonneg _) hw.1
  rw [mul_sub, mul_div_cancel₀ _ wp.ne'] at bound
  linarith

theorem output_peak {w r : ℝ} (hw : w ≤ 1) : mapped 1 w r = 1 := by
  simp [mapped, hw]

theorem output_loses_negatives {x : ℝ} (h : x < 0) (w : ℝ) :
    mapped x w 0 = mapped 0 w 0 := by simp [mapped, max_eq_right h.le]

-- The native vector kernel evaluates only the selected half-width.
-- As in Blender, division by zero in this expression returns zero.
def mappedLane (x w r : ℝ) :=
  let side := if 0 < x then w else r
  let t := 1 - min |x| side / side
  max x 0 + (w*r/(2*(w+r))) * t^2

theorem output_lane_matches {x w r : ℝ} (hw : 0 ≤ w) (hr : 0 ≤ r) :
    mappedLane x w r = mapped x w r := by
  by_cases hard : r = 0 ∨ w = 0
  · rcases hard with h|h <;> simp [mappedLane, mapped, h]
  have wp : 0 < w := lt_of_le_of_ne hw (Ne.symm (fun e => hard (Or.inr e)))
  have rp : 0 < r := lt_of_le_of_ne hr (Ne.symm (fun e => hard (Or.inl e)))
  rw [mapped, ite_eq_right hard]
  by_cases hi : w ≤ x
  · have hx := lt_of_lt_of_le wp hi
    simp [mappedLane, hi, hx, abs_of_pos hx, wp.ne', max_eq_left hx.le]
  rw [ite_eq_right hi]
  by_cases lo : x ≤ -r
  · have hx : x < 0 := by linarith
    have ha : r ≤ -x := by linarith
    simp [mappedLane, lo, not_lt.mpr hx.le, abs_of_neg hx, min_eq_right ha,
      rp.ne', max_eq_right hx.le]
  rw [ite_eq_right lo]
  rcases lt_trichotomy x 0 with hx|hx|hx
  · have ha : -x ≤ r := by linarith
    simp [mappedLane, hx, not_lt.mpr hx.le, abs_of_neg hx, min_eq_left ha, neg_div]
  · simp [mappedLane, hx, min_eq_left hr]
  · simp [mappedLane, hx, not_lt.mpr hx.le, abs_of_pos hx, min_eq_left (le_of_not_ge hi)]

end
end PerceptualGrade
