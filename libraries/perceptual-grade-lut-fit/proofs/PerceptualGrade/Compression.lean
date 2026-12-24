import PerceptualGrade.Appearance

namespace PerceptualGrade
noncomputable section

def compressRadius (s p c : ℝ) :=
  if c ≤ p then c else p + 100*(shoulder s (Real.sqrt ((c-p)/100)))^2

theorem radius_round_trip {s : ℝ} (hs : 0 ≤ s) (p c : ℝ) :
    compressRadius (-s) p (compressRadius s p c) = c := by
  by_cases h : c ≤ p
  · simp [compressRadius, h]
  have h0 : 0 < (c-p)/100 := by linarith
  have hx := Real.sqrt_pos.mpr h0
  have hy : 0 < shoulder s (Real.sqrt ((c-p)/100)) := by unfold shoulder; positivity
  have hz : p < p + 100*(shoulder s (Real.sqrt ((c-p)/100)))^2 :=
    lt_add_of_pos_right p (by positivity)
  unfold compressRadius
  rw [ite_eq_right h, ite_eq_right (not_le.mpr hz), add_sub_cancel_left,
      compression_nonnegative hs hx.le, (compression_excess hs hx.le).2.2, Real.sq_sqrt h0.le]
  ring

-- Use the same intersection for both directions. Its uniqueness follows
-- from compression_join_unique. A join outside the compressed part of
-- the ray is harmless, since compressRadius is the identity up to it.
def polarity (j : ℝ) : ℝ := if j < 0 then -1 else 1

def steer (join : ℝ → ℝ) (s slope j c : ℝ) : ℝ × ℝ :=
  if j = 0 then (0, compressRadius s 0 c)
  else
    let u := axis |j| - slope*c
    let y := compressRadius s (join u) c
    (polarity j * unaxis (u + slope*y), y)

theorem steer_inverse (join : ℝ → ℝ) {s : ℝ} (hs : 0 ≤ s) (slope j c : ℝ) :
    steer join (-s) slope (steer join s slope j c).1 (steer join s slope j c).2 = (j,c) := by
  by_cases h : j = 0
  · simp [h, steer, radius_round_trip hs]
  let u := axis |j| - slope*c
  let y := compressRadius s (join u) c
  let v := u + slope*y
  have hp := (axis_surjective v).1
  have ha : |polarity j * unaxis v| = unaxis v := by
    unfold polarity
    split <;> simp [abs_of_pos hp]
  have hn : polarity j * unaxis v ≠ 0 := abs_pos.mp (ha.symm ▸ hp)
  have he : polarity (polarity j * unaxis v) = polarity j := by
    by_cases neg : j < 0
    · simp [polarity, neg, hp]
    · simp [polarity, neg, not_lt.mpr hp.le]
  have hm : polarity j * |j| = j := by
    by_cases neg : j < 0
    · simp [polarity, neg, abs_of_neg neg]
    · simp [polarity, neg, abs_of_nonneg (le_of_not_gt neg)]
  have hs' : steer join s slope j c = (polarity j * unaxis v, y) := by
    simp only [steer, ite_eq_right h]; rfl
  rw [hs']
  simp only [steer, ite_eq_right hn, ha, (axis_surjective v).2, he]
  rw [show v - slope*y = u by unfold v; ring,
      show compressRadius (-s) (join u) y = c from radius_round_trip hs _ _,
      show u + slope*c = axis |j| by unfold u; ring,
      axis_inverse (abs_pos.mpr h), hm]

def contrastRadius (a g j c : ℝ) := g * sat a |j| c

theorem contrast_radius_inverse {a g c : ℝ} (ha : 0 < a) (hg : 0 < g)
    (hc : 0 ≤ c) (j : ℝ) :
    sat a⁻¹ |j| (contrastRadius a g j c / g) = c := by
  rw [contrastRadius, mul_div_cancel_left₀ _ hg.ne', sat_inverse ha (abs_nonneg j) hc]

end
end PerceptualGrade
