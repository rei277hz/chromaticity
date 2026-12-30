import PerceptualGrade.Stages

namespace PerceptualGrade
noncomputable section

-- Each absolute J selects one of the two stop controls and its fade.
-- The gain is independent of both the later global edit and the UI axis.
def regionalGain (d w : ℝ → ℝ) (t : ℝ) := (2:ℝ) ^ (w t * d t)

theorem regional_gain_pos (d w : ℝ → ℝ) (t : ℝ) : 0 < regionalGain d w t :=
  Real.rpow_pos_of_pos (by norm_num) _

theorem regional_gain_bounds {d w : ℝ → ℝ} {t : ℝ}
    (hd : |d t| ≤ 2) (hw : w t ∈ Set.Icc 0 1) :
    regionalGain d w t ∈ Set.Icc (1/4) 4 := by
  have lo : -(2:ℝ) ≤ w t * d t := by
    linarith [hw.2, mul_le_mul_of_nonneg_left (abs_le.mp hd).1 hw.1]
  have hi : w t * d t ≤ (2:ℝ) := by
    linarith [hw.2, mul_le_mul_of_nonneg_left (abs_le.mp hd).2 hw.1]
  have p : (2:ℝ) ^ (2:ℝ) = 4 := by rw [Real.rpow_two]; norm_num
  have base : (1:ℝ) ≤ 2 := by norm_num
  have lower := Real.rpow_le_rpow_of_exponent_le base lo
  have upper := Real.rpow_le_rpow_of_exponent_le base hi
  rw [Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2), p, ← one_div] at lower
  rw [p] at upper
  exact ⟨lower, upper⟩

def regionalPixel (d w : ℝ → ℝ) (x : Pixel) : Pixel :=
  (x.1, regionalGain d w |x.1| * x.2.1, x.2.2)

def regionalStage (d w : ℝ → ℝ) : Stage := exact (regionalPixel d w)

theorem regional_raw (d w : ℝ → ℝ) (x : Pixel) :
    (regionalPixel d w x).2.1 / |x.1| = regionalGain d w |x.1| * (x.2.1 / |x.1|) :=
  mul_div_assoc _ _ _

theorem regional_zero_j (d w : ℝ → ℝ) (m h : ℝ) :
    regionalPixel d w (0,m,h) = (0,regionalGain d w 0 * m,h) := by simp [regionalPixel]

theorem regional_negate (d w : ℝ → ℝ) (x : Pixel) :
    regionalPixel (-d) w (regionalPixel d w x) = x := by
  have neg : regionalGain (-d) w |x.1| = (regionalGain d w |x.1|)⁻¹ := by
    simp only [regionalGain, Pi.neg_apply, mul_neg, Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2)]
  simp only [regionalPixel, neg, inv_mul_cancel_left₀ (regional_gain_pos d w |x.1|).ne']

theorem regional_exact (d w : ℝ → ℝ) : reversible (regionalStage d w) :=
  exact_of_left (g := regionalPixel (-d) w) (regional_negate d w)

end
end PerceptualGrade
