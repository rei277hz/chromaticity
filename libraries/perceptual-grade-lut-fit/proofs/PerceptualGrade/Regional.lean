import PerceptualGrade.Stages

namespace PerceptualGrade
noncomputable section

-- Each H–K magnitude selects one of the two stop controls and its fade.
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

def regionalStage (d w : ℝ → ℝ) : Stage :=
  rayStage Set.univ id id (fun _ => regionalGain d w)

theorem regional_raw {d w : ℝ → ℝ} {x y : Pixel}
    (h : regionalStage d w x y) (hj : x.1 ≠ 0) :
    y.1 ≠ 0 ∧ y.2.1 / |y.1| = regionalGain d w (hk x) * (x.2.1 / |x.1|) := by
  obtain ⟨_,_,_,_,_,k,hk0,j,c⟩ := h
  rw [j, c, abs_mul, abs_of_pos hk0, mul_div_mul_left _ _ hk0.ne', mul_div_assoc]
  exact ⟨mul_ne_zero hk0.ne' hj, rfl⟩

-- Zero J_A, neutrals and zero weighted stops all give the identity.
theorem regional_fixed {d w : ℝ → ℝ} {x : Pixel} (hc : 0 ≤ x.2.1)
    (h : x.1 = 0 ∨ x.2.1 = 0 ∨ w (hk x) * d (hk x) = 0) :
    regionalStage d w x x := by
  refine ⟨hc, Set.mem_univ _, hc, by simp, rfl, ?_⟩
  rcases h with j|c|z
  · have hp := regional_gain_pos d w (hk x)
    exact ⟨_, inv_pos.mpr hp, by simp [j], (inv_mul_cancel_left₀ hp.ne' _).symm⟩
  · exact ⟨1, zero_lt_one, by simp, by simp [c]⟩
  · exact ⟨1, zero_lt_one, by simp, by simp [regionalGain, z]⟩

-- Restoring H–K leaves the weight unchanged. Negating the control
-- reciprocates the chroma multiplier and reverses the ray rescaling.
theorem regional_negate {d w : ℝ → ℝ} {x y : Pixel}
    (h : regionalStage d w x y) : regionalStage (-d) w y x := by
  obtain ⟨cx,_,cy,angle,mag,k,hk0,j,c⟩ := h
  change hk y = hk x at mag
  have hue : y.2.2 = x.2.2 := by simpa using angle
  refine ⟨cy, Set.mem_univ _, cx, by simpa using hue.symm, mag.symm,
          k⁻¹, inv_pos.mpr hk0, ?_, ?_⟩
  · rw [j, inv_mul_cancel_left₀ hk0.ne']
  · have neg : regionalGain (-d) w (hk y) = (regionalGain d w (hk x))⁻¹ := by
      rw [mag, regionalGain, Pi.neg_apply, mul_neg, Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2)]
      rfl
    have hp := regional_gain_pos d w (hk x)
    dsimp only at c ⊢
    rw [neg, c, mul_left_comm (regionalGain d w (hk x))⁻¹ k,
        inv_mul_cancel_left₀ hp.ne', inv_mul_cancel_left₀ hk0.ne']

theorem regional_exact (d w : ℝ → ℝ) : reversible (regionalStage d w) :=
  ⟨fun _ _ _ => ray_forward, fun _ _ _ a b => ray_forward (regional_negate a) (regional_negate b)⟩

end
end PerceptualGrade
