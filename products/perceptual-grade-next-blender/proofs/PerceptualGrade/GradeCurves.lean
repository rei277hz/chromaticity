import PGDependencies

namespace PerceptualGrade
noncomputable section
open Set

/-- At fixed signed lightness the tonal target depends only on its
absolute value. All opponent vectors receive the same translation. -/
def adaptance (target : ℝ → ℝ × ℝ) (j : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  p + target |j|

theorem adaptance_inverse (target : ℝ → ℝ × ℝ) (j : ℝ) :
    Function.LeftInverse (fun q => q - target |j|) (adaptance target j) ∧
    Function.RightInverse (fun q => q - target |j|) (adaptance target j) := by
  constructor <;> intro p <;> simp [adaptance]

theorem adaptance_displacement (target : ℝ → ℝ × ℝ) (j : ℝ) (p : ℝ × ℝ) :
    adaptance target j p - p = target |j| := by
  simp [adaptance]

theorem adaptance_black (target : ℝ → ℝ × ℝ) (h : target 0 = 0) (p : ℝ × ℝ) :
    adaptance target 0 p = p := by
  simp [adaptance, h]

/-- Exponentiating faded stops is equivalent to using a = stops * log 2. -/
def appearanceRadius (a k x : ℝ) : ℝ := x * Real.exp (a*x/(x+k))

theorem appearance_radius_derivative (a k x : ℝ) (hd : x+k ≠ 0) :
    HasDerivAt (appearanceRadius a k)
      (Real.exp (a*x/(x+k)) * (1+a*x*k/(x+k)^2)) x := by
  have h := (hasDerivAt_id x).mul ((((hasDerivAt_id x).const_mul a).div
    ((hasDerivAt_id x).add_const k) hd).exp)
  convert h using 1
  · funext y
    simp [appearanceRadius, div_eq_mul_inv]
  · simp
    field_simp
    ring

/-- Monotonicity holds over the full ±4-stop slider, including zero lightness. -/
theorem appearance_radius_strict_mono (stops k : ℝ) (hs : -4 ≤ stops)
    (hk : 0 ≤ k) : StrictMonoOn (appearanceRadius (stops*Real.log 2) k) (Ici 0) := by
  let a := stops*Real.log 2
  have ha : -4 < a := by
    have hl := Real.log_lt_sub_one_of_pos (by norm_num : 0 < (2:ℝ)) (by norm_num)
    have hp := Real.log_pos (by norm_num : 1 < (2:ℝ))
    dsimp [a]
    nlinarith [mul_le_mul_of_nonneg_right hs hp.le]
  by_cases hz : k = 0
  · subst k
    have he (x : ℝ) : appearanceRadius a 0 x = x*Real.exp a := by
      by_cases hx : x = 0
      · simp [hx, appearanceRadius]
      · simp [appearanceRadius, hx]
    intro x _ y _ hxy
    exact (he x).trans_lt ((mul_lt_mul_of_pos_right hxy (Real.exp_pos a)).trans_eq (he y).symm)
  · have hk' : 0 < k := lt_of_le_of_ne hk (Ne.symm hz)
    apply strictMonoOn_of_deriv_pos (convex_Ici 0)
    · intro x hx
      exact (appearance_radius_derivative a k x (ne_of_gt (add_pos_of_nonneg_of_pos hx hk'))).continuousAt.continuousWithinAt
    · intro x hx
      have hx' : 0 ≤ x := interior_subset hx
      have hd := add_pos_of_nonneg_of_pos hx' hk'
      rw [(appearance_radius_derivative a k x hd.ne').deriv]
      apply mul_pos (Real.exp_pos _)
      apply (mul_pos_iff_of_pos_right (sq_pos_of_pos hd)).mp
      have he : (1 + a*x*k/(x+k)^2)*(x+k)^2 = (x+k)^2 + a*x*k := by
        field_simp
      rw [he]
      by_cases hzero : x = 0
      · simp [hzero, sq_pos_of_pos hk']
      · have hxk := mul_pos (lt_of_le_of_ne hx' (Ne.symm hzero)) hk'
        nlinarith only [mul_lt_mul_of_pos_right ha hxk, sq_nonneg (x-k)]

end
end PerceptualGrade
