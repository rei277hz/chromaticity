import PGDependencies

namespace PerceptualGrade
noncomputable section

-- The pivot is |J_A| times the decoded fixed saturation. At J_A=0 the
-- upper branch is linear, including at zero chroma.
def sat (a p x : ℝ) : ℝ :=
  if x < p then x*p/(a*(p-x)+x) else p+a*(x-p)

theorem sat_inverse {a p x : ℝ} (ha : 0 < a) (_hp : 0 ≤ p) (hx : 0 ≤ x) :
    sat a⁻¹ p (sat a p x) = x := by
  by_cases h : x < p
  · have h0 := lt_of_le_of_lt hx h
    have h1 := sub_pos.mpr h
    have hd : 0 < a*(p-x)+x := by positivity
    have k : x*p/(a*(p-x)+x) < p := by
      apply (div_lt_iff₀ hd).mpr
      linarith [mul_pos h0 (mul_pos ha h1)]
    unfold sat
    rw [ite_eq_left h, ite_eq_left k]
    have hg : 0 < a⁻¹*(p-x*p/(a*(p-x)+x)) + x*p/(a*(p-x)+x) :=
      add_pos_of_pos_of_nonneg (mul_pos (inv_pos.mpr ha) (sub_pos.mpr k)) (by positivity)
    apply (div_eq_iff hg.ne').mpr
    field_simp
    ring
  · have k : p ≤ p+a*(x-p) := le_add_of_nonneg_right (mul_nonneg ha.le (sub_nonneg.mpr (le_of_not_gt h)))
    unfold sat
    rw [ite_eq_right h, ite_eq_right (not_lt.mpr k)]
    field_simp
    ring

def contrastRadius (a g j c : ℝ) := g * sat a |j| c

theorem contrast_radius_inverse {a g c : ℝ} (ha : 0 < a) (hg : 0 < g)
    (hc : 0 ≤ c) (j : ℝ) :
    sat a⁻¹ |j| (contrastRadius a g j c / g) = c := by
  rw [contrastRadius, mul_div_cancel_left₀ _ hg.ne', sat_inverse ha (abs_nonneg j) hc]

-- In cone-opponent coordinates five-pair Toning is a shear for every
-- displacement law (including smooth black fade and linear extrapolation).
def toning (f : ℝ → ℝ × ℝ) (p : ℝ × ℝ × ℝ) := (p.1, p.2 + f |p.1|)

theorem toning_inverse (f : ℝ → ℝ × ℝ) (p : ℝ × ℝ × ℝ) :
    toning (-f) (toning f p) = p := by simp [toning]

theorem late_exposure_inverse (e c j p : ℝ) (k : ℝ) (hk : 0 < k)
    (h : k = 2 ^ (e * (c^2/(c^2+(j*p)^2)))) :
    (2:ℝ) ^ (-e * ((k*c)^2/((k*c)^2+((k*j)*p)^2))) * k = 1 := by
  have hc : (k*c)^2/((k*c)^2+((k*j)*p)^2) = c^2/(c^2+(j*p)^2) := by
    rw [show (k*c)^2+((k*j)*p)^2 = k^2*(c^2+(j*p)^2) by ring, mul_pow]
    exact mul_div_mul_left _ _ (pow_ne_zero 2 hk.ne')
  rw [hc, h, neg_mul, Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2), inv_mul_cancel₀ (by positivity)]

end
end PerceptualGrade
