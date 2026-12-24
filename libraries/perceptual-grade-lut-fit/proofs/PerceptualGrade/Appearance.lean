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

def axis (j : ℝ) := if j < 80 then 160-6400/j else j
def unaxis (u : ℝ) := if u < 80 then 6400/(160-u) else u

theorem axis_inverse {j : ℝ} (hj : 0 < j) : unaxis (axis j) = j := by
  unfold axis unaxis
  by_cases h : j < 80
  · have k : 160-6400/j < 80 := by
      have : 80 < 6400/j := (lt_div_iff₀ hj).mpr (by linarith)
      linarith
    rw [ite_eq_left h, ite_eq_left k, sub_sub_cancel, div_div_cancel₀ (by norm_num : (6400:ℝ) ≠ 0)]
  · rw [ite_eq_right h, ite_eq_right h]

theorem axis_surjective (u : ℝ) : 0 < unaxis u ∧ axis (unaxis u) = u := by
  unfold unaxis axis
  by_cases h : u < 80
  · have hd : 0 < 160-u := by linarith
    have k : 6400/(160-u) < 80 := (div_lt_iff₀ hd).mpr (by linarith)
    rw [ite_eq_left h, ite_eq_left k, div_div_cancel₀ (by norm_num : (6400:ℝ) ≠ 0), sub_sub_cancel]
    exact ⟨by positivity, rfl⟩
  · rw [ite_eq_right h, ite_eq_right h]
    exact ⟨by linarith, rfl⟩

theorem axis_expansive {j k : ℝ} (hj : 0 < j) (hk : j < k) :
    k-j ≤ axis k-axis j := by
  have hk0 := hj.trans hk
  unfold axis
  by_cases a : k < 80
  · rw [ite_eq_left a, ite_eq_left (hk.trans a)]
    have b : j*k ≤ 6400 := by nlinarith
    have c : (k-j)*(j*k) ≤ (k-j)*6400 :=
      mul_le_mul_of_nonneg_left b (sub_nonneg.mpr hk.le)
    field_simp
    linarith
  · rw [ite_eq_right a]
    by_cases b : j < 80
    · rw [ite_eq_left b]
      field_simp
      nlinarith [sq_nonneg (80-j)]
    · rw [ite_eq_right b]

theorem compression_join_unique {rate : ℝ} (hr : rate < 1) :
    StrictMonoOn (fun j => axis j - rate*j) (Set.Ioi 0) := by
  intro j hj k _ hk
  dsimp
  linarith [axis_expansive hj hk, mul_pos (sub_pos.mpr hr) (sub_pos.mpr hk)]

theorem compression_invariant {j c s r : ℝ} :
    axis (unaxis (axis j + s*(r-c))) - s*r = axis j - s*c := by
  rw [(axis_surjective _).2]
  ring

-- x = sqrt(excess / 100). The inverse is partial even for a zero-lightness ray.
def shoulder (s x : ℝ) := x/(1+s*x)

theorem compression_excess {s x : ℝ} (hs : 0 ≤ s) (hx : 0 ≤ x) :
    0 ≤ shoulder s x ∧ s * shoulder s x < 1 ∧ shoulder (-s) (shoulder s x) = x := by
  have hd : 0 < 1+s*x := by positivity
  have h : s*(x/(1+s*x)) < 1 := by rw [← mul_div_assoc]; exact (div_lt_iff₀ hd).mpr (by linarith)
  refine ⟨div_nonneg hx hd.le, h, ?_⟩
  unfold shoulder
  have k : 0 < 1 + -s*(x/(1+s*x)) := by linarith
  apply (div_eq_iff k.ne').mpr
  field_simp
  ring

theorem unreachable_excess {s y : ℝ} (hs : 0 ≤ s) (hy : 1 ≤ s*y) :
    ¬ ∃ x, 0 ≤ x ∧ shoulder s x = y := by
  rintro ⟨x,hx,rfl⟩
  exact not_lt.mpr hy (compression_excess hs hx).2.1

theorem compression_nonnegative {s x : ℝ} (hs : 0 ≤ s) (hx : 0 ≤ x) :
    Real.sqrt ((100*(shoulder s x)^2)/100) = shoulder s x := by
  rw [mul_div_cancel_left₀ _ (by norm_num : (100:ℝ) ≠ 0)]
  exact Real.sqrt_sq (compression_excess hs hx).1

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
