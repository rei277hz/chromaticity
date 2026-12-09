import PGDependencies

namespace PerceptualGrade
noncomputable section
open Set

/-- Adaptance along a nonzero target T, using x = p_parallel / |T| + 1/2.
In these coordinates A = 1 + r² + v² and B = 5/4 + r², where r = R / |T|
is the normalized reach and v = p_perpendicular / |T| is fixed along the line. -/
def adaptanceAxis (A B x : ℝ) : ℝ := x + B / (A + x^2)

theorem adaptance_axis_derivative (A B x : ℝ) (hA : 1 ≤ A) :
    HasDerivAt (adaptanceAxis A B) (1 - 2*B*x/(A + x^2)^2) x := by
  have hd : A + x^2 ≠ 0 := by nlinarith [sq_nonneg x]
  have h := (hasDerivAt_id x).add ((hasDerivAt_const x B).div
    (((hasDerivAt_id x).pow 2).const_add A) hd)
  convert h using 1
  · funext y
    simp [adaptanceAxis]
  · simp
    ring

theorem adaptance_axis_strict_mono (A B : ℝ) (hA : 1 ≤ A)
    (hB : 0 ≤ B) (hmax : B ≤ 5/4*A) : StrictMono (adaptanceAxis A B) := by
  apply strictMono_of_deriv_pos
  intro x
  rw [(adaptance_axis_derivative A B x hA).deriv]
  have hd : 0 < A + x^2 := by nlinarith [sq_nonneg x]
  apply sub_pos.mpr
  apply (div_lt_iff₀ (sq_pos_of_pos hd)).mpr
  by_cases hx : x < 0
  · have hn := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ 2*B by linarith) hx.le
    nlinarith only [hn, sq_pos_of_pos hd]
  · have h₁ := mul_nonneg (show 0 ≤ A by linarith) (show 0 ≤ A-1 by linarith)
    have h₂ := mul_nonneg (show 0 ≤ A by linarith) (sq_nonneg (x-5/8))
    have h₃ := mul_le_mul_of_nonneg_right hmax (le_of_not_gt hx)
    nlinarith only [h₁, h₂, h₃, hA, sq_nonneg (x^2)]

/-- For normalized reach r and orthogonal coordinate v the exact inverse
has one displacement multiplier in the interval used by the inverse kernels. -/
theorem adaptance_inverse_bracket (r v q : ℝ) :
    let A := 1 + r^2 + v^2
    let B := 5/4 + r^2
    ∃! m, m ∈ Icc (0:ℝ) (5/4) ∧ m = B / (A + (q-m)^2) := by
  dsimp only
  let A := 1 + r^2 + v^2
  let B := 5/4 + r^2
  have hA : 1 ≤ A := by dsimp [A]; nlinarith [sq_nonneg r, sq_nonneg v]
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hmax : B ≤ 5/4*A := by dsimp [A, B]; nlinarith [sq_nonneg r, sq_nonneg v]
  have hb (x : ℝ) : B / (A+x^2) ∈ Icc (0:ℝ) (5/4) := by
    have hd : 0 < A+x^2 := by nlinarith [sq_nonneg x]
    exact ⟨div_nonneg hB hd.le, (div_le_iff₀ hd).mpr (by nlinarith [sq_nonneg x])⟩
  have hc : Continuous (adaptanceAxis A B) := continuous_iff_continuousAt.mpr
    (fun x => (adaptance_axis_derivative A B x hA).continuousAt)
  have hlo : adaptanceAxis A B (q-5/4) ≤ q := by
    unfold adaptanceAxis
    linarith [(hb (q-5/4)).2]
  have hhi : q ≤ adaptanceAxis A B q := by
    unfold adaptanceAxis
    linarith [(hb q).1]
  obtain ⟨x, hx, he⟩ := intermediate_value_Icc (show q-5/4 ≤ q by linarith)
    hc.continuousOn (show q ∈ Icc _ _ from ⟨hlo, hhi⟩)
  change x + B / (A+x^2) = q at he
  refine ⟨q-x, ⟨⟨by linarith [hx.2], by linarith [hx.1]⟩, ?_⟩, ?_⟩
  · rw [show q-(q-x)=x by ring]
    linarith
  · rintro m ⟨_, hm⟩
    change m = B / (A+(q-m)^2) at hm
    have h := (adaptance_axis_strict_mono A B hA hB hmax).injective
      (show adaptanceAxis A B (q-m) = adaptanceAxis A B x by
        unfold adaptanceAxis
        linarith only [hm, he])
    linarith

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
