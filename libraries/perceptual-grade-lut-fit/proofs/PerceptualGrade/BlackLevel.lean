import PerceptualGrade.Curves

namespace PerceptualGrade
noncomputable section

-- f is the slider fraction. Both J and Black Level are normalized by
-- the same adaptive endpoint, from 35 to 45 J.
def blackEnd (f : ℝ) := 35 + 10*f
def blackRatio (f : ℝ) := 45 * (1 - Real.sqrt (1/10)) * f / blackEnd f

theorem black_bounds {f : ℝ} (hf : f ∈ Set.Icc 0 1) :
    0 < blackEnd f ∧ blackRatio f ∈ Set.Ico 0 1 := by
  have h0 := hf.1
  have h1 := hf.2
  have he : 0 < blackEnd f := by unfold blackEnd; linarith
  have hs := Real.sqrt_nonneg ((1:ℝ)/10)
  have hs2 := Real.sq_sqrt (show (0:ℝ) ≤ 1/10 by norm_num)
  have hr : 1 - Real.sqrt (1/10) ∈ Set.Ico (0:ℝ) 1 := by
    constructor <;> nlinarith
  refine ⟨he, div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hr.1) h0) he.le, ?_⟩
  apply (div_lt_iff₀ he).mpr
  have hle : 45*f ≤ blackEnd f := by unfold blackEnd; linarith
  nlinarith [mul_le_mul_of_nonneg_left hle hr.1, mul_lt_mul_of_pos_right hr.2 he]

-- Below zero the lift is cubic, above it rational.
def blackLevel (b x : ℝ) : ℝ :=
  if -1 ≤ x ∧ x ≤ 1 then
    if 0 ≤ x then blackPositive b x else x + b*(1+x)^2*(1-(4-b)*x)
  else x

theorem black_zero (b : ℝ) : blackLevel b 0 = b := by
  norm_num [blackLevel, blackPositive]

theorem black_identity (b x : ℝ) (h : x ≤ -1 ∨ 1 ≤ x) : blackLevel b x = x := by
  by_cases hi : -1 ≤ x ∧ x ≤ 1
  · rcases h with hl | hr
    · have he := le_antisymm hl hi.1
      rw [he]
      norm_num [blackLevel]
    · have he := le_antisymm hi.2 hr
      rw [he]
      norm_num [blackLevel, blackPositive]
  exact ite_eq_right hi

theorem black_negative_value {b x : ℝ} (hl : -1 ≤ x) (hr : x ≤ 0) :
    blackLevel b x = b - blackNegative b (-x) := by
  rcases hr.eq_or_lt with rfl | hx
  · simp [black_zero, blackNegative]
  rw [blackLevel, ite_eq_left ⟨hl, by linarith⟩, ite_eq_right (not_le.mpr hx),
      ← black_cubic]
  ring

theorem black_positive_value {b x : ℝ} (hl : 0 ≤ x) (hr : x ≤ 1) :
    blackLevel b x = blackPositive b x := by
  rw [blackLevel, ite_eq_left ⟨by linarith, hr⟩, ite_eq_left hl]

theorem black_positive_strict {b : ℝ} (hb : 0 ≤ b) (ht : b < 1) :
    StrictMonoOn (blackPositive b) (Set.Icc (0:ℝ) 1) := by
  have positive (x : ℝ) (h : x ≤ 1) : 0 < 1-b*x := by nlinarith
  have rise (x : ℝ) (h : x ≤ 1) :
      blackPositive b x - b = x*(1-b)^2/(1-b*x) := by
    have hd := positive x h
    unfold blackPositive
    apply mul_right_cancel₀ hd.ne'
    rw [sub_mul, add_mul, div_mul_cancel₀ _ hd.ne', div_mul_cancel₀ _ hd.ne']
    ring
  intro x hx y hy h
  apply (sub_lt_sub_iff_right b).mp
  rw [rise x hx.2, rise y hy.2]
  apply (div_lt_div_iff₀ (positive x hx.2) (positive y hy.2)).mpr
  apply sub_pos.mp
  rw [show y*(1-b)^2*(1-b*x)-x*(1-b)^2*(1-b*y) = (y-x)*(1-b)^2 by ring]
  exact mul_pos (sub_pos.mpr h) (pow_pos (sub_pos.mpr ht) _)

-- The closed intervals overlap at -1, 0, and 1. At these shared knots
-- the two formulae agree, so strictness extends across every join.
theorem black_strict {b : ℝ} (hb : 0 ≤ b) (ht : b < 1) : StrictMono (blackLevel b) := by
  suffices all : StrictMonoOn (blackLevel b) Set.univ from
    fun _ _ h => all (Set.mem_univ _) (Set.mem_univ _) h
  apply splice_strict (Set.mem_univ (0:ℝ))
  · apply splice_strict (p := -1) (s := Set.univ ∩ Set.Iic (0:ℝ)) ⟨Set.mem_univ _, by norm_num⟩
    · intro x hx y hy h
      rw [black_identity b x (Or.inl hx.2), black_identity b y (Or.inl hy.2)]
      exact h
    · intro x hx y hy h
      rw [black_negative_value hx.2 hx.1.2, black_negative_value hy.2 hy.1.2]
      apply sub_lt_sub_left
      exact black_negative_strict hb ht
        ⟨neg_nonneg.mpr hy.1.2, neg_le.mp hy.2⟩
        ⟨neg_nonneg.mpr hx.1.2, neg_le.mp hx.2⟩ (neg_lt_neg h)
  · apply splice_strict (p := 1) (s := Set.univ ∩ Set.Ici (0:ℝ)) ⟨Set.mem_univ _, by norm_num⟩
    · intro x hx y hy h
      rw [black_positive_value hx.1.2 hx.2, black_positive_value hy.1.2 hy.2]
      exact black_positive_strict hb ht ⟨hx.1.2, hx.2⟩ ⟨hy.1.2, hy.2⟩ h
    · intro x hx y hy h
      rw [black_identity b x (Or.inr hx.2), black_identity b y (Or.inr hy.2)]
      exact h

theorem black_physical_strict {b m : ℝ} (hm : 0 < m) (hb : 0 ≤ b) (ht : b < 1) :
    StrictMono (fun j => m * blackLevel b (j/m)) := by
  intro x y h
  exact mul_lt_mul_of_pos_left (black_strict hb ht (div_lt_div_of_pos_right h hm)) hm

-- The emitted graph clamps the argument once and shares a single
-- squared taper. Outside the interval its contribution vanishes.
def blackTaper (b x : ℝ) :=
  let t := max (-1) (min 1 x)
  x + b * ((1-|t|)^2 * (if t < 0 then 1-(4-b)*t else 1/(1-b*t)))

theorem black_taper_matches (b x : ℝ) : blackTaper b x = blackLevel b x := by
  by_cases lo : x ≤ -1
  · rw [black_identity b x (Or.inl lo)]
    simp [blackTaper, min_eq_right (show x ≤ 1 by linarith), max_eq_left lo]
  by_cases hi : 1 ≤ x
  · rw [black_identity b x (Or.inr hi)]
    norm_num [blackTaper, min_eq_left hi]
  have l := le_of_not_ge lo
  have r := le_of_not_ge hi
  simp only [blackTaper, min_eq_right r, max_eq_right l, blackLevel, ite_eq_left (And.intro l r)]
  by_cases neg : x < 0
  · rw [ite_eq_left neg, ite_eq_right (not_le.mpr neg), abs_of_neg neg]
    ring
  · have h := le_of_not_gt neg
    rw [ite_eq_right neg, ite_eq_left h, abs_of_nonneg h, blackPositive]
    ring

end
end PerceptualGrade
