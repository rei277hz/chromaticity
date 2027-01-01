import PerceptualGrade.Output

namespace PerceptualGrade
noncomputable section

-- PG 0.1.4. The exponent is exactly 6/5. k is Protection, s is Compression
-- Reach (zero when switched off). b and m are calibrated capacities at
-- the original and the moved lightness. Neither is an RGB channel limit.
def compressionPower : ℝ := 6 / 5

theorem compression_power_pos : 0 < compressionPower := by norm_num [compressionPower]

def compressionCoefficient (k s : ℝ) :=
  let w := (1-k)*(1-s)
  1 - (w/(w + s/5))^compressionPower

theorem compression_off_coefficient {k : ℝ} (hk : k < 1) : compressionCoefficient k 0 = 0 := by
  simp [compressionCoefficient, div_self (sub_pos.mpr hk).ne']

theorem compression_full_coefficient (k : ℝ) : compressionCoefficient k 1 = 1 := by
  simp [compressionCoefficient, Real.zero_rpow compression_power_pos.ne']

theorem compression_denominator_pos {k s : ℝ} (hk : k < 1) (hs : s ∈ Set.Icc 0 1) :
    0 < (1-k)*(1-s) + s/5 := by
  rcases hs.1.eq_or_lt with hz | hp
  · rw [← hz]
    linarith
  · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_pos.mpr hk).le
      (sub_nonneg.mpr hs.2)) (by linarith)

theorem compression_coefficient_mono {k s t : ℝ} (hk : k < 1)
    (hs : s ∈ Set.Icc 0 1) (ht : t ∈ Set.Icc 0 1) (hst : s ≤ t) :
    compressionCoefficient k s ≤ compressionCoefficient k t := by
  unfold compressionCoefficient
  apply sub_le_sub_left
  apply Real.rpow_le_rpow _ _ compression_power_pos.le
  · exact div_nonneg (mul_nonneg (sub_pos.mpr hk).le (sub_nonneg.mpr ht.2))
      (compression_denominator_pos hk ht).le
  · rw [div_le_div_iff₀ (compression_denominator_pos hk ht) (compression_denominator_pos hk hs)]
    linarith [mul_nonneg (sub_pos.mpr hk).le (sub_nonneg.mpr hst)]

theorem compression_coefficient_bounds {k s : ℝ} (hk : k < 1) (hs : s ∈ Set.Icc 0 1) :
    compressionCoefficient k s ∈ Set.Icc 0 1 := by
  constructor
  · rw [← compression_off_coefficient hk]
    exact compression_coefficient_mono hk ⟨le_rfl, zero_le_one⟩ hs hs.1
  · rw [← compression_full_coefficient k]
    exact compression_coefficient_mono hk hs ⟨zero_le_one, le_rfl⟩ hs.2

-- The two branches match the stable ratios in the Blender and DCTL kernels.
def compressionExcess (e w a : ℝ) :=
  if e ≤ w then e / (1 + a*(e/w)^compressionPower)^compressionPower⁻¹
  else w / ((w/e)^compressionPower + a)^compressionPower⁻¹

theorem compression_inner_floor {e w a : ℝ} (he : 0 ≤ e) (hw : 0 ≤ w) (ha : 0 ≤ a) :
    1 ≤ (1 + a*(e/w)^compressionPower)^compressionPower⁻¹ := by
  apply Real.one_le_rpow _ (inv_nonneg.mpr compression_power_pos.le)
  exact le_add_of_nonneg_right (mul_nonneg ha (Real.rpow_nonneg (div_nonneg he hw) _))

theorem compression_outer_floor {e w a : ℝ} (he : 0 ≤ e) (hw : 0 < w) (ha : 0 ≤ a) :
    w/e ≤ ((w/e)^compressionPower + a)^compressionPower⁻¹ := by
  have h := div_nonneg hw.le he
  calc
    w/e = ((w/e)^compressionPower)^compressionPower⁻¹ :=
      (Real.rpow_rpow_inv h compression_power_pos.ne').symm
    _ ≤ _ := Real.rpow_le_rpow (Real.rpow_nonneg h _) (le_add_of_nonneg_right ha)
      (inv_nonneg.mpr compression_power_pos.le)

theorem compression_excess_bounds {e w a : ℝ} (he : 0 ≤ e) (hw : 0 < w) (ha : 0 ≤ a) :
    compressionExcess e w a ∈ Set.Icc 0 e := by
  unfold compressionExcess
  split
  · have h := compression_inner_floor he hw.le ha
    exact ⟨div_nonneg he (zero_le_one.trans h), div_le_self he h⟩
  · rename_i h
    have ep := hw.trans (lt_of_not_ge h)
    have h₁ := compression_outer_floor he hw ha
    have h₂ := (div_pos hw ep).trans_le h₁
    exact ⟨div_nonneg hw.le h₂.le, (div_le_iff₀ h₂).mpr
      (by rw [mul_comm]; exact (div_le_iff₀ ep).mp h₁)⟩

theorem compression_excess_mono {e w a d : ℝ} (he : 0 ≤ e) (hw : 0 < w) (ha : 0 ≤ a)
    (had : a ≤ d) : compressionExcess e w d ≤ compressionExcess e w a := by
  have hp := inv_nonneg.mpr compression_power_pos.le
  unfold compressionExcess
  split
  · have h := Real.rpow_nonneg (div_nonneg he hw.le) compressionPower
    exact div_le_div_of_nonneg_left he (zero_lt_one.trans_le (compression_inner_floor he hw.le ha))
      (Real.rpow_le_rpow (add_nonneg zero_le_one (mul_nonneg ha h))
        (add_le_add_right (mul_le_mul_of_nonneg_right had h) 1) hp)
  · rename_i h
    have ep := hw.trans (lt_of_not_ge h)
    exact div_le_div_of_nonneg_left hw.le ((div_pos hw ep).trans_le (compression_outer_floor he hw ha))
      (Real.rpow_le_rpow (add_nonneg (Real.rpow_nonneg (div_nonneg hw.le he) _) ha)
        (add_le_add_right had _) hp)

theorem compression_full_excess {e w : ℝ} (he : 0 ≤ e) (hw : 0 < w) :
    compressionExcess e w 1 ≤ w := by
  by_cases h : e ≤ w
  · exact (compression_excess_bounds he hw zero_le_one).2.trans h
  · rw [compressionExcess, ite_eq_right h]
    apply div_le_self hw.le
    exact Real.one_le_rpow (le_add_of_nonneg_left (Real.rpow_nonneg (div_nonneg hw.le he) _))
      (inv_nonneg.mpr compression_power_pos.le)

def compressionRadius (c b k s : ℝ) :=
  if s = 0 ∨ c ≤ k*b then c else
  if b = 0 then 0 else k*b + compressionExcess (c-k*b) ((1-k)*b) (compressionCoefficient k s)

theorem compression_bypass (c b k : ℝ) : compressionRadius c b k 0 = c := by simp [compressionRadius]

theorem compression_protected {c b k : ℝ} (s : ℝ) (hc : c ≤ k*b) :
    compressionRadius c b k s = c := by simp [compressionRadius, hc]

theorem compression_zero_capacity {c s : ℝ} (k : ℝ) (hc : 0 ≤ c) (hs : 0 < s) :
    compressionRadius c 0 k s = 0 := by
  rcases hc.eq_or_lt with hz | hp
  · simp [← hz, compressionRadius]
  · simp [compressionRadius, hs.ne', not_le.mpr hp]

theorem compression_bounds {c b k s : ℝ} (hc : 0 ≤ c) (hb : 0 ≤ b) (hk : k ∈ Set.Ico 0 1)
    (hs : s ∈ Set.Icc 0 1) : compressionRadius c b k s ∈ Set.Icc 0 c := by
  unfold compressionRadius
  split
  · exact ⟨hc, le_rfl⟩
  · rename_i h
    split
    · exact ⟨le_rfl, hc⟩
    · rename_i hn
      have hw := mul_pos (sub_pos.mpr hk.2) (lt_of_le_of_ne hb (Ne.symm hn))
      have he := sub_nonneg.mpr (lt_of_not_ge (not_or.mp h).2).le
      have r := compression_excess_bounds he hw (compression_coefficient_bounds hk.2 hs).1
      exact ⟨add_nonneg (mul_nonneg hk.1 hb) r.1, by linarith [r.2]⟩

theorem compression_reach_mono {c b k s t : ℝ} (hc : 0 ≤ c) (hb : 0 ≤ b) (hk : k ∈ Set.Ico 0 1)
    (hs : s ∈ Set.Icc 0 1) (ht : t ∈ Set.Icc 0 1) (hst : s ≤ t) :
    compressionRadius c b k t ≤ compressionRadius c b k s := by
  by_cases bypass : s = 0 ∨ c ≤ k*b
  · have h : compressionRadius c b k s = c := by rw [compressionRadius, ite_eq_left bypass]
    rw [h]
    exact (compression_bounds hc hb hk ht).2
  have sp := lt_of_le_of_ne hs.1 (Ne.symm (not_or.mp bypass).1)
  have he := (not_or.mp bypass).2
  simp only [compressionRadius, (sp.trans_le hst).ne', sp.ne', he, or_self, ite_false]
  split
  · exact le_rfl
  · rename_i hn
    have hw := mul_pos (sub_pos.mpr hk.2) (lt_of_le_of_ne hb (Ne.symm hn))
    apply add_le_add_right
    exact compression_excess_mono (sub_nonneg.mpr (lt_of_not_ge he).le) hw
      (compression_coefficient_bounds hk.2 hs).1 (compression_coefficient_mono hk.2 hs ht hst)

def compressionChroma (c b m k s : ℝ) :=
  if b = 0 then compressionRadius c b k s else compressionRadius c b k s / b * m

theorem compression_ratio {c b m k s : ℝ} (hb : 0 < b) (hm : 0 < m) :
    compressionChroma c b m k s / m = compressionRadius c b k s / b := by
  rw [compressionChroma, ite_eq_right hb.ne', mul_div_cancel_right₀ _ hm.ne']

theorem compression_relative_mono {c b k m n s t : ℝ} (hc : 0 ≤ c) (hb : 0 < b)
    (hk : k ∈ Set.Ico 0 1) (hm : 0 < m) (hn : 0 < n)
    (hs : s ∈ Set.Icc 0 1) (ht : t ∈ Set.Icc 0 1) (hst : s ≤ t) :
    compressionChroma c b n k t / n ≤ compressionChroma c b m k s / m := by
  rw [compression_ratio hb hn, compression_ratio hb hm]
  exact div_le_div_of_nonneg_right (compression_reach_mono hc hb.le hk hs ht hst) hb.le

theorem compression_full_bound {c b k m : ℝ} (hc : 0 ≤ c) (hb : 0 ≤ b)
    (hk : k ∈ Set.Ico 0 1) (hm : 0 ≤ m) : compressionChroma c b m k 1 ∈ Set.Icc 0 m := by
  rcases hb.eq_or_lt with hz | hp
  · rw [← hz, compressionChroma, ite_eq_left rfl, compression_zero_capacity k hc zero_lt_one]
    exact ⟨le_rfl, hm⟩
  have bound : compressionRadius c b k 1 ≤ b := by
    have hw := mul_pos (sub_pos.mpr hk.2) hp
    by_cases h : c ≤ k*b
    · rw [compression_protected 1 h]
      linarith
    · simp only [compressionRadius, one_ne_zero, h, hp.ne', or_self, ite_false, compression_full_coefficient]
      linarith [compression_full_excess (sub_nonneg.mpr (lt_of_not_ge h).le) hw]
  have r := compression_bounds hc hb hk (show (1:ℝ) ∈ Set.Icc 0 1 from ⟨zero_le_one, le_rfl⟩)
  rw [compressionChroma, ite_eq_right hp.ne']
  exact ⟨mul_nonneg (div_nonneg r.1 hb) hm,
    by simpa using mul_le_mul_of_nonneg_right ((div_le_iff₀ hp).mpr
      (show compressionRadius c b k 1 ≤ 1*b by simpa using bound)) hm⟩

end
end PerceptualGrade
