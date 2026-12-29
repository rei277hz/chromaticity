import PerceptualGrade.Stages

namespace PerceptualGrade
noncomputable section

-- For nonzero J_A the signed H–K magnitude, C/|J_A| and hue determine
-- the ray uniquely. Global contrast acts on this ratio with fixed pivot.
def normalized : Stage := fun x y =>
  0 ≤ x.2.1 ∧ x.1 ≠ 0 ∧
  ((if x.1 < 0 then -hk x else hk x), x.2.1 / |x.1|, x.2.2) = y

theorem normalized_exact : reversible normalized := by
  refine ⟨fun _ _ _ a b => a.2.2.symm.trans b.2.2, ?_⟩
  rintro z x y ⟨cx,jx,hx⟩ ⟨cy,jy,hy⟩
  obtain ⟨e, rest⟩ := Prod.mk.inj (hx.trans hy.symm)
  obtain ⟨ratio, hue⟩ := Prod.mk.inj rest
  have px : 0 < hk x := Real.sqrt_pos.mpr (by unfold energy; positivity)
  have py : 0 < hk y := Real.sqrt_pos.mpr (by unfold energy; positivity)
  have same : hk x = hk y ∧ x.1 = |x.1| / |y.1| * y.1 := by
    rcases lt_or_gt_of_ne jx with h|h <;> rcases lt_or_gt_of_ne jy with k|k
    · rw [ite_eq_left h, ite_eq_left k] at e
      rw [abs_of_neg h, abs_of_neg k]
      exact ⟨by linarith, by field_simp⟩
    · rw [ite_eq_left h, ite_eq_right (not_lt.mpr k.le)] at e
      linarith
    · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left k] at e
      linarith
    · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_right (not_lt.mpr k.le)] at e
      rw [abs_of_pos h, abs_of_pos k, div_mul_cancel₀ _ jy]
      exact ⟨e, rfl⟩
  apply ray_unique (div_pos (abs_pos.mpr jx) (abs_pos.mpr jy)) cy same.2 _ hue
  · rw [← hk_square cx, ← hk_square cy, same.1]
  · have h := (div_eq_div_iff (abs_pos.mpr jx).ne' (abs_pos.mpr jy).ne').mp ratio
    rw [div_mul_eq_mul_div, eq_div_iff (abs_pos.mpr jy).ne']
    linarith

def compact (k c : ℝ) := c / Real.sqrt (c^2 + k^2)

theorem compact_strict {k : ℝ} (hk : 0 < k) :
    StrictMonoOn (compact k) (Set.Ici 0) := by
  intro x hx y _ hy
  change 0 ≤ x at hx
  have py := hx.trans_lt hy
  unfold compact
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have sq : (x * Real.sqrt (y^2+k^2))^2 < (y * Real.sqrt (x^2+k^2))^2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    linarith [mul_lt_mul_of_pos_right (show x^2 < y^2 by nlinarith) (sq_pos_of_pos hk)]
  by_contra! h
  exact (not_lt_of_ge (pow_le_pow_left₀ (by positivity) h 2)) sq

-- A fade blends the identity with a fractional-linear saturation edit.
def regional (d w u : ℝ) :=
  (1-w)*u + w*((1+d/2)*u / ((1-d/2)*(1-u)+(1+d/2)*u))

theorem regional_strict {d w : ℝ} (hd : |d| < 2) (hw : w ∈ Set.Icc 0 1) :
    StrictMonoOn (regional d w) (Set.Icc 0 1) := by
  have ha : 0 < 1-d/2 := by linarith [(abs_lt.mp hd).2]
  have hb : 0 < 1+d/2 := by linarith [(abs_lt.mp hd).1]
  have pos : ∀ x ∈ Set.Icc (0:ℝ) 1, 0 < (1-d/2)*(1-x)+(1+d/2)*x := by
    rintro x ⟨hx, ht⟩
    rcases hx.eq_or_lt with h|h
    · rw [← h]; simpa using ha
    exact add_pos_of_nonneg_of_pos (mul_nonneg ha.le (sub_nonneg.mpr ht)) (mul_pos hb h)
  intro x hx y hy h
  have strict : (1+d/2)*x / ((1-d/2)*(1-x)+(1+d/2)*x) <
                (1+d/2)*y / ((1-d/2)*(1-y)+(1+d/2)*y) := by
    rw [div_lt_div_iff₀ (pos x hx) (pos y hy)]
    linarith [mul_pos (mul_pos ha hb) (sub_pos.mpr h)]
  unfold regional
  rcases hw.1.eq_or_lt with hz|hz
  · rw [← hz]; simpa using h
  exact add_lt_add_of_le_of_lt (mul_le_mul_of_nonneg_left h.le (sub_nonneg.mpr hw.2))
    (mul_lt_mul_of_pos_left strict hz)

def radialMap (domain : Set ℝ) (f : ℝ → ℝ → ℝ) : Stage := fun x y =>
  x.2.1 ∈ domain ∧ (x.1, f |x.1| x.2.1, x.2.2) = y

theorem radial_exact {domain : Set ℝ} {f : ℝ → ℝ → ℝ}
    (h : ∀ t, StrictMonoOn (f t) domain) : reversible (radialMap domain f) := by
  refine ⟨fun _ _ _ a b => a.2.symm.trans b.2, ?_⟩
  rintro z x y ⟨cx,hx⟩ ⟨cy,hy⟩
  obtain ⟨j, rest⟩ := Prod.mk.inj (hx.trans hy.symm)
  obtain ⟨radius, hue⟩ := Prod.mk.inj rest
  rw [j] at radius
  exact Prod.ext j (Prod.ext ((h _).injOn cx cy radius) hue)

-- After normalization the pivot is a constant C/|J_A|, independent of H–K.
def ratioContrast (a g k : ℝ) : Stage := fun p q =>
  0 ≤ p.2.1 ∧ (p.1, contrastRadius a g k p.2.1, p.2.2) = q

theorem ratio_contrast_exact {a g : ℝ} (ha : 0 < a) (hg : 0 < g) (k : ℝ) :
    reversible (ratioContrast a g k) := by
  apply exact_on_domain (g := fun p => (p.1,sat a⁻¹ |k| (p.2.1/g),p.2.2))
  intro p hp
  exact Prod.ext rfl (Prod.ext (contrast_radius_inverse ha hg hp k) rfl)

def coordinates (a g k scale : ℝ) := serial normalized
  (serial (ratioContrast a g k) (radialMap (Set.Ici 0) (fun _ => compact scale)))

def regionalStage (a g k scale : ℝ) (d w : ℝ → ℝ) : Stage := fun x y =>
  (x.1 = 0 ∧ x = y) ∨
  serial (coordinates a g k scale) (serial
    (radialMap (Set.Icc 0 1) (fun t => regional (d t) (w t)))
    (back (coordinates a g k scale))) x y

theorem regional_exact {a g scale : ℝ} {d w : ℝ → ℝ}
    (ha : 0 < a) (hg : 0 < g) (k : ℝ) (hs : 0 < scale)
    (hd : ∀ t, |d t| < 2) (hw : ∀ t, w t ∈ Set.Icc 0 1) :
    reversible (regionalStage a g k scale d w) := by
  have c : reversible (coordinates a g k scale) := serial_exact normalized_exact
    (serial_exact (ratio_contrast_exact ha hg k)
      (radial_exact (f := fun _ => compact scale) (fun _ => compact_strict hs)))
  have u := serial_exact c (serial_exact
    (radial_exact (f := fun t => regional (d t) (w t)) (fun t => regional_strict (hd t) (hw t)))
    (back_exact c))
  have away : ∀ {x y}, coordinates a g k scale x y → x.1 ≠ 0 := by
    rintro x y ⟨m, hm, _⟩
    exact hm.2.1
  constructor
  · rintro x y z (⟨h, rfl⟩|p) (⟨j,rfl⟩|q)
    · rfl
    · exact (away q.choose_spec.1 h).elim
    · exact (away p.choose_spec.1 j).elim
    · exact u.1 p q
  · rintro x y z (⟨h, rfl⟩|p) (⟨j,rfl⟩|q)
    · rfl
    · exact (away q.choose_spec.2.choose_spec.2 h).elim
    · exact (away p.choose_spec.2.choose_spec.2 j).elim
    · exact u.2 p q

end
end PerceptualGrade
