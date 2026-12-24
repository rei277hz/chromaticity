import PGDependencies

namespace PerceptualGrade
noncomputable section

-- chart.enter uses the odd extension of each positive fractional power.
def signedPow (x p : ℝ) : ℝ := if 0 ≤ x then x^p else -(-x)^p

theorem signed_pow_zero (p : ℝ) (hp : 0 < p) : signedPow 0 p = 0 := by
  simp [signedPow, Real.zero_rpow hp.ne']

theorem signed_pow_inverse (x p : ℝ) (hp : 0 < p) :
    signedPow (signedPow x p) p⁻¹ = x := by
  by_cases hx : 0 ≤ x
  · have hr : 0 ≤ x^p := Real.rpow_nonneg hx _
    simp only [signedPow, hx, ite_true, hr, Real.rpow_rpow_inv hx hp.ne']
  · have hn : 0 < -x := by linarith
    have hr := Real.rpow_pos_of_pos hn p
    have hs : ¬0 ≤ -(-x)^p := by linarith
    simp only [signedPow, hx, ite_false, hs, neg_neg,
      Real.rpow_rpow_inv hn.le hp.ne']

theorem signed_pow_reverse (x p : ℝ) (hp : 0 < p) :
    signedPow (signedPow x p⁻¹) p = x := by
  simpa only [inv_inv] using signed_pow_inverse x p⁻¹ (inv_pos.mpr hp)

-- The outer continuation combines the physical compression and opening.
-- Its inverse never divides by the physical pole at response 400.
def openedMag (p : ℝ) :=
  if p ≤ 27.13 then 400*p/(27.13+p) else 100*(1+p/27.13)

def expandedMag (r : ℝ) :=
  if r ≤ 200 then 27.13*r/(400-r) else 27.13*(r/100-1)

def closedMag (r : ℝ) := if r ≤ 200 then r else 400-40000/r

theorem opened_interior {p : ℝ} (hp : 0 ≤ p) (h : p ≤ 27.13) :
    openedMag p ≤ 200 := by
  rw [openedMag, ite_eq_left h]
  apply (div_le_iff₀ (by positivity : 0 < 27.13+p)).mpr
  linarith

theorem opened_outer {p : ℝ} (h : 27.13 < p) : 200 < openedMag p := by
  rw [openedMag, ite_eq_right (not_le.mpr h)]
  have hp : 1 < p / 27.13 := (one_lt_div (by norm_num : 0 < (27.13:ℝ))).mpr h
  linarith

theorem opened_closed {p : ℝ} (hp : 0 ≤ p) :
    closedMag (openedMag p) = 400*p/(27.13+p) := by
  by_cases h : p ≤ 27.13
  · rw [closedMag, ite_eq_left (opened_interior hp h), openedMag, ite_eq_left h]
  · rw [closedMag, ite_eq_right (not_le.mpr (opened_outer (lt_of_not_ge h))),
        openedMag, ite_eq_right h]
    field_simp
    ring

theorem closed_below_pole {r : ℝ} (hr : 0 ≤ r) : closedMag r ∈ Set.Ico (0:ℝ) 400 := by
  by_cases h : r ≤ 200
  · rw [closedMag, ite_eq_left h]
    exact ⟨hr, by linarith⟩
  · rw [closedMag, ite_eq_right h]
    have hr' : 0 < r := by linarith
    constructor
    · apply sub_nonneg.mpr
      exact (div_le_iff₀ hr').mpr (by linarith)
    · exact sub_lt_self _ (by positivity)

theorem opened_inverse {p : ℝ} (hp : 0 ≤ p) : expandedMag (openedMag p) = p := by
  by_cases h : p ≤ 27.13
  · have he := opened_interior hp h
    have hd : 0 < 400 - openedMag p := by linarith
    rw [expandedMag, ite_eq_left he]
    apply (div_eq_iff hd.ne').mpr
    rw [openedMag, ite_eq_left h]
    field_simp
    ring
  · rw [expandedMag, ite_eq_right (not_le.mpr (opened_outer (lt_of_not_ge h))),
        openedMag, ite_eq_right h]
    ring

theorem opened_reverse {r : ℝ} (hr : 0 ≤ r) : openedMag (expandedMag r) = r := by
  by_cases h : r ≤ 200
  · have hd : 0 < 400-r := by linarith
    have hu : 27.13*r/(400-r) ≤ 27.13 := (div_le_iff₀ hd).mpr (by linarith)
    have hl : 0 < 27.13 + 27.13*r/(400-r) := by positivity
    rw [expandedMag, ite_eq_left h, openedMag, ite_eq_left hu]
    apply (div_eq_iff hl.ne').mpr
    field_simp
    ring
  · have hu : ¬27.13*(r/100-1) ≤ 27.13 := by linarith
    rw [expandedMag, ite_eq_right h, openedMag, ite_eq_right hu]
    ring

-- The direct inverse used by the hosts agrees with closing and then
-- expanding the physical response in the fitter, even on the linear tail.
theorem expanded_closed {r : ℝ} (hr : 0 ≤ r) :
    27.13 * closedMag r / (400 - closedMag r) = expandedMag r := by
  by_cases h : r ≤ 200
  · rw [closedMag, ite_eq_left h, expandedMag, ite_eq_left h]
  · have hd := sub_pos.mpr (closed_below_pole hr).2
    have hr' : 0 < r := by linarith
    apply (div_eq_iff hd.ne').mpr
    rw [closedMag, ite_eq_right h, expandedMag, ite_eq_right h]
    field_simp
    ring

def oddAxis (f : ℝ → ℝ) (x : ℝ) := if 0 ≤ x then f x else -f (-x)

theorem odd_axis_cancel {f g : ℝ → ℝ} (h0 : f 0 = 0) (hp : ∀ x, 0 < x → 0 < f x)
    (h : ∀ x, 0 ≤ x → g (f x) = x) (x : ℝ) :
    oddAxis g (oddAxis f x) = x := by
  by_cases hx : 0 ≤ x
  · have hn : 0 ≤ f x := by
      rcases hx.eq_or_lt with rfl | he
      · exact h0.ge
      · exact (hp x he).le
    rw [oddAxis, oddAxis, ite_eq_left hx, ite_eq_left hn, h x hx]
  · have hn : 0 < -x := by linarith
    have hs : ¬0 ≤ -f (-x) := by linarith [hp (-x) hn]
    rw [oddAxis, oddAxis, ite_eq_right hx, ite_eq_right hs, neg_neg, h (-x) hn.le, neg_neg]

theorem opened_positive (p : ℝ) (hp : 0 < p) : 0 < openedMag p := by
  unfold openedMag
  split <;> positivity

theorem expanded_positive (r : ℝ) (hr : 0 < r) : 0 < expandedMag r := by
  unfold expandedMag
  split
  · have hd : 0 < 400-r := by linarith
    positivity
  · linarith

def coneEncode (fl x : ℝ) := oddAxis openedMag (signedPow (fl*x) 0.42)
def coneDecode (fl r : ℝ) := signedPow (oddAxis expandedMag r) (0.42)⁻¹ / fl

theorem cone_left_inverse {fl : ℝ} (hf : 0 < fl) (x : ℝ) :
    coneDecode fl (coneEncode fl x) = x := by
  rw [coneDecode, coneEncode, odd_axis_cancel (by norm_num [openedMag]) opened_positive
      (fun _ h => opened_inverse h), signed_pow_inverse _ _ (by norm_num), mul_div_cancel_left₀ _ hf.ne']

theorem cone_right_inverse {fl : ℝ} (hf : 0 < fl) (r : ℝ) :
    coneEncode fl (coneDecode fl r) = r := by
  rw [coneEncode, coneDecode, mul_div_cancel₀ _ hf.ne', signed_pow_reverse _ _ (by norm_num)]
  exact odd_axis_cancel (by norm_num [expandedMag]) expanded_positive (fun _ h => opened_reverse h) r

-- The four Cartesian harmonics in metric._eccentricity are powers of
-- a unit complex number. Bounding each real component separately already
-- leaves a strict positive margin even before scaling by 1204 / AW.
def axisRadius (p : ℝ × ℝ) := Real.sqrt (p.1^2 + p.2^2)
def unitAxes (p : ℝ × ℝ) : ℝ × ℝ :=
  if axisRadius p = 0 then (1, 0) else (p.1 / axisRadius p, p.2 / axisRadius p)
def unitLength (p : ℝ × ℝ) := p.1^2 + p.2^2 = 1

theorem normalized_axes (p : ℝ × ℝ) : unitLength (unitAxes p) := by
  unfold unitAxes
  split
  · norm_num [unitLength]
  · rename_i h
    simp only [unitLength, div_pow, ← add_div]
    apply (div_eq_iff (pow_ne_zero 2 h)).mpr
    rw [one_mul, axisRadius, Real.sq_sqrt (by positivity)]

def scaleAxes (k : ℝ) (p : ℝ × ℝ) := (k*p.1, k*p.2)

theorem axis_scale {k : ℝ} (hk : 0 < k) (p : ℝ × ℝ) :
    unitAxes (scaleAxes k p) = unitAxes p := by
  have h : axisRadius (scaleAxes k p) = k * axisRadius p := by
    simp only [axisRadius, scaleAxes, mul_pow, ← mul_add,
      Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq hk.le]
  rw [unitAxes, unitAxes, h]
  simp [scaleAxes, hk.ne', mul_div_mul_left _ _ hk.ne']

def harmonicProduct (u v : ℝ × ℝ) :=
  (u.1*v.1-u.2*v.2, u.1*v.2+u.2*v.1)

theorem harmonic_unit {u v : ℝ × ℝ} (hu : unitLength u) (hv : unitLength v) :
    unitLength (harmonicProduct u v) := by
  simp only [unitLength, harmonicProduct] at *
  rw [show (u.1*v.1-u.2*v.2)^2 + (u.1*v.2+u.2*v.1)^2 =
    (u.1^2+u.2^2)*(v.1^2+v.2^2) by ring, hu, hv, one_mul]

theorem harmonic_bounds {u : ℝ × ℝ} (h : unitLength u) :
    -1 ≤ u.1 ∧ u.1 ≤ 1 ∧ -1 ≤ u.2 ∧ u.2 ≤ 1 := by
  unfold unitLength at h
  constructor
  · nlinarith [sq_nonneg (u.1+1), sq_nonneg u.2]
  constructor
  · nlinarith [sq_nonneg (u.1-1), sq_nonneg u.2]
  constructor
  · nlinarith [sq_nonneg (u.2+1), sq_nonneg u.1]
  · nlinarith [sq_nonneg (u.2-1), sq_nonneg u.1]

def eccentricityFactor (u : ℝ × ℝ) :=
  let v := harmonicProduct u u
  let w := harmonicProduct v u
  let z := harmonicProduct v v
  1 - 0.0582*u.1 - 0.0258*v.1 - 0.1347*w.1 + 0.0289*z.1
    - 0.1475*u.2 - 0.0308*v.2 + 0.0385*w.2 + 0.0096*z.2

theorem eccentricity_positive {u : ℝ × ℝ} (h : unitLength u) : 0 < eccentricityFactor u := by
  have hv := harmonic_unit h h
  have hw := harmonic_unit hv h
  have hz := harmonic_unit hv hv
  obtain ⟨_, hx, _, hy⟩ := harmonic_bounds h
  obtain ⟨_, hx2, _, hy2⟩ := harmonic_bounds hv
  obtain ⟨_, hx3, hy3, _⟩ := harmonic_bounds hw
  obtain ⟨hx4, _, hy4, _⟩ := harmonic_bounds hz
  unfold eccentricityFactor
  linarith only [hx, hy, hx2, hy2, hx3, hy3, hx4, hy4]

def opponentGain (aw : ℝ) (p : ℝ × ℝ) :=
  1204 / aw * eccentricityFactor (unitAxes p)

theorem opponent_gain_positive {aw : ℝ} (ha : 0 < aw) (p : ℝ × ℝ) :
    0 < opponentGain aw p :=
  mul_pos (by positivity) (eccentricity_positive (normalized_axes p))

theorem opponent_gain_scale {k : ℝ} (hk : 0 < k) (aw : ℝ) (p : ℝ × ℝ) :
    opponentGain aw (scaleAxes k p) = opponentGain aw p := by
  rw [opponentGain, opponentGain, axis_scale hk]

def colorAxes (aw : ℝ) (p : ℝ × ℝ) := scaleAxes (opponentGain aw p) p
def coneAxes (aw : ℝ) (p : ℝ × ℝ) := scaleAxes (opponentGain aw p)⁻¹ p

theorem axes_left_inverse {aw : ℝ} (ha : 0 < aw) (p : ℝ × ℝ) :
    coneAxes aw (colorAxes aw p) = p := by
  have hg := opponent_gain_positive ha p
  rw [coneAxes, colorAxes, opponent_gain_scale hg]
  simp [scaleAxes, hg.ne']

theorem axes_right_inverse {aw : ℝ} (ha : 0 < aw) (p : ℝ × ℝ) :
    colorAxes aw (coneAxes aw p) = p := by
  have hg := opponent_gain_positive ha p
  rw [colorAxes, coneAxes, opponent_gain_scale (inv_pos.mpr hg)]
  simp [scaleAxes, hg.ne']

-- Row 1 of the forward basis is the achromatic response before the
-- lightness power. The inverse has neutral coefficient 460/1403 = 1/3.05.
def chartBasis (p : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (2*p.1 + p.2.1 + p.2.2/20,
   p.1 - p.2.1 + (p.2.2-p.2.1)/11, ((p.1-p.2.2)+(p.2.1-p.2.2))/9)

def responseBasis (p : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (p.1/3.05 + (451*p.2.1 + 288*p.2.2)/1403,
   p.1/3.05 + (-891*p.2.1 - 261*p.2.2)/1403,
   p.1/3.05 + (-220*p.2.1 - 6300*p.2.2)/1403)

theorem chart_basis_left_inverse (p : ℝ × ℝ × ℝ) : responseBasis (chartBasis p) = p := by
  rcases p with ⟨r, g, b⟩
  simp only [chartBasis, responseBasis, Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring⟩

theorem chart_basis_right_inverse (p : ℝ × ℝ × ℝ) : chartBasis (responseBasis p) = p := by
  rcases p with ⟨j, a, b⟩
  simp only [chartBasis, responseBasis, Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring⟩

def chartCoords (aw gamma : ℝ) (p : ℝ × ℝ × ℝ) :=
  (100 * signedPow (p.1 / aw) gamma, colorAxes aw p.2)

def responseCoords (aw gamma : ℝ) (p : ℝ × ℝ × ℝ) :=
  (aw * signedPow (p.1 / 100) gamma⁻¹, coneAxes aw p.2)

theorem chart_coords_left_inverse {aw gamma : ℝ} (ha : 0 < aw) (hg : 0 < gamma)
    (p : ℝ × ℝ × ℝ) : responseCoords aw gamma (chartCoords aw gamma p) = p := by
  simp only [responseCoords, chartCoords, axes_left_inverse ha, mul_div_cancel_left₀ _
    (by norm_num : (100:ℝ) ≠ 0), signed_pow_inverse _ _ hg, mul_div_cancel₀ _ ha.ne']

theorem chart_coords_right_inverse {aw gamma : ℝ} (ha : 0 < aw) (hg : 0 < gamma)
    (p : ℝ × ℝ × ℝ) : chartCoords aw gamma (responseCoords aw gamma p) = p := by
  simp only [responseCoords, chartCoords, axes_right_inverse ha, mul_div_cancel_left₀ _ ha.ne',
    signed_pow_reverse _ _ hg, mul_div_cancel₀ _ (by norm_num : (100:ℝ) ≠ 0)]

def mapCones (f : ℝ → ℝ) (p : ℝ × ℝ × ℝ) := (f p.1, f p.2.1, f p.2.2)

-- Boundary values are adapted, white-normalized cones. The ACEScg or XYZ
-- adapter supplies the linear matrices outside this nonlinear bijection.
def chartEnter (fl aw gamma : ℝ) (p : ℝ × ℝ × ℝ) :=
  chartCoords aw gamma (chartBasis (mapCones (coneEncode fl) p))

def chartLeave (fl aw gamma : ℝ) (p : ℝ × ℝ × ℝ) :=
  mapCones (coneDecode fl) (responseBasis (responseCoords aw gamma p))

theorem chart_neutral (fl aw gamma x : ℝ) :
    chartEnter fl aw gamma (x,x,x) =
      (100 * signedPow (3.05 * coneEncode fl x / aw) gamma, 0, 0) := by
  have he (r : ℝ) : 2*r+r+r/20 = 3.05*r := by ring
  simp [chartEnter, chartCoords, chartBasis, mapCones, colorAxes, scaleAxes, he]

theorem chart_white {fl aw gamma : ℝ} (ha : 0 < aw) (hw : 3.05 * coneEncode fl 1 = aw) :
    chartEnter fl aw gamma (1,1,1) = (100,0,0) := by
  rw [chart_neutral, hw, div_self ha.ne']
  simp [signedPow]

theorem chart_left_inverse {fl aw gamma : ℝ} (hf : 0 < fl) (ha : 0 < aw)
    (hg : 0 < gamma) (p : ℝ × ℝ × ℝ) :
    chartLeave fl aw gamma (chartEnter fl aw gamma p) = p := by
  rw [chartLeave, chartEnter, chart_coords_left_inverse ha hg, chart_basis_left_inverse]
  simp only [mapCones, cone_left_inverse hf]

theorem chart_right_inverse {fl aw gamma : ℝ} (hf : 0 < fl) (ha : 0 < aw)
    (hg : 0 < gamma) (p : ℝ × ℝ × ℝ) :
    chartEnter fl aw gamma (chartLeave fl aw gamma p) = p := by
  have undo (x : ℝ × ℝ × ℝ) : mapCones (coneEncode fl) (mapCones (coneDecode fl) x) = x := by
    simp only [mapCones, cone_right_inverse hf]
  rw [chartEnter, chartLeave, undo, chart_basis_right_inverse, chart_coords_right_inverse ha hg]

end
end PerceptualGrade
