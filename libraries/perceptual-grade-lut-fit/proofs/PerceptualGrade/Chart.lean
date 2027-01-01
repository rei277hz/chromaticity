import PGDependencies

namespace PerceptualGrade
noncomputable section

-- ok_jmh.enter uses the odd extension of each positive fractional power.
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

-- The direct inverse agrees with closing and then
-- expanding the physical response, even on the linear tail.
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

-- Responses are in 400 units. The ACES dim surround scales both
-- opponents equally by 43 × 0.9, including at J = 0.
def axisRadius (p : ℝ × ℝ) := Real.sqrt (p.1^2 + p.2^2)
def colorAxes (p : ℝ × ℝ) := (38.7*p.1, 38.7*p.2)
def coneAxes (p : ℝ × ℝ) := (p.1/38.7, p.2/38.7)

theorem axes_left_inverse (p : ℝ × ℝ) : coneAxes (colorAxes p) = p := by
  simp [colorAxes, coneAxes, mul_div_cancel_left₀ _ (by norm_num : (38.7:ℝ) ≠ 0)]

theorem axes_right_inverse (p : ℝ × ℝ) : colorAxes (coneAxes p) = p := by
  simp [colorAxes, coneAxes, mul_div_cancel₀ _ (by norm_num : (38.7:ℝ) ≠ 0)]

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
  (100 * signedPow (p.1 / aw) gamma, colorAxes p.2)

def responseCoords (aw gamma : ℝ) (p : ℝ × ℝ × ℝ) :=
  (aw * signedPow (p.1 / 100) gamma⁻¹, coneAxes p.2)

theorem chart_coords_left_inverse {aw gamma : ℝ} (ha : 0 < aw) (hg : 0 < gamma)
    (p : ℝ × ℝ × ℝ) : responseCoords aw gamma (chartCoords aw gamma p) = p := by
  simp only [responseCoords, chartCoords, axes_left_inverse, mul_div_cancel_left₀ _
    (by norm_num : (100:ℝ) ≠ 0), signed_pow_inverse _ _ hg, mul_div_cancel₀ _ ha.ne']

theorem chart_coords_right_inverse {aw gamma : ℝ} (ha : 0 < aw) (hg : 0 < gamma)
    (p : ℝ × ℝ × ℝ) : chartCoords aw gamma (responseCoords aw gamma p) = p := by
  simp only [responseCoords, chartCoords, axes_right_inverse, mul_div_cancel_left₀ _ ha.ne',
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
  simp [chartEnter, chartCoords, chartBasis, mapCones, colorAxes, he]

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
