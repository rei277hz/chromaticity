import PerceptualGrade.TonalWebHue

/- Scalar certificates for the chart-space Stage 3B construction. The
   executable map is assembled from these positive one-dimensional pieces.
   H-K repair remains outside this map. -/
namespace PerceptualGrade
noncomputable section
open Set

def stage3BWeightedGap (sourceGap ratio : ℝ) : ℝ := sourceGap * ratio

theorem stage3b_weighted_gap_positive (sourceGap ratio : ℝ)
    (hsource : 0 < sourceGap) (hratio : 0 < ratio) :
    0 < stage3BWeightedGap sourceGap ratio := by
  exact mul_pos hsource hratio

theorem stage3b_ring_order_preserved
    (sourceGaps ratios : Fin 6 → ℝ)
    (hsource : ∀ i, 0 < sourceGaps i)
    (hratio : ∀ i, 0 < ratios i) :
    ∀ i, 0 < stage3BWeightedGap (sourceGaps i) (ratios i) := by
  intro i
  exact stage3b_weighted_gap_positive _ _ (hsource i) (hratio i)

def stage3BRadialSlope (stops fade : ℝ) : ℝ :=
  2 ^ (fade * stops : ℝ)

theorem stage3b_radial_slope_positive (stops fade : ℝ) :
    0 < stage3BRadialSlope stops fade := by
  unfold stage3BRadialSlope
  positivity

def stage3BRadialMap (gain toe : ℝ) : ℝ → ℝ := webRadial gain toe

theorem stage3b_radial_map_strict_mono (gain toe : ℝ)
    (hgain : 0 < gain) : StrictMono (stage3BRadialMap gain toe) := by
  exact web_radial_strict_mono gain toe hgain

def stage3BAdaptancePrimitive (x v k : ℝ) : ℝ :=
  (k^4 + v^4) * x + (2 / 3 : ℝ) * v^2 * x^3 + x^5 / 5

theorem stage3b_adaptance_primitive_derivative (x v k : ℝ) :
    HasDerivAt (fun z => stage3BAdaptancePrimitive z v k)
      (k^4 + v^4 + 2*v^2*x^2 + x^4) x := by
  have h1 := (hasDerivAt_id x).const_mul (k^4 + v^4)
  have h2 := ((hasDerivAt_id x).pow 3).const_mul ((2 / 3 : ℝ) * v^2)
  have h3 := ((hasDerivAt_id x).pow 5).const_mul (1 / 5 : ℝ)
  have h := (h1.add h2).add h3
  convert h using 1
  · funext z
    simp [stage3BAdaptancePrimitive]
    ring
  · simp
    ring

theorem stage3b_adaptance_derivative_positive (v k x : ℝ) (hk : 0 < k) :
    0 < k^4 + v^4 + 2*v^2*x^2 + x^4 := by
  have hk4 : 0 < k^4 := by positivity
  have hv4 : 0 ≤ v^4 := by positivity
  have hv2 : 0 ≤ v^2 := by positivity
  have hx2 : 0 ≤ x^2 := by positivity
  nlinarith

theorem stage3b_adaptance_primitive_strict_mono (v k : ℝ) (hk : 0 < k) :
    StrictMono (fun x => stage3BAdaptancePrimitive x v k) := by
  apply strictMono_of_deriv_pos
  intro x
  rw [(stage3b_adaptance_primitive_derivative x v k).deriv]
  exact stage3b_adaptance_derivative_positive v k x hk

def stage3BAnchorRadius (h lightnessFraction chromaFraction : ℝ) : ℝ :=
  2*h^2 /
    (Real.sqrt ((66*chromaFraction)^2 + (2*lightnessFraction*h)^2) +
      66*chromaFraction)

theorem stage3b_anchor_radius_positive (h lightnessFraction chromaFraction : ℝ)
    (hh : 0 < h) (_hl : 0 ≤ lightnessFraction) (hc : 0 < chromaFraction) :
    0 < stage3BAnchorRadius h lightnessFraction chromaFraction := by
  unfold stage3BAnchorRadius
  apply div_pos
  · positivity
  · have hs : 0 ≤ Real.sqrt ((66*chromaFraction)^2 +
        (2*lightnessFraction*h)^2) := Real.sqrt_nonneg _
    positivity

theorem stage3b_anchor_radius_equation (h lightnessFraction chromaFraction : ℝ)
    (hh : 0 < h) (_hl : 0 ≤ lightnessFraction) (hc : 0 < chromaFraction) :
    (lightnessFraction * stage3BAnchorRadius h lightnessFraction chromaFraction)^2 +
        66*chromaFraction*stage3BAnchorRadius h lightnessFraction chromaFraction = h^2 := by
  have hd : 0 < Real.sqrt ((66*chromaFraction)^2 +
      (2*lightnessFraction*h)^2) + 66*chromaFraction := by
    have hs : 0 ≤ Real.sqrt ((66*chromaFraction)^2 +
        (2*lightnessFraction*h)^2) := Real.sqrt_nonneg _
    positivity
  have hsquare : (Real.sqrt ((66*chromaFraction)^2 +
      (2*lightnessFraction*h)^2))^2 =
      (66*chromaFraction)^2 + (2*lightnessFraction*h)^2 := by
    rw [Real.sq_sqrt]
    positivity
  have hidentity :
      (Real.sqrt ((66*chromaFraction)^2 +
        (2*lightnessFraction*h)^2) + 66*chromaFraction)^2 =
      4*lightnessFraction^2*h^2 +
        2*(66*chromaFraction) *
          (Real.sqrt ((66*chromaFraction)^2 +
            (2*lightnessFraction*h)^2) + 66*chromaFraction) := by
    nlinarith [hsquare]
  unfold stage3BAnchorRadius
  field_simp [ne_of_gt hd]
  ring_nf at hidentity ⊢
  nlinarith [hidentity]

theorem stage3b_anchor_radii_ordered
    (h₁ h₂ lightnessFraction chromaFraction : ℝ)
    (hh₁ : 0 < h₁) (hh₂ : h₁ < h₂)
    (hl : 0 ≤ lightnessFraction) (hc : 0 < chromaFraction) :
    stage3BAnchorRadius h₁ lightnessFraction chromaFraction <
      stage3BAnchorRadius h₂ lightnessFraction chromaFraction := by
  let r₁ := stage3BAnchorRadius h₁ lightnessFraction chromaFraction
  let r₂ := stage3BAnchorRadius h₂ lightnessFraction chromaFraction
  have hr₁ : 0 < r₁ := stage3b_anchor_radius_positive _ _ _ hh₁ hl hc
  have hr₂ : 0 < r₂ := stage3b_anchor_radius_positive _ _ _ (lt_trans hh₁ hh₂) hl hc
  have he₁ := stage3b_anchor_radius_equation h₁ lightnessFraction chromaFraction hh₁ hl hc
  have he₂ := stage3b_anchor_radius_equation h₂ lightnessFraction chromaFraction
    (lt_trans hh₁ hh₂) hl hc
  by_contra hnot
  have hle : stage3BAnchorRadius h₂ lightnessFraction chromaFraction ≤
      stage3BAnchorRadius h₁ lightnessFraction chromaFraction := le_of_not_gt hnot
  have hmono :
      (lightnessFraction * stage3BAnchorRadius h₂ lightnessFraction chromaFraction)^2 +
        66*chromaFraction*stage3BAnchorRadius h₂ lightnessFraction chromaFraction ≤
      (lightnessFraction * stage3BAnchorRadius h₁ lightnessFraction chromaFraction)^2 +
        66*chromaFraction*stage3BAnchorRadius h₁ lightnessFraction chromaFraction := by
    have hsq : (stage3BAnchorRadius h₂ lightnessFraction chromaFraction)^2 ≤
        (stage3BAnchorRadius h₁ lightnessFraction chromaFraction)^2 := by
      nlinarith
    have hsq' := mul_le_mul_of_nonneg_left hsq (sq_nonneg lightnessFraction)
    have hlinear := mul_le_mul_of_nonneg_left hle (by positivity :
      0 ≤ 66*chromaFraction)
    nlinarith
  nlinarith

def stage3BBlendArea (u : ℝ) : ℝ := u^3 - u^4/2

def stage3BScaleIntegral (u m n : ℝ) : ℝ :=
  m * (u - stage3BBlendArea u) + n * stage3BBlendArea u

theorem stage3b_blend_area_bounds (u : ℝ) (hu : u ∈ Icc (0 : ℝ) 1) :
    0 ≤ stage3BBlendArea u ∧ stage3BBlendArea u ≤ u := by
  have hu0 : 0 ≤ u := hu.1
  have hu1 : 0 ≤ 1-u := by linarith [hu.2]
  unfold stage3BBlendArea
  constructor
  · nlinarith [mul_nonneg (sq_nonneg u) (show 0 ≤ 2-u by linarith)]
  · nlinarith [mul_nonneg (sq_nonneg u) (show 0 ≤ 1-u by linarith)]

theorem stage3b_scale_integral_derivative (u m n : ℝ) :
    HasDerivAt (fun z => stage3BScaleIntegral z m n)
      (m * (1 - (3*u^2 - 2*u^3)) + n * (3*u^2 - 2*u^3)) u := by
  have hb : HasDerivAt stage3BBlendArea (3*u^2 - 2*u^3) u := by
    have h3 := (hasDerivAt_id u).pow 3
    have h4 := ((hasDerivAt_id u).pow 4).const_mul (1/2 : ℝ)
    have h := h3.sub h4
    convert h using 1
    · funext z
      simp [stage3BBlendArea]
      ring
    · simp
      ring
  have hm' := ((hasDerivAt_id u).sub hb).const_mul m
  have hn' := hb.const_mul n
  have h := hm'.add hn'
  exact h

theorem stage3b_scale_integral_derivative_positive (u m n : ℝ)
    (hu : u ∈ Icc (0 : ℝ) 1) (hm : 0 < m) (hn : 0 < n) :
    0 < m * (1 - (3*u^2 - 2*u^3)) + n * (3*u^2 - 2*u^3) := by
  have hu0 : 0 ≤ u := hu.1
  have hu1 : 0 ≤ 1-u := by linarith [hu.2]
  have hblend : 0 ≤ 3*u^2 - 2*u^3 := by
    nlinarith [mul_nonneg (sq_nonneg u) (show 0 ≤ 3-2*u by linarith)]
  have hremain : 0 ≤ 1 - (3*u^2 - 2*u^3) := by
    nlinarith [mul_nonneg (sq_nonneg (1-u)) (show 0 ≤ 1+2*u by linarith)]
  by_cases hz : u = 0
  · subst u
    norm_num
    exact hm
  by_cases ho : u = 1
  · subst u
    norm_num
    exact hn
  have hblend_pos : 0 < 3*u^2 - 2*u^3 := by
    nlinarith [mul_pos (sq_pos_of_ne_zero hz) (show 0 < 3-2*u by linarith)]
  have hremain_pos : 0 < 1 - (3*u^2 - 2*u^3) := by
    nlinarith [mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm ho)))
      (show 0 < 1+2*u by linarith)]
  positivity

theorem stage3b_scale_integral_strict_mono (m n : ℝ) (hm : 0 < m) (hn : 0 < n) :
    StrictMonoOn (stage3BScaleIntegral · m n) (Icc (0 : ℝ) 1) := by
  apply strictMonoOn_of_deriv_pos (convex_Icc 0 1)
  · intro u hu
    unfold stage3BScaleIntegral stage3BBlendArea
    fun_prop
  · intro u hu
    have hi : u ∈ Icc (0 : ℝ) 1 := interior_subset hu
    rw [(stage3b_scale_integral_derivative u m n).deriv]
    exact stage3b_scale_integral_derivative_positive u m n hi hm hn

theorem stage3b_composition_bijective
    {α : Type*} (web adaptance scale webInverse adaptanceInverse scaleInverse : α → α)
    (hwebLeft : Function.LeftInverse webInverse web)
    (hadaptLeft : Function.LeftInverse adaptanceInverse adaptance)
    (hscaleLeft : Function.LeftInverse scaleInverse scale)
    (hwebRight : Function.RightInverse webInverse web)
    (hadaptRight : Function.RightInverse adaptanceInverse adaptance)
    (hscaleRight : Function.RightInverse scaleInverse scale) :
    Function.Bijective (fun x => scale (adaptance (web x))) := by
  let inverse := fun x => webInverse (adaptanceInverse (scaleInverse x))
  have hleft : Function.LeftInverse inverse (fun x => scale (adaptance (web x))) := by
    intro x
    dsimp [inverse]
    rw [hscaleLeft, hadaptLeft, hwebLeft]
  have hright : Function.RightInverse inverse (fun x => scale (adaptance (web x))) := by
    intro x
    dsimp [inverse]
    rw [hwebRight, hadaptRight, hscaleRight]
  constructor
  · intro x y hxy
    have := congrArg inverse hxy
    simpa [hleft x, hleft y] using this
  · intro y
    exact ⟨inverse y, hright y⟩

end
end PerceptualGrade
