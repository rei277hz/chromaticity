import PGDependencies

namespace PerceptualGrade
noncomputable section

/-- Operator norm bound for the error at every anchor and sector fraction. -/
def warp6ConservativeError : ℝ := 171 / 500

/-- Each column's squared error is bounded by the squared gain error plus
gain times squared angle. 12 degrees is below 1309/6250 radians. -/
theorem warp6_conservative_matrix_error_bound :
    2 * (1 / 100 + (11 / 10) * (1309 / 6250 : ℝ)^2) <
      warp6ConservativeError^2 := by
  norm_num [warp6ConservativeError]

/-- From |Mu| ≥ 1-e, det(M) ≥ |Mu|(1-e) and the matrix interpolation's
correction ≥ -|Mu| 2e/(157/150), the angular Jacobian is strictly positive.
The sector width π/3 exceeds 157/150. -/
theorem warp6_conservative_angular_numerator
    (radius determinant correction : ℝ)
    (hradius : 1 - warp6ConservativeError ≤ radius)
    (hdet : radius * (1 - warp6ConservativeError) ≤ determinant)
    (hcorr : -radius * (2 * warp6ConservativeError / (157/150)) ≤ correction) :
    116137 / 39250000 ≤ determinant + correction := by
  unfold warp6ConservativeError at *
  linarith

/-- Each positive size of the adjacent radial-anchor gaps is at least 36°. -/
theorem warp6_conservative_anchor_gap
    (leftOffset rightOffset : ℝ)
    (hleft : |leftOffset| ≤ 12)
    (hright : |rightOffset| ≤ 12) :
    36 ≤ 60 + rightOffset - leftOffset := by
  have hleftUpper := (abs_le.mp hleft).2
  have hrightLower := (abs_le.mp hright).1
  linarith

end
end PerceptualGrade
