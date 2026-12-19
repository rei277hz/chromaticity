import PerceptualGrade.Basic

/- The forward map for one component c with RGB maximum A. -/
namespace PerceptualGrade
noncomputable section

def outputShoulder (A c T L p : ℝ) : ℝ :=
  let w := 1 - T
  let e := max 0 (w - c / A)
  let k := 1 - (w / (L - T)) ^ p
  e / (1 + k * (e / w) ^ p) ^ (1 / p)

def outputChannel (A c T L p : ℝ) : ℝ :=
  if A ≤ 0 then 0 else
  if L = 1 ∨ T = 1 then max c 0 else
  if A * (1 - T) ≤ c then c else
  if c ≤ A * (1 - L) then 0 else
  max (max c 0) (A * (1 - T - outputShoulder A c T L p))

theorem output_black (A c T L p : ℝ) (h : A ≤ 0) :
    outputChannel A c T L p = 0 := by
  simp [outputChannel, h]

theorem output_reset (A c T p : ℝ) (hc : c ≤ A) :
    outputChannel A c T 1 p = max c 0 := by
  by_cases h : A ≤ 0
  · simp [outputChannel, h, max_eq_right (hc.trans h)]
  · simp [outputChannel, h]

theorem output_peak (A T L p : ℝ) (hA : 0 < A) (hT : 0 ≤ T) :
    outputChannel A A T L p = A := by
  have h : A * (1 - T) ≤ A := mul_le_of_le_one_right hA.le (by linarith)
  simp [outputChannel, not_le.mpr hA, h, max_eq_left hA.le]

theorem output_unbounded (B T L p : ℝ) (hT : 0 ≤ T) :
    ∃ A : ℝ, B < outputChannel A A T L p := by
  refine ⟨max B 0 + 1, ?_⟩
  rw [output_peak _ _ _ _ (by positivity) hT]
  linarith [le_max_left B (0 : ℝ)]

theorem output_bounds (A c T L p : ℝ) (hA : 0 < A) (hc : c ≤ A)
    (ht : 0 ≤ T) (ht' : T ≤ 1) (hl : 1 ≤ L) (hp : 0 < p) :
    0 ≤ outputChannel A c T L p ∧ outputChannel A c T L p ≤ A := by
  have hw : 0 ≤ 1 - T := by linarith
  have hmax : max c 0 ≤ A := max_le hc hA.le
  have hwA : A * (1 - T) ≤ A := mul_le_of_le_one_right hA.le (by linarith)
  unfold outputChannel
  simp only [ite_eq_right (not_le.mpr hA)]
  split
  · exact ⟨le_max_right _ _, hmax⟩
  split
  · rename_i h
    exact ⟨(mul_nonneg hA.le hw).trans h, hc⟩
  split
  · exact ⟨le_rfl, hA.le⟩
  have hratio : (1 - T) / (L - T) ≤ 1 := by
    apply div_le_one_of_le₀ <;> linarith
  have hk : 0 ≤ 1 - ((1 - T) / (L - T)) ^ p :=
    sub_nonneg.mpr (Real.rpow_le_one (div_nonneg hw (by linarith)) hratio hp.le)
  have hs : 0 ≤ outputShoulder A c T L p := by
    unfold outputShoulder
    dsimp
    positivity
  exact ⟨(le_max_right c 0).trans (le_max_left _ _),
    max_le hmax ((mul_le_mul_of_nonneg_left (sub_le_self _ hs) hA.le).trans hwA)⟩

end
end PerceptualGrade
