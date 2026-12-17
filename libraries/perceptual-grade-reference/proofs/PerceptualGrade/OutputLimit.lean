import PerceptualGrade.Basic

/- Horizontal gamut limiting and the strict inverse domain. The sampled
   capacity atlas is an input to this argument. -/
namespace PerceptualGrade
noncomputable section
open Set

structure OutputBoundary where
  atlas : ℝ → ℝ
  rgb : ℝ × ℝ → Fin 3 → ℝ
  faceScale : ℝ → ℝ → ℝ

def strictOutputCubeInterior (rgb : Fin 3 → ℝ) : Prop :=
  ∀ i, 0 < rgb i ∧ rgb i < 1024

def outsideOutputCube (rgb : Fin 3 → ℝ) : Prop :=
  ∃ i, rgb i < 0 ∨ 1024 < rgb i

open scoped Classical

def outputFaceRepair (b : OutputBoundary) (height radius : ℝ) : ℝ :=
  if outsideOutputCube (b.rgb (height, radius)) then
    radius * min 1 (max 0 (b.faceScale height radius))
  else radius

def outputCapacityCutoff (b : OutputBoundary) (height : ℝ) : ℝ :=
  outputFaceRepair b height (b.atlas height)

theorem output_cutoff_le_atlas (b : OutputBoundary) (height : ℝ)
    (hatlas : 0 ≤ b.atlas height) :
    outputCapacityCutoff b height ≤ b.atlas height := by
  unfold outputCapacityCutoff outputFaceRepair
  split
  · exact mul_le_of_le_one_right hatlas (min_le_left _ _)
  · exact le_rfl

def horizontalOutputLimit (b : OutputBoundary) (white : ℝ)
    (p : ℝ × ℝ) : ℝ × ℝ :=
  if p.1 ≤ 0 then (0, 0) else
  if white ≤ p.1 then (white, 0) else
  if p.2 = 0 then p else
  (p.1, outputFaceRepair b p.1 (min (b.atlas p.1) p.2))

def horizontalOutputInterior (b : OutputBoundary) (p : ℝ × ℝ) : Prop :=
  0 ≤ p.2 ∧ strictOutputCubeInterior (b.rgb p) ∧
    (p.2 = 0 ∨ p.2 < outputCapacityCutoff b p.1)

def horizontalOutputInverse (b : OutputBoundary) (white : ℝ)
    (p : ℝ × ℝ) : Option (ℝ × ℝ) :=
  if p.1 ∈ Ioo (0 : ℝ) white ∧ horizontalOutputInterior b p then some p else none

theorem output_capacity_identity (b : OutputBoundary) (white : ℝ) (p : ℝ × ℝ)
    (hheight : p.1 ∈ Ioo (0 : ℝ) white) (hatlas : 0 ≤ b.atlas p.1)
    (hinterior : horizontalOutputInterior b p) :
    horizontalOutputLimit b white p = p := by
  rw [horizontalOutputLimit, ite_eq_right (not_le_of_gt hheight.1),
    ite_eq_right (not_le_of_gt hheight.2)]
  by_cases h : p.2 = 0
  · exact ite_eq_left h
  have hlt := lt_of_lt_of_le (hinterior.2.2.resolve_left h)
    (output_cutoff_le_atlas b p.1 hatlas)
  have hinside : ¬ outsideOutputCube (b.rgb p) := by
    intro houtside
    obtain ⟨i, hi⟩ := houtside
    rcases hi with hlow | hhigh
    · exact (not_lt_of_ge (hinterior.2.1 i).1.le) hlow
    · exact (not_lt_of_ge (hinterior.2.1 i).2.le) hhigh
  rw [ite_eq_right h, min_eq_right hlt.le, outputFaceRepair, ite_eq_right hinside]

theorem output_limiter_capacity_left_inverse (b : OutputBoundary)
    (white : ℝ) (p : ℝ × ℝ) (hheight : p.1 ∈ Ioo (0 : ℝ) white)
    (hatlas : 0 ≤ b.atlas p.1) (hinterior : horizontalOutputInterior b p) :
    horizontalOutputInverse b white (horizontalOutputLimit b white p) = some p := by
  rw [output_capacity_identity b white p hheight hatlas hinterior,
    horizontalOutputInverse, ite_eq_left (And.intro hheight hinterior)]

theorem output_capacity_rejects_clipped (b : OutputBoundary)
    (white height radius : ℝ) (hheight : height ∈ Ioo (0 : ℝ) white)
    (hradius : 0 < radius) (hclip : b.atlas height ≤ radius)
    (hne : outputCapacityCutoff b height ≠ 0) :
    horizontalOutputInverse b white
      (horizontalOutputLimit b white (height, radius)) = none := by
  have hmap : horizontalOutputLimit b white (height, radius) =
      (height, outputCapacityCutoff b height) := by
    simp only [horizontalOutputLimit, not_le_of_gt hheight.1, not_le_of_gt hheight.2,
      hradius.ne', ↓reduceIte, min_eq_left hclip, outputCapacityCutoff]
  rw [hmap, horizontalOutputInverse]
  apply ite_eq_right
  intro h
  exact lt_irrefl _ (h.2.2.2.resolve_left hne)

end
end PerceptualGrade
