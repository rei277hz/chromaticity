import PerceptualGrade.Ray
import PerceptualGrade.Compression
import PerceptualGrade.Linear
import PerceptualGrade.Chart
import PerceptualGrade.BlackLevel

namespace PerceptualGrade
noncomputable section

-- A partial transformation is its graph. This permits forward-only losses
-- to be distinguished from the unique inverse on the attainable image.
abbrev Stage := Pixel → Pixel → Prop
def exact (f : Pixel → Pixel) : Stage := fun x y => f x = y
def back (s : Stage) : Stage := fun x y => s y x
def serial (s t : Stage) : Stage := fun x y => ∃ z, s x z ∧ t z y
def unique (s : Stage) := ∀ ⦃x y z⦄, s x y → s x z → y = z
def reversible (s : Stage) := unique s ∧ unique (back s)

theorem serial_unique {s t : Stage} (a : unique s) (b : unique t) :
    unique (serial s t) := by
  rintro x y z ⟨m,h,k⟩ ⟨n,i,j⟩
  obtain rfl := a h i
  exact b k j

theorem reverse_serial (s t : Stage) : back (serial s t) = serial (back t) (back s) := by
  funext x y
  simp only [serial, back, and_comm]

theorem serial_exact {s t : Stage} (a : reversible s) (b : reversible t) :
    reversible (serial s t) :=
  ⟨serial_unique a.1 b.1, by rw [reverse_serial]; exact serial_unique b.2 a.2⟩

theorem back_exact {s : Stage} (a : reversible s) : reversible (back s) := ⟨a.2,a.1⟩

theorem exact_of_left {f g : Pixel → Pixel} (h : Function.LeftInverse g f) :
    reversible (exact f) :=
  ⟨fun _ _ _ a b => a.symm.trans b, fun _ _ _ a b => h.injective (a.trans b.symm)⟩

theorem exact_on_domain {f g : Pixel → Pixel} {D : Pixel → Prop}
    (h : ∀ x, D x → g (f x) = x) : reversible (fun x y => D x ∧ f x = y) := by
  refine ⟨fun _ _ _ a b => a.2.symm.trans b.2, ?_⟩
  intro x y z a b
  exact (h y a.1).symm.trans ((congrArg g (a.2.trans b.2.symm)).trans (h z b.1))

def applyStage (s : Stage) (x : Pixel) : Option Pixel := by
  classical
  exact if h : ∃ y, s x y then some h.choose else none

theorem stage_some {s : Stage} (h : unique s) {x y : Pixel} :
    applyStage s x = some y ↔ s x y := by
  unfold applyStage
  split
  · rename_i e
    rw [Option.some.injEq]
    exact ⟨fun a => a ▸ e.choose_spec, h e.choose_spec⟩
  · rename_i e
    exact ⟨fun bad => by contradiction, fun a => (e ⟨y,a⟩).elim⟩

theorem stage_unreachable (s : Stage) (y : Pixel) :
    applyStage (back s) y = none ↔ ¬ ∃ x, s x y := by
  classical
  unfold applyStage back
  split
  · rename_i e
    exact ⟨fun a => by contradiction, fun a => (a e).elim⟩
  · rename_i e
    exact ⟨fun _ => e, fun _ => rfl⟩

def components (x : Pixel) : Fin 3 → ℝ := ![x.1, x.2.1, x.2.2]
def triple (x : Fin 3 → ℝ) : Pixel := (x 0, x 1, x 2)
def matStage (M : Matrix (Fin 3) (Fin 3) ℝ) : Stage :=
  fun x y => M.mulVec (components x) = components y

theorem matrix_exact {M : Matrix (Fin 3) (Fin 3) ℝ} (h : M.det ≠ 0) :
    reversible (matStage M) := by
  have inj : Function.Injective components :=
    Function.LeftInverse.injective (g := triple) (by intro x; rfl)
  refine ⟨fun _ _ _ a b => inj (a.symm.trans b), ?_⟩
  intro x y z a b
  have e := congrArg M⁻¹.mulVec (show M.mulVec (components y) = M.mulVec (components z)
    from a.trans b.symm)
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, (matrix_inverse_composition M h).1,
      Matrix.one_mulVec, Matrix.one_mulVec] at e
  exact inj e

theorem singular_loses_direction {M : Matrix (Fin 3) (Fin 3) ℝ} {v : Pixel} (hv : v ≠ (0,0,0))
    (hz : M.mulVec (components v) = 0) : ¬ reversible (matStage M) := by
  have h0 : components (0,0,0) = 0 := by
    ext i
    refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun j => Fin.elim0 j))) i <;> rfl
  intro h
  apply hv
  apply h.2 (x := (0,0,0))
  · unfold back matStage; rw [h0, hz]
  · unfold back matStage; rw [h0, Matrix.mulVec_zero]

def toningStage (aw : ℝ) (tint : ℝ → ℝ × ℝ) : Stage :=
  serial (exact fun p => (p.1, coneAxes aw p.2))
    (serial (exact (toning tint)) (exact fun p => (p.1, colorAxes aw p.2)))

theorem toning_exact {aw : ℝ} (ha : 0 < aw) (tint : ℝ → ℝ × ℝ) :
    reversible (toningStage aw tint) := by
  apply serial_exact
  · apply exact_of_left (g := fun p => (p.1, colorAxes aw p.2))
    intro x; simp [axes_right_inverse ha]
  apply serial_exact
  · exact exact_of_left (g := toning (-tint)) (toning_inverse tint)
  apply exact_of_left (g := fun p => (p.1, coneAxes aw p.2))
  intro x; simp [axes_left_inverse ha]

def liftStage (b m : ℝ) : Stage := exact fun p => (m * blackLevel b (p.1/m), p.2)

theorem black_exact {m b : ℝ} (hm : 0 < m) (hb : 0 ≤ b) (ht : b < 1) :
    reversible (liftStage b m) := by
  refine ⟨fun _ _ _ a c => a.symm.trans c, ?_⟩
  intro x y z a c
  have e := Prod.mk.inj (a.trans c.symm)
  exact Prod.ext ((black_physical_strict hm hb ht).injective e.1) e.2

-- Polar conversion uses a deterministic hue representative on each side
-- of the seam. The domain check excludes duplicate representatives.
def polar (pick : Pixel → ℝ) : Stage := fun x y =>
  (x.1, axisRadius x.2, pick x) = y ∧
  (y.1, y.2.1 * Real.cos y.2.2, y.2.1 * Real.sin y.2.2) = x

theorem polar_exact (pick : Pixel → ℝ) : reversible (polar pick) :=
  ⟨fun _ _ _ a b => a.1.symm.trans b.1, fun _ _ _ a b => a.2.symm.trans b.2⟩

def satStage (a g k : ℝ) : Stage := fun p q =>
  0 ≤ p.2.1 ∧ (p.1, contrastRadius a g (k*p.1) p.2.1, p.2.2) = q

theorem saturation_exact {a g : ℝ} (ha : 0 < a) (hg : 0 < g) (k : ℝ) :
    reversible (satStage a g k) := by
  apply exact_on_domain (g := fun p => (p.1,sat a⁻¹ |k*p.1| (p.2.1/g),p.2.2))
  intro p hp
  exact Prod.ext rfl (Prod.ext (contrast_radius_inverse ha hg hp (k*p.1)) rfl)

def compressPixel (join : ℝ → ℝ) (s slope : ℝ) (p : Pixel) : Pixel :=
  let out := steer join s slope p.1 p.2.1
  (out.1, out.2, p.2.2)

theorem compression_exact (join : ℝ → ℝ) {s : ℝ} (hs : 0 ≤ s) (slope : ℝ) :
    reversible (exact (compressPixel join s slope)) := by
  apply exact_of_left (g := compressPixel join (-s) slope)
  intro p
  simp [compressPixel, steer_inverse join hs]

def lateGain (ev : ℝ → ℝ) (protection : ℝ) (p : Pixel) :=
  (2:ℝ) ^ (ev p.2.2 * (p.2.1^2 / (p.2.1^2+(p.1*protection)^2)))
def latePixel (ev : ℝ → ℝ) (protection : ℝ) (p : Pixel) : Pixel :=
  (lateGain ev protection p * p.1, lateGain ev protection p * p.2.1, p.2.2)

theorem exposure_exact (ev : ℝ → ℝ) (protection : ℝ) :
    reversible (exact (latePixel ev protection)) := by
  apply exact_of_left (g := latePixel (-ev) protection)
  intro p
  have hp : 0 < lateGain ev protection p := by unfold lateGain; positivity
  have h : lateGain (-ev) protection (latePixel ev protection p) * lateGain ev protection p = 1 :=
    late_exposure_inverse (ev p.2.2) p.2.1 p.1 protection _ hp rfl
  exact Prod.ext (by change lateGain (-ev) protection (latePixel ev protection p) *
    (lateGain ev protection p * p.1) = _; rw [← mul_assoc, h, one_mul])
    (Prod.ext (by change lateGain (-ev) protection (latePixel ev protection p) *
      (lateGain ev protection p * p.2.1) = _; rw [← mul_assoc, h, one_mul]) rfl)

end
end PerceptualGrade
