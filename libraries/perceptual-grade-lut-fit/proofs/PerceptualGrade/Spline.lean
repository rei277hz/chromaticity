import PerceptualGrade.Curves

namespace PerceptualGrade
noncomputable section

-- Automatic Toe derivative, with u = source / input Midtones and
-- v = destination / output Midtones. The boost is only active on lift.
def toeDerivative (rise mid u v : ℝ) :=
  let boost := max 0 ((v-u)/(v+u))
  let base := (1/(1-v) - 7/8*v) * (1/8+v) / (1/8+u)
  rise/mid * (base*(1+boost^2) + 7/8*u)

theorem toe_derivative_pos {rise mid u v : ℝ} (hy : 0 < rise) (hm : 0 < mid)
    (hu : 0 < u) (hv : v ∈ Set.Ioo (0:ℝ) 1) :
    0 < toeDerivative rise mid u v := by
  have hv0 := hv.1
  have hv1 := hv.2
  have hr : 1 < 1/(1-v) := (one_lt_div (sub_pos.mpr hv1)).mpr (by linarith)
  have ha : 0 < 1/(1-v) - 7/8*v := by linarith
  unfold toeDerivative
  dsimp only
  positivity

-- A leaf spans one half-sector or one Tone interval. Each closed
-- piece agrees with the same function f at both knots, including joins.
inductive SplinePieces (f : ℝ → ℝ) : ℝ → ℝ → Prop
  | piece {a w v l r : ℝ} (width : 0 < w) (rise : 0 < v) (left : 0 < l) (right : 0 < r)
      (curve : ∀ x ∈ Set.Icc a (a+w), f x = f a + v*rq (v/w) l r ((x-a)/w)) :
      SplinePieces f a (a+w)
  | glue {a b c : ℝ} (first : SplinePieces f a b) (last : SplinePieces f b c) :
      SplinePieces f a c

theorem pieces_strict {f : ℝ → ℝ} {a b : ℝ} (h : SplinePieces f a b) :
    a < b ∧ StrictMonoOn f (Set.Icc a b) := by
  induction h with
  | @piece a w v l r hw hv hl hr curve =>
    refine ⟨by linarith, ?_⟩
    intro x hx y hy h
    rw [curve x hx, curve y hy]
    exact rq_monotone_piece (a := a) (b := f a) (div_pos hv hw) hl hr hw hv hx hy h
  | @glue a b c _ _ first last =>
    refine ⟨lt_trans first.1 last.1, ?_⟩
    apply splice_strict (p := b) (s := Set.Icc a c) ⟨first.1.le, last.1.le⟩
    · intro x hx y hy h
      exact first.2 ⟨hx.1.1, hx.2⟩ ⟨hy.1.1, hy.2⟩ h
    · intro x hx y hy h
      exact last.2 ⟨hx.2, hx.1.2⟩ ⟨hy.2, hy.1.2⟩ h

-- A single unwrapped revolution omits the repeated endpoint. Tone
-- continues indefinitely from the final knot on a positive linear tail.
inductive CertifiedSpline (f : ℝ → ℝ) : Set ℝ → Prop
  | finite {a b : ℝ} (pieces : SplinePieces f a b) : CertifiedSpline f (Set.Icc a b)
  | wheel {a b : ℝ} (pieces : SplinePieces f a b) : CertifiedSpline f (Set.Ico a b)
  | extended {a b d : ℝ} (pieces : SplinePieces f a b) (rate : 0 < d)
      (tail : ∀ x, b ≤ x → f x = f b + d*(x-b)) : CertifiedSpline f (Set.Ici a)

theorem spline_strict {f : ℝ → ℝ} {D : Set ℝ} (h : CertifiedSpline f D) :
    StrictMonoOn f D := by
  cases h with
  | finite pieces => exact (pieces_strict pieces).2
  | wheel pieces =>
    intro x hx y hy h
    exact (pieces_strict pieces).2 ⟨hx.1, hx.2.le⟩ ⟨hy.1, hy.2.le⟩ h
  | @extended a b d pieces rate tail =>
    have strict := pieces_strict pieces
    apply splice_strict (p := b) (s := Set.Ici a) strict.1.le
    · intro x hx y hy h
      exact strict.2 ⟨hx.1, hx.2⟩ ⟨hy.1, hy.2⟩ h
    · intro x hx y hy h
      rw [tail x hx.2, tail y hy.2]
      exact add_lt_add_right (mul_lt_mul_of_pos_left (sub_lt_sub_right h b) rate) (f b)

abbrev CertifiedSpline.strict {f : ℝ → ℝ} {D : Set ℝ} (h : CertifiedSpline f D) :
    StrictMonoOn f D := spline_strict h

end
end PerceptualGrade
