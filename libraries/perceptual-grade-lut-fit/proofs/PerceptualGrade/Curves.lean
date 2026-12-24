import PGDependencies

namespace PerceptualGrade
noncomputable section

def rqN (d l t : ℝ) := d*t^2 + l*t*(1-t)
def rqD (d l r t : ℝ) := d*(t^2+(1-t)^2)+(l+r)*t*(1-t)
def rq (d l r t : ℝ) := rqN d l t / rqD d l r t

theorem rq_denominator {d l r t : ℝ} (hd : 0 < d) (hl : 0 < l) (hr : 0 < r)
    (ht : t ∈ Set.Icc (0:ℝ) 1) : 0 < rqD d l r t := by
  have h := ht.1
  have k := sub_nonneg.mpr ht.2
  have a : 0 < t^2+(1-t)^2 := by nlinarith [sq_nonneg (2*t-1)]
  unfold rqD
  positivity

theorem rq_endpoints {d l r : ℝ} (hd : 0 < d) : rq d l r 0 = 0 ∧ rq d l r 1 = 1 := by
  simp [rq, rqN, rqD, hd.ne']

theorem rq_strict {d l r : ℝ} (hd : 0 < d) (hl : 0 < l) (hr : 0 < r) :
    StrictMonoOn (rq d l r) (Set.Icc (0:ℝ) 1) := by
  intro x hx y hy h
  apply (div_lt_div_iff₀ (rq_denominator hd hl hr hx) (rq_denominator hd hl hr hy)).mpr
  have h0 := hx.1
  have h1 := sub_nonneg.mpr hy.2
  have h2 : 0 < y := lt_of_le_of_lt hx.1 h
  have h3 : 0 < 1-x := sub_pos.mpr (lt_of_lt_of_le h hy.2)
  have h4 := sub_pos.mpr h
  apply sub_pos.mp
  rw [show rqN d l y * rqD d l r x - rqN d l x * rqD d l r y =
    d*(y-x)*(l*(1-x)*(1-y)+d*(y*(1-x)+x*(1-y))+r*x*y) by unfold rqN rqD; ring]
  positivity

-- Each cyclic hue half-sector and each finite Tone interval uses this same
-- graph. An inverse quadratic root is accepted only on the selected segment.
theorem rq_unique_root {d l r x t : ℝ} (hd : 0 < d) (hl : 0 < l) (hr : 0 < r)
    (hx : x ∈ Set.Icc (0:ℝ) 1) (ht : t ∈ Set.Icc (0:ℝ) 1)
    (root : rqN d l t = rq d l r x * rqD d l r t) : t = x := by
  apply (rq_strict hd hl hr).injOn ht hx
  exact (div_eq_iff (rq_denominator hd hl hr ht).ne').mpr root

theorem rq_monotone_piece {d l r a b w v : ℝ} (hd : 0 < d) (hl : 0 < l) (hr : 0 < r)
    (hw : 0 < w) (hv : 0 < v) :
    StrictMonoOn (fun x => b + v*rq d l r ((x-a)/w)) (Set.Icc a (a+w)) := by
  have unit : ∀ x ∈ Set.Icc a (a+w), (x-a)/w ∈ Set.Icc (0:ℝ) 1 := by
    intro x hx
    exact ⟨div_nonneg (sub_nonneg.mpr hx.1) hw.le,
      (div_le_iff₀ hw).mpr (by linarith [hx.2])⟩
  intro x hx y hy h
  exact add_lt_add_right (mul_lt_mul_of_pos_left
    (rq_strict hd hl hr (unit x hx) (unit y hy)
      (div_lt_div_of_pos_right (sub_lt_sub_right h a) hw)) hv) b

theorem splice_strict {f : ℝ → ℝ} {p : ℝ} {s : Set ℝ} (hp : p ∈ s)
    (left : StrictMonoOn f (s ∩ Set.Iic p)) (right : StrictMonoOn f (s ∩ Set.Ici p)) :
    StrictMonoOn f s := by
  intro x hx y hy h
  by_cases l : y ≤ p
  · exact left ⟨hx, (h.le.trans l)⟩ ⟨hy, l⟩ h
  by_cases r : p ≤ x
  · exact right ⟨hx, r⟩ ⟨hy, r.trans h.le⟩ h
  exact lt_trans (left ⟨hx, (le_of_not_ge r)⟩ ⟨hp, le_refl p⟩ (lt_of_not_ge r))
    (right ⟨hp, le_refl p⟩ ⟨hy, le_of_not_ge l⟩ (lt_of_not_ge l))

def blackNegative (b x : ℝ) :=
  (1-b)^2*x + b*(7-2*b)*x^2 - b*(4-b)*x^3

theorem black_cubic {b x : ℝ} :
    b - (-x+b*(1-x)^2*(1+(4-b)*x)) = blackNegative b x := by
  unfold blackNegative
  ring

theorem black_negative_strict {b : ℝ} (hb : 0 ≤ b) (ht : b < 1) :
    StrictMonoOn (blackNegative b) (Set.Icc (0:ℝ) 1) := by
  intro x hx y hy h
  have h0 := hx.1
  have h1 := hy.1
  have h2 := sub_pos.mpr ht
  have h3 := sub_pos.mpr h
  have h4 : 0 < 4-b := by linarith
  have h5 : 0 ≤ (7-2*b)*(x+y)-(4-b)*(x^2+x*y+y^2) := by
    have u : x^2+x*y+y^2 ≤ 3/2*(x+y) := by
      nlinarith [hx.2, hy.2, sq_nonneg (y-x)]
    nlinarith [mul_le_mul_of_nonneg_left u h4.le,
      mul_nonneg (show 0 ≤ 2-b by linarith) (add_nonneg h0 h1)]
  apply sub_pos.mp
  rw [show blackNegative b y - blackNegative b x =
    (y-x)*((1-b)^2 + b*((7-2*b)*(x+y)-(4-b)*(x^2+x*y+y^2))) by
      unfold blackNegative; ring]
  positivity

def blackPositive (b x : ℝ) := x + b*(1-x)^2/(1-b*x)

theorem black_positive_inverse {b x : ℝ} (hb : 0 ≤ b) (ht : b < 1)
    (hx : x ∈ Set.Icc (0:ℝ) 1) :
    (blackPositive b x - b) / ((1-b)^2 + b*(blackPositive b x-b)) = x := by
  have hd : 0 < 1-b*x := by nlinarith [hx.2]
  have he : blackPositive b x - b = x*(1-b)^2/(1-b*x) := by
    unfold blackPositive
    apply mul_right_cancel₀ hd.ne'
    rw [sub_mul, add_mul, div_mul_cancel₀ _ hd.ne', div_mul_cancel₀ _ hd.ne']
    ring
  rw [he]
  have hx0 := hx.1
  have hb0 := sub_pos.mpr ht
  have h : 0 < (1-b)^2 + b*(x*(1-b)^2/(1-b*x)) := by positivity
  apply (div_eq_iff h.ne').mpr
  apply mul_right_cancel₀ hd.ne'
  rw [div_mul_cancel₀ _ hd.ne', mul_assoc, add_mul, mul_assoc b, div_mul_cancel₀ _ hd.ne']
  ring

end
end PerceptualGrade
