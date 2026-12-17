import PerceptualGrade.DirectFocusAxis

/- Exact real properties of the Direct Focus Output path. The fitted output
   atlas is represented by its runtime capacity parameter. -/
namespace PerceptualGrade
noncomputable section
open Set

def directFocusSmoothstep (t : ℝ) : ℝ := t^2 * (3 - 2*t)

theorem direct_focus_smoothstep_bounds (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    directFocusSmoothstep t ∈ Icc (0 : ℝ) 1 := by
  constructor
  · unfold directFocusSmoothstep
    have hfactor : 0 ≤ 3 - 2*t := by linarith
    positivity
  · have h : 1 - directFocusSmoothstep t = (1-t)^2 * (1+2*t) := by
      unfold directFocusSmoothstep
      ring
    rw [← sub_nonneg, h]
    positivity

/-- DCTL's periodic handles use this convex smoothstep on each 60 degree arc. -/
def directFocusBlend (left right t : ℝ) : ℝ :=
  left + directFocusSmoothstep t * (right-left)

theorem direct_focus_blend_bounds (left right t low high : ℝ)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hleft0 : low ≤ left) (hleft1 : left ≤ high)
    (hright0 : low ≤ right) (hright1 : right ≤ high) :
    directFocusBlend left right t ∈ Icc low high := by
  obtain ⟨hs0, hs1⟩ := direct_focus_smoothstep_bounds t ht0 ht1
  unfold directFocusBlend
  by_cases h : left ≤ right
  · constructor <;> nlinarith
  · have h' : right ≤ left := le_of_not_ge h
    constructor <;> nlinarith

/-- DCTL's focus slope. `distance` is the positive quantity `54*D`. -/
def directFocusSlope (maximum distance focus intercept : ℝ) : ℝ :=
  maximum * ((intercept-focus) / (distance + |intercept-focus|))

theorem direct_focus_slope_denominator (distance focus intercept : ℝ)
    (hdistance : 0 < distance) :
    0 < distance + |intercept-focus| := by positivity

theorem direct_focus_slope_coordinate_strict_mono (distance focus : ℝ)
    (hdistance : 0 < distance) :
    StrictMono (fun intercept =>
      (intercept-focus) / (distance + |intercept-focus|)) := by
  intro x y hxy
  change (x-focus) / (distance + |x-focus|) <
    (y-focus) / (distance + |y-focus|)
  by_cases hx : 0 ≤ x-focus
  · have hy : 0 ≤ y-focus := le_trans hx (sub_le_sub_right hxy.le _)
    rw [abs_of_nonneg hx, abs_of_nonneg hy]
    apply (div_lt_div_iff₀ (by linarith) (by linarith)).2
    nlinarith
  · have hx' : x-focus < 0 := lt_of_not_ge hx
    by_cases hy : y-focus ≤ 0
    · rw [abs_of_neg hx', abs_of_nonpos hy]
      apply (div_lt_div_iff₀ (by linarith) (by linarith)).2
      nlinarith
    · have hy' : 0 < y-focus := lt_of_not_ge hy
      rw [abs_of_neg hx', abs_of_pos hy']
      have hleft : (x-focus) / (distance + -(x-focus)) < 0 :=
        div_neg_of_neg_of_pos hx' (by linarith)
      have hright : 0 < (y-focus) / (distance + (y-focus)) :=
        div_pos hy' (by linarith)
      linarith

theorem direct_focus_slope_monotone (maximum distance focus : ℝ)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) :
    Monotone (fun intercept => directFocusSlope maximum distance focus intercept) := by
  intro x y hxy
  by_cases h : x = y
  · simp [h]
  · have hlt : x < y := lt_of_le_of_ne hxy h
    have hstrict := direct_focus_slope_coordinate_strict_mono distance focus hdistance hlt
    unfold directFocusSlope
    exact mul_le_mul_of_nonneg_left hstrict.le hmaximum

theorem direct_focus_slope_bounded (maximum distance focus intercept : ℝ)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) :
    |directFocusSlope maximum distance focus intercept| ≤ maximum := by
  have hd := direct_focus_slope_denominator distance focus intercept hdistance
  unfold directFocusSlope
  rw [abs_mul, abs_of_nonneg hmaximum, abs_div,
    abs_of_nonneg (by positivity : 0 ≤ distance + |intercept-focus|)]
  have hratio : |intercept-focus| / (distance + |intercept-focus|) ≤ 1 := by
    apply (div_le_one hd).2
    linarith
  exact mul_le_of_le_one_right hmaximum hratio

/-- A finite focus uses the coordinate Y(F). At Focus J = 0 the limit is +maximum. -/
def directFocusSteering (maximum distance : ℝ) (focus : Option ℝ) (i : ℝ) : ℝ :=
  match focus with
  | none => maximum
  | some f => directFocusSlope maximum distance f i

theorem direct_focus_steering_bounded (maximum distance : ℝ) (focus : Option ℝ) (i : ℝ)
    (hm : 0 ≤ maximum) (hd : 0 < distance) :
    |directFocusSteering maximum distance focus i| ≤ maximum := by
  cases focus with
  | none => exact (abs_of_nonneg hm).le
  | some f => exact direct_focus_slope_bounded maximum distance f i hm hd

def directFocusInterceptPath (maximum distance : ℝ) (focus : Option ℝ) (c i : ℝ) : ℝ :=
  i + directFocusSteering maximum distance focus i * c

theorem direct_focus_intercept_path_strict_mono (maximum distance : ℝ) (focus : Option ℝ) (c : ℝ)
    (hm : 0 ≤ maximum) (hd : 0 < distance) (hc : 0 ≤ c) :
    StrictMono (directFocusInterceptPath maximum distance focus c) := by
  intro x y hxy
  have hs : directFocusSteering maximum distance focus x ≤
      directFocusSteering maximum distance focus y := by
    cases focus with
    | none => exact le_rfl
    | some f => exact direct_focus_slope_monotone maximum distance f hm hd hxy.le
  exact add_lt_add_of_lt_of_le hxy (mul_le_mul_of_nonneg_right hs hc)

/-- Bounded steering brackets the solution between target ± maximum * c. -/
theorem direct_focus_intercept_exists_unique (maximum distance : ℝ) (focus : Option ℝ) (c y : ℝ)
    (hm : 0 ≤ maximum) (hd : 0 < distance) (hc : 0 ≤ c) :
    ∃! i, directFocusInterceptPath maximum distance focus c i = y := by
  have hs : Continuous (directFocusSteering maximum distance focus) := by
    cases focus with
    | none => exact continuous_const
    | some f =>
      change Continuous (fun i : ℝ => maximum * ((i-f)/(distance + |i-f|)))
      apply Continuous.mul continuous_const
      apply Continuous.div (by fun_prop) (by fun_prop)
      intro i
      exact ne_of_gt (direct_focus_slope_denominator distance f i hd)
  have hcont : Continuous (directFocusInterceptPath maximum distance focus c) :=
    continuous_id.add (hs.mul continuous_const)
  have hleft := (abs_le.mp
    (direct_focus_steering_bounded maximum distance focus (y - maximum*c) hm hd)).2
  have hright := (abs_le.mp
    (direct_focus_steering_bounded maximum distance focus (y + maximum*c) hm hd)).1
  have hbracket : y ∈ Icc
      (directFocusInterceptPath maximum distance focus c (y - maximum*c))
      (directFocusInterceptPath maximum distance focus c (y + maximum*c)) := by
    unfold directFocusInterceptPath
    constructor
    · linarith only [mul_le_mul_of_nonneg_right hleft hc]
    · linarith only [mul_le_mul_of_nonneg_right hright hc]
  obtain ⟨i, _, hi⟩ := intermediate_value_Icc
    (show y - maximum*c ≤ y + maximum*c by linarith [mul_nonneg hm hc])
    hcont.continuousOn hbracket
  exact ⟨i, hi, fun j hj =>
    (direct_focus_intercept_path_strict_mono maximum distance focus c hm hd hc).injective
      (hj.trans hi.symm)⟩

/-- DCTL's rational shoulder in excess-chroma units. -/
def directFocusShoulder (amount excess : ℝ) : ℝ :=
  excess / (1 + amount * excess / 100)

def directFocusUnshoulder (amount mapped : ℝ) : ℝ :=
  mapped / (1 - amount * mapped / 100)

theorem direct_focus_shoulder_inverse (amount excess : ℝ)
    (hamount : 0 ≤ amount) (hexcess : 0 ≤ excess) :
    directFocusUnshoulder amount (directFocusShoulder amount excess) = excess := by
  have hden : 0 < 1 + amount * excess / 100 := by positivity
  have hden_ne : 1 + amount * excess / 100 ≠ 0 := ne_of_gt hden
  have hinv_ne :
      1 - amount * directFocusShoulder amount excess / 100 ≠ 0 := by
    unfold directFocusShoulder
    have heq : 1 - amount * (excess / (1 + amount * excess / 100)) / 100 =
        1 / (1 + amount * excess / 100) := by
      field_simp [hden_ne]
      ring
    rw [heq]
    positivity
  unfold directFocusUnshoulder directFocusShoulder
  field_simp [hden_ne, hinv_ne]
  ring

theorem direct_focus_shoulder_output_bound (amount excess : ℝ)
    (hamount : 0 ≤ amount) (hexcess : 0 ≤ excess) :
    amount * directFocusShoulder amount excess < 100 := by
  have hden : 0 < 1 + amount * excess / 100 := by positivity
  calc
    amount * directFocusShoulder amount excess =
        (amount * excess) / (1 + amount * excess / 100) := by
          unfold directFocusShoulder
          field_simp [ne_of_gt hden]
    _ < 100 := (div_lt_iff₀ hden).2 (by nlinarith)

theorem direct_focus_shoulder_inverse_right (amount mapped : ℝ)
    (_hamount : 0 ≤ amount) (_hmapped : 0 ≤ mapped) (hasymptote : amount * mapped < 100) :
    directFocusShoulder amount (directFocusUnshoulder amount mapped) = mapped := by
  have hden : 0 < 1 - amount * mapped / 100 := by
    have h := (div_lt_one (by norm_num : (0:ℝ) < 100)).2 hasymptote
    linarith
  have hden_ne : 1 - amount * mapped / 100 ≠ 0 := ne_of_gt hden
  have hshoulder_den :
      1 + amount * directFocusUnshoulder amount mapped / 100 =
        1 / (1 - amount * mapped / 100) := by
    unfold directFocusUnshoulder
    field_simp [hden_ne]
    ring
  unfold directFocusShoulder
  rw [hshoulder_den]
  unfold directFocusUnshoulder
  have hden100 : 100 - mapped * amount ≠ 0 := by
    nlinarith [hasymptote]
  field_simp [hden_ne, hden100]

theorem direct_focus_shoulder_strict_mono (amount : ℝ) (hamount : 0 ≤ amount) :
    StrictMonoOn (directFocusShoulder amount) (Ici 0) := by
  intro x hx y hy hxy
  have hpx : 0 ≤ amount*x := mul_nonneg hamount hx
  have hpy : 0 ≤ amount*y := mul_nonneg hamount hy
  have hdx : 0 < 1 + amount*x/100 := by linarith
  have hdy : 0 < 1 + amount*y/100 := by linarith
  unfold directFocusShoulder
  apply (div_lt_div_iff₀ hdx hdy).2
  nlinarith

theorem direct_focus_intercept_unique (maximum distance : ℝ) (focus : Option ℝ)
    (chroma : ℝ) (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance)
    (hchroma : 0 ≤ chroma) {x y lightness : ℝ}
    (hx : lightness = directFocusInterceptPath maximum distance focus chroma x)
    (hy : lightness = directFocusInterceptPath maximum distance focus chroma y) :
    x = y := by
  apply (direct_focus_intercept_path_strict_mono maximum distance focus chroma
    hmaximum hdistance hchroma).injective
  rw [← hx, ← hy]

def directFocusInterceptInverse (maximum distance : ℝ) (focus : Option ℝ)
    (chroma target : ℝ) : ℝ :=
  Classical.epsilon (fun i => directFocusInterceptPath maximum distance focus chroma i = target)

theorem direct_focus_intercept_inverse_spec (maximum distance : ℝ) (focus : Option ℝ)
    (chroma target : ℝ) (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance)
    (hchroma : 0 ≤ chroma) :
    directFocusInterceptPath maximum distance focus chroma
      (directFocusInterceptInverse maximum distance focus chroma target) = target := by
  obtain ⟨i, hi, _⟩ := direct_focus_intercept_exists_unique maximum distance focus chroma target
    hmaximum hdistance hchroma
  exact Classical.epsilon_spec (p := fun j =>
    directFocusInterceptPath maximum distance focus chroma j = target) ⟨i, hi⟩

def directFocusActivePathForward (shadow highlight white maximum distance : ℝ)
    (focus : Option ℝ) (amount knee height radius : ℝ) : ℝ × ℝ :=
  let intercept := directFocusInterceptInverse maximum distance focus radius
    (directFocusAxis shadow highlight white height)
  let slope := directFocusSteering maximum distance focus intercept
  let kneeHeight := directFocusAxisIntersection shadow highlight white (slope * knee) intercept
  let start := knee * kneeHeight
  let mappedRadius := if radius ≤ start then radius else
    start + directFocusShoulder amount (radius - start)
  let position := directFocusAxis shadow highlight white height + slope * (mappedRadius - radius)
  let mappedHeight := directFocusAxisIntersection shadow highlight white 0 position
  (mappedHeight, mappedRadius)

def directFocusActivePathInverse (shadow highlight white maximum distance : ℝ)
    (focus : Option ℝ) (amount knee : ℝ) (output : ℝ × ℝ) : ℝ × ℝ :=
  let intercept := directFocusInterceptInverse maximum distance focus output.2
    (directFocusAxis shadow highlight white output.1)
  let slope := directFocusSteering maximum distance focus intercept
  let kneeHeight := directFocusAxisIntersection shadow highlight white (slope * knee) intercept
  let start := knee * kneeHeight
  let radius := if output.2 ≤ start then output.2 else
    start + directFocusUnshoulder amount (output.2 - start)
  let position := directFocusAxis shadow highlight white output.1 + slope * (radius - output.2)
  let height := directFocusAxisIntersection shadow highlight white 0 position
  (height, radius)

/-- The mapped point remains on the active side of the knee. When the
    shoulder branch moves radius above its start, the bounded path slope and
    the axis expansion bound keep it above the knee. -/
theorem direct_focus_path_preserves_active
    (shadow highlight white slope knee intercept height outputHeight radius outputRadius
      kneeHeight start : ℝ)
    (horder : shadow ≤ highlight)
    (hknee : 0 ≤ knee) (hrate : slope * knee < 1)
    (hheight : height ∈ Ioo (0 : ℝ) white)
    (houtputHeight : outputHeight ∈ Ioo (0 : ℝ) white)
    (hkneeHeight : kneeHeight ∈ Ioo (0 : ℝ) white)
    (hactive : knee * height < radius) (hstart : start = knee * kneeHeight)
    (hkneeEquation : directFocusAxis shadow highlight white kneeHeight -
      slope * knee * kneeHeight = intercept)
    (hsourcePath : directFocusAxis shadow highlight white height - slope * radius = intercept)
    (hforwardPath : directFocusAxis shadow highlight white outputHeight -
      slope * outputRadius = intercept)
    (hnoop : radius ≤ start → outputRadius = radius)
    (hshoulder : start < radius → start < outputRadius) :
    knee * outputHeight < outputRadius := by
  by_cases hNoop : radius ≤ start
  · have hRadius := hnoop hNoop
    rw [hRadius] at hforwardPath
    have hHeight : outputHeight = height := by
      apply direct_focus_axis_intersection_unique shadow highlight white 0
        (directFocusAxis shadow highlight white height) horder (by norm_num) houtputHeight hheight
      · linarith only [hforwardPath, hsourcePath]
      · ring
    rw [hHeight, hRadius]
    exact hactive
  have hOutStart := hshoulder (lt_of_not_ge hNoop)
  by_cases hle : outputHeight ≤ kneeHeight
  · rw [hstart] at hOutStart
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hle hknee) hOutStart
  have hExpand := direct_focus_axis_expands_interval shadow highlight white horder
    hkneeHeight houtputHeight (le_of_not_ge hle)
  have hAxisDelta : directFocusAxis shadow highlight white outputHeight -
      directFocusAxis shadow highlight white kneeHeight = slope * (outputRadius - start) := by
    rw [hstart]
    linarith only [hforwardPath, hkneeEquation]
  rw [hAxisDelta] at hExpand
  have hScaled := mul_le_mul_of_nonneg_left hExpand hknee
  have hBound := mul_lt_mul_of_pos_right hrate (sub_pos.mpr hOutStart)
  linarith only [hScaled, hBound, hstart]

theorem direct_focus_path_roundtrip
    (shadow highlight white maximum distance amount knee height radius : ℝ)
    (focus : Option ℝ)
    (hshadow : 0 < shadow) (horder : shadow ≤ highlight) (hhighlight : highlight < white)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) (hamount : 0 ≤ amount)
    (hknee : 0 ≤ knee) (hmaxknee : maximum * knee < 1)
    (hheight : height ∈ Ioo (0 : ℝ) white) (hradius : 0 ≤ radius)
    (hactive : knee * height < radius) :
    (directFocusActivePathForward shadow highlight white maximum distance focus amount knee
      height radius).1 ∈ Ioo (0 : ℝ) white ∧
    knee * (directFocusActivePathForward shadow highlight white maximum distance focus amount knee
      height radius).1 <
      (directFocusActivePathForward shadow highlight white maximum distance focus amount knee
        height radius).2 ∧
    directFocusActivePathInverse shadow highlight white maximum distance focus amount knee
      (directFocusActivePathForward shadow highlight white maximum distance focus amount knee height radius) =
      (height, radius) := by
  let intercept := directFocusInterceptInverse maximum distance focus radius
    (directFocusAxis shadow highlight white height)
  let slope := directFocusSteering maximum distance focus intercept
  let kneeHeight := directFocusAxisIntersection shadow highlight white (slope * knee) intercept
  let start := knee * kneeHeight
  let mappedRadius := if radius ≤ start then radius else
    start + directFocusShoulder amount (radius - start)
  let position := directFocusAxis shadow highlight white height + slope * (mappedRadius - radius)
  let mappedHeight := directFocusAxisIntersection shadow highlight white 0 position
  let output : ℝ × ℝ :=
    (mappedHeight, mappedRadius)
  have hintSpec := direct_focus_intercept_inverse_spec maximum distance focus radius
    (directFocusAxis shadow highlight white height) hmaximum hdistance hradius
  have hkneeRate : slope * knee < 1 := by
    have hslope := direct_focus_steering_bounded maximum distance focus intercept hmaximum hdistance
    calc
      slope * knee ≤ maximum * knee := mul_le_mul_of_nonneg_right (abs_le.mp hslope).2 hknee
      _ < 1 := hmaxknee
  have hkneeWitness := (direct_focus_axis_intersection_exists_unique shadow highlight white
    (slope * knee) intercept hshadow horder hhighlight hkneeRate).exists
  have hkneeSpec := direct_focus_axis_intersection_spec shadow highlight white (slope * knee)
    intercept hkneeWitness
  have hNoopMapped : radius ≤ start → mappedRadius = radius := by
    intro h
    simp [mappedRadius, h]
  have hShoulderMapped : start < radius → start < mappedRadius := by
    intro h
    have hexcess : 0 < radius - start := sub_pos.mpr h
    have hshoulder : 0 < directFocusShoulder amount (radius - start) := by
      unfold directFocusShoulder
      positivity
    dsimp [mappedRadius]
    split_ifs with hle
    · exact False.elim ((not_le_of_gt h) hle)
    · exact lt_add_of_pos_right start hshoulder
  have hsourcePath : directFocusAxis shadow highlight white height =
      directFocusInterceptPath maximum distance focus radius intercept := by
    exact hintSpec.symm
  have hsourceEquation :
      directFocusAxis shadow highlight white height - slope * radius = intercept := by
    rw [hsourcePath]
    unfold directFocusInterceptPath
    dsimp [slope]
    ring
  have hkneeEquation :
      directFocusAxis shadow highlight white kneeHeight -
        slope * knee * kneeHeight = intercept := by
    have h := hkneeSpec.2
    dsimp [slope] at h
    nlinarith [h]
  have hpositionWitness : ∃ x, x ∈ Ioo (0 : ℝ) white ∧
      directFocusAxis shadow highlight white x - 0 * x = position := by
    exact (direct_focus_axis_intersection_exists_unique shadow highlight white 0 position
      hshadow horder hhighlight (by norm_num)).exists
  have hheightSpec := direct_focus_axis_intersection_spec shadow highlight white 0
    position hpositionWitness
  have hforwardPath : directFocusAxis shadow highlight white mappedHeight =
      directFocusInterceptPath maximum distance focus mappedRadius intercept := by
    have hposition : directFocusAxis shadow highlight white mappedHeight = position := by
      simpa only [zero_mul, sub_zero] using hheightSpec.2
    rw [hposition]
    dsimp [position]
    rw [hsourcePath]
    unfold directFocusInterceptPath
    dsimp [slope]
    ring
  have hforwardEquation :
      directFocusAxis shadow highlight white mappedHeight - slope * mappedRadius = intercept := by
    rw [hforwardPath]
    unfold directFocusInterceptPath
    dsimp [slope]
    ring
  have hmappedActive : knee * mappedHeight < mappedRadius := by
    apply direct_focus_path_preserves_active shadow highlight white slope knee intercept height
      mappedHeight radius mappedRadius kneeHeight start horder hknee
      hkneeRate hheight hheightSpec.1 hkneeSpec.1 hactive rfl hkneeEquation
      hsourceEquation hforwardEquation hNoopMapped hShoulderMapped
  have hmappedNonneg : 0 ≤ mappedRadius := by
    have hheight0 : 0 ≤ mappedHeight := le_of_lt hheightSpec.1.1
    exact le_trans (mul_nonneg hknee hheight0) hmappedActive.le
  have hInverseSpec := direct_focus_intercept_inverse_spec maximum distance focus mappedRadius
    (directFocusAxis shadow highlight white mappedHeight) hmaximum hdistance hmappedNonneg
  have hInversePath : directFocusAxis shadow highlight white mappedHeight =
      directFocusInterceptPath maximum distance focus mappedRadius
        (directFocusInterceptInverse maximum distance focus mappedRadius
          (directFocusAxis shadow highlight white mappedHeight)) := hInverseSpec.symm
  have hIntercept : directFocusInterceptInverse maximum distance focus mappedRadius
      (directFocusAxis shadow highlight white mappedHeight) = intercept := by
    apply direct_focus_intercept_unique maximum distance focus mappedRadius
      hmaximum hdistance hmappedNonneg
      (lightness := directFocusAxis shadow highlight white mappedHeight)
      hInversePath hforwardPath
  have hInverseKneeHeight :
      directFocusAxisIntersection shadow highlight white
        (directFocusSteering maximum distance focus
          (directFocusInterceptInverse maximum distance focus mappedRadius
            (directFocusAxis shadow highlight white mappedHeight)) * knee)
        (directFocusInterceptInverse maximum distance focus mappedRadius
          (directFocusAxis shadow highlight white mappedHeight)) = kneeHeight := by
    rw [hIntercept]
  have hInverseSlope :
      directFocusSteering maximum distance focus
        (directFocusInterceptInverse maximum distance focus mappedRadius
          (directFocusAxis shadow highlight white mappedHeight)) = slope := by
    rw [hIntercept]
  have hInverseStart :
      knee * directFocusAxisIntersection shadow highlight white
        (directFocusSteering maximum distance focus
          (directFocusInterceptInverse maximum distance focus mappedRadius
            (directFocusAxis shadow highlight white mappedHeight)) * knee)
        (directFocusInterceptInverse maximum distance focus mappedRadius
          (directFocusAxis shadow highlight white mappedHeight)) = start := by
    rw [hInverseKneeHeight]
  have hShoulderBack (hstart : start < radius) :
      start + directFocusUnshoulder amount (mappedRadius - start) = radius := by
    dsimp [mappedRadius]
    split_ifs with hle
    · exact False.elim ((not_le_of_gt hstart) hle)
    · simp only [add_sub_cancel_left]
      rw [direct_focus_shoulder_inverse amount (radius - start) hamount
        (sub_nonneg.mpr hstart.le)]
      ring
  have hHeightBack : directFocusAxisIntersection shadow highlight white 0
      (directFocusAxis shadow highlight white mappedHeight +
        directFocusSteering maximum distance focus intercept * (radius - mappedRadius)) = height := by
    have hpos : directFocusAxis shadow highlight white mappedHeight + slope * (radius - mappedRadius) =
        directFocusAxis shadow highlight white height := by
      rw [hforwardPath, hsourcePath]
      unfold directFocusInterceptPath
      dsimp [intercept]
      ring
    rw [hpos]
    simpa only [zero_mul, sub_zero] using direct_focus_axis_intersection_left
      shadow highlight white 0 horder (by norm_num) hheight
  have hRadiusBack :
      (if mappedRadius ≤ start then mappedRadius else
        start + directFocusUnshoulder amount (mappedRadius - start)) = radius := by
    by_cases hNoop : radius ≤ start
    · rw [hNoopMapped hNoop]
      simp only [hNoop, ↓reduceIte]
    · have hstart : start < radius := lt_of_not_ge hNoop
      simp only [not_le_of_gt (hShoulderMapped hstart), ↓reduceIte]
      exact hShoulderBack hstart
  refine ⟨hheightSpec.1, hmappedActive, ?_⟩
  change directFocusActivePathInverse shadow highlight white maximum distance focus amount knee output =
    (height, radius)
  simp only [directFocusActivePathInverse, output]
  rw [hInverseStart, hInverseSlope, hRadiusBack]
  exact Prod.ext hHeightBack rfl

/-- The output dispatch includes DCTL's unchanged zero-amount and below-knee
    branches. The active branch is the rational shoulder path above. -/
def directFocusOutputCoreForward
    (shadow highlight white maximum distance amount knee height radius : ℝ)
    (focus : Option ℝ) : ℝ × ℝ :=
  if amount = 0 ∨ radius ≤ knee * height then (height, radius) else
    directFocusActivePathForward shadow highlight white maximum distance focus amount knee
      height radius

def directFocusOutputCoreInverse (shadow highlight white maximum distance amount knee : ℝ)
    (focus : Option ℝ) (output : ℝ × ℝ) : ℝ × ℝ :=
  if amount = 0 ∨ output.2 ≤ knee * output.1 then output else
    directFocusActivePathInverse shadow highlight white maximum distance focus amount knee
      output

theorem direct_focus_output_core_roundtrip
    (shadow highlight white maximum distance amount knee height radius : ℝ)
    (focus : Option ℝ)
    (hshadow : 0 < shadow) (horder : shadow ≤ highlight) (hhighlight : highlight < white)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) (hamount : 0 ≤ amount)
    (hknee : 0 ≤ knee) (hmaxknee : maximum * knee < 1)
    (hheight : height ∈ Ioo (0 : ℝ) white) (hradius : 0 ≤ radius) :
    (directFocusOutputCoreForward shadow highlight white maximum distance amount knee
      height radius focus).1 ∈ Ioo (0 : ℝ) white ∧
    directFocusOutputCoreInverse shadow highlight white maximum distance amount knee focus
      (directFocusOutputCoreForward shadow highlight white maximum distance amount knee
        height radius focus) = (height, radius) := by
  by_cases hdispatch : amount = 0 ∨ radius ≤ knee * height
  · simp [directFocusOutputCoreForward, directFocusOutputCoreInverse, hdispatch, hheight]
  obtain ⟨hne, habove⟩ := not_or.mp hdispatch
  obtain ⟨hopen, hactive, hback⟩ := direct_focus_path_roundtrip shadow highlight white
    maximum distance amount knee height radius focus hshadow horder hhighlight hmaximum
    hdistance hamount hknee hmaxknee hheight hradius (lt_of_not_ge habove)
  rw [directFocusOutputCoreForward, ite_eq_right hdispatch]
  refine ⟨hopen, ?_⟩
  rw [directFocusOutputCoreInverse, ite_eq_right (not_or.mpr ⟨hne, not_le_of_gt hactive⟩)]
  exact hback

/-- At zero and outside cube white, the DCTL keeps the height fixed. -/
def directFocusHorizontal (curve : ℝ → ℝ) (start radius : ℝ) : ℝ :=
  if radius ≤ start then radius else start + curve (radius - start)

theorem direct_focus_horizontal_roundtrip (amount start radius : ℝ) (hamount : 0 ≤ amount) :
    directFocusHorizontal (directFocusUnshoulder amount) start
      (directFocusHorizontal (directFocusShoulder amount) start radius) = radius := by
  by_cases h : radius ≤ start
  · simp [directFocusHorizontal, h]
  have he : 0 < radius - start := sub_pos.mpr (lt_of_not_ge h)
  have hp : 0 < directFocusShoulder amount (radius - start) := by
    unfold directFocusShoulder
    positivity
  have hforward : directFocusHorizontal (directFocusShoulder amount) start radius =
      start + directFocusShoulder amount (radius - start) := by
    simp [directFocusHorizontal, h]
  have houter : start < start + directFocusShoulder amount (radius - start) :=
    lt_add_of_pos_right start hp
  rw [hforward]
  simp [directFocusHorizontal, not_le.mpr houter, add_sub_cancel_left,
    direct_focus_shoulder_inverse amount (radius - start) hamount he.le]

/-- Run the interior path on the magnitude and restore the input sign.
    Outside the open interval only the chroma shoulder is active. -/
def directFocusSignedOutputCoreForward
    (shadow highlight white maximum distance amount knee ja radius : ℝ)
    (focus : Option ℝ) : ℝ × ℝ :=
  if |ja| ∈ Ioo (0 : ℝ) white then
    let core := directFocusOutputCoreForward shadow highlight white maximum distance amount knee
      |ja| radius focus
    (if ja < 0 then -core.1 else core.1, core.2)
  else (ja, directFocusHorizontal (directFocusShoulder amount) (knee * |ja|) radius)

def directFocusSignedOutputCoreInverse
    (shadow highlight white maximum distance amount knee : ℝ)
    (focus : Option ℝ) (output : ℝ × ℝ) : ℝ × ℝ :=
  if |output.1| ∈ Ioo (0 : ℝ) white then
    let core := directFocusOutputCoreInverse shadow highlight white maximum distance amount knee
      focus (|output.1|, output.2)
    (if output.1 < 0 then -core.1 else core.1, core.2)
  else (output.1, directFocusHorizontal (directFocusUnshoulder amount) (knee * |output.1|) output.2)

/-- With limiting disabled the inverse recovers both signs and the horizontal
    paths, including a zero-lightness input with nonzero chroma. -/
theorem direct_focus_signed_output_left_inverse
    (shadow highlight white maximum distance amount knee ja radius : ℝ)
    (focus : Option ℝ)
    (hshadow : 0 < shadow) (horder : shadow ≤ highlight) (hhighlight : highlight < white)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) (hamount : 0 ≤ amount)
    (hknee : 0 ≤ knee) (hmaxknee : maximum * knee < 1) (hradius : 0 ≤ radius) :
    directFocusSignedOutputCoreInverse shadow highlight white maximum distance amount knee focus
      (directFocusSignedOutputCoreForward shadow highlight white maximum distance amount knee
        ja radius focus) = (ja, radius) := by
  by_cases hopen : |ja| ∈ Ioo (0 : ℝ) white
  · let out := directFocusOutputCoreForward shadow highlight white maximum distance amount knee
      |ja| radius focus
    have hcore := direct_focus_output_core_roundtrip shadow highlight white maximum distance amount
      knee |ja| radius focus hshadow horder hhighlight hmaximum hdistance hamount hknee
      hmaxknee hopen hradius
    have hmem : out.1 ∈ Ioo (0 : ℝ) white := hcore.1
    have hback : directFocusOutputCoreInverse shadow highlight white maximum distance amount
        knee focus (out.1, out.2) = (|ja|, radius) := hcore.2
    rw [directFocusSignedOutputCoreForward, ite_eq_left hopen]
    change directFocusSignedOutputCoreInverse shadow highlight white maximum distance amount
      knee focus (if ja < 0 then -out.1 else out.1, out.2) = (ja, radius)
    by_cases h : ja < 0
    · rw [ite_eq_left h]
      simp only [directFocusSignedOutputCoreInverse, abs_neg, abs_of_pos hmem.1, hmem,
        neg_neg_of_pos hmem.1, ↓reduceIte, hback]
      rw [abs_of_neg h, neg_neg]
    · rw [ite_eq_right h]
      simp only [directFocusSignedOutputCoreInverse, abs_of_pos hmem.1, hmem,
        not_lt.mpr hmem.1.le, ↓reduceIte, hback]
      rw [abs_of_nonneg (le_of_not_gt h)]
  · simp only [directFocusSignedOutputCoreForward, directFocusSignedOutputCoreInverse,
      hopen, ↓reduceIte, direct_focus_horizontal_roundtrip amount _ radius hamount]

/-- For a fixed hue and output gamut, the atlas gives the inset radius at
    each height. The secant correction supplies a scale at the candidate
    radius. No regularity or global containment of the atlas is required. -/
structure DirectFocusBoundary where
  atlas : ℝ → ℝ
  rgb : ℝ × ℝ → Fin 3 → ℝ
  faceScale : ℝ → ℝ → ℝ

def strictOutputCubeInterior (rgb : Fin 3 → ℝ) : Prop :=
  ∀ i, 0 < rgb i ∧ rgb i < 1024

def outsideOutputCube (rgb : Fin 3 → ℝ) : Prop :=
  ∃ i, rgb i < 0 ∨ 1024 < rgb i

open scoped Classical

/-- On the physical response domain an interior point violates no face.
    Elsewhere the DCTL clamps its secant correction to [0, 1]. -/
def directFocusRepair (b : DirectFocusBoundary) (height radius : ℝ) : ℝ :=
  if outsideOutputCube (b.rgb (height, radius)) then
    radius * min 1 (max 0 (b.faceScale height radius))
  else radius

def directFocusCutoff (b : DirectFocusBoundary) (height : ℝ) : ℝ :=
  directFocusRepair b height (b.atlas height)

theorem direct_focus_cutoff_le_atlas (b : DirectFocusBoundary) (height : ℝ)
    (hatlas : 0 ≤ b.atlas height) : directFocusCutoff b height ≤ b.atlas height := by
  unfold directFocusCutoff directFocusRepair
  split
  · exact mul_le_of_le_one_right hatlas (min_le_left _ _)
  · exact le_rfl

/-- The forward pass repairs the capped candidate. The inverse compares
    against the repaired atlas radius. Neutral points bypass both lookups. -/
def directFocusLimit (b : DirectFocusBoundary) (white : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  if p.1 ≤ 0 then (0, 0) else
  if white ≤ p.1 then (white, 0) else
  if p.2 = 0 then p else
  (p.1, directFocusRepair b p.1 (min (b.atlas p.1) p.2))

def directFocusInterior (b : DirectFocusBoundary) (p : ℝ × ℝ) : Prop :=
  0 ≤ p.2 ∧ strictOutputCubeInterior (b.rgb p) ∧
    (p.2 = 0 ∨ p.2 < directFocusCutoff b p.1)

def directFocusUnlimit (b : DirectFocusBoundary) (white : ℝ) (p : ℝ × ℝ) :
    Option (ℝ × ℝ) :=
  if p.1 ∈ Ioo (0 : ℝ) white ∧ directFocusInterior b p then some p else none

theorem direct_focus_capacity_identity (b : DirectFocusBoundary) (white : ℝ) (p : ℝ × ℝ)
    (hheight : p.1 ∈ Ioo (0 : ℝ) white) (hatlas : 0 ≤ b.atlas p.1)
    (hinterior : directFocusInterior b p) : directFocusLimit b white p = p := by
  rw [directFocusLimit, ite_eq_right (not_le_of_gt hheight.1),
    ite_eq_right (not_le_of_gt hheight.2)]
  by_cases h : p.2 = 0
  · exact ite_eq_left h
  have hlt := lt_of_lt_of_le (hinterior.2.2.resolve_left h)
    (direct_focus_cutoff_le_atlas b p.1 hatlas)
  have hinside : ¬ outsideOutputCube (b.rgb p) := by
    intro houtside
    obtain ⟨i, hi⟩ := houtside
    rcases hi with hlow | hhigh
    · exact (not_lt_of_ge (hinterior.2.1 i).1.le) hlow
    · exact (not_lt_of_ge (hinterior.2.1 i).2.le) hhigh
  rw [ite_eq_right h, min_eq_right hlt.le, directFocusRepair, ite_eq_right hinside]

theorem direct_focus_output_capacity_left_inverse (b : DirectFocusBoundary)
    (white : ℝ) (p : ℝ × ℝ) (hheight : p.1 ∈ Ioo (0 : ℝ) white)
    (hatlas : 0 ≤ b.atlas p.1) (hinterior : directFocusInterior b p) :
    directFocusUnlimit b white (directFocusLimit b white p) = some p := by
  rw [direct_focus_capacity_identity b white p hheight hatlas hinterior,
    directFocusUnlimit, ite_eq_left (And.intro hheight hinterior)]

/-- A radius at or above the atlas lookup maps to the repaired cutoff and is
    rejected there when the cutoff is nonzero. -/
theorem direct_focus_capacity_rejects_clipped (b : DirectFocusBoundary)
    (white height radius : ℝ) (hheight : height ∈ Ioo (0 : ℝ) white)
    (hradius : 0 < radius) (hclip : b.atlas height ≤ radius)
    (hne : directFocusCutoff b height ≠ 0) :
    directFocusUnlimit b white (directFocusLimit b white (height, radius)) = none := by
  have hmap : directFocusLimit b white (height, radius) =
      (height, directFocusCutoff b height) := by
    simp only [directFocusLimit, not_le_of_gt hheight.1, not_le_of_gt hheight.2,
      hradius.ne', ↓reduceIte, min_eq_left hclip, directFocusCutoff]
  rw [hmap, directFocusUnlimit]
  apply ite_eq_right
  intro h
  exact lt_irrefl _ (h.2.2.2.resolve_left hne)

/-- With the limiter enabled, compose the analytic inverse with the
    admissibility test on the mapped point. -/
theorem direct_focus_output_left_inverse
    (shadow highlight white maximum distance amount knee height radius : ℝ)
    (focus : Option ℝ) (b : DirectFocusBoundary)
    (hshadow : 0 < shadow) (horder : shadow ≤ highlight) (hhighlight : highlight < white)
    (hmaximum : 0 ≤ maximum) (hdistance : 0 < distance) (hamount : 0 ≤ amount)
    (hknee : 0 ≤ knee) (hmaxknee : maximum * knee < 1)
    (hheight : height ∈ Ioo (0 : ℝ) white) (hradius : 0 ≤ radius)
    (hatlas : ∀ h ∈ Ioo (0 : ℝ) white, 0 ≤ b.atlas h)
    (hinterior : directFocusInterior b
      (directFocusOutputCoreForward shadow highlight white maximum distance amount knee
        height radius focus)) :
    Option.map (directFocusOutputCoreInverse shadow highlight white maximum distance amount knee focus)
      (directFocusUnlimit b white (directFocusLimit b white
        (directFocusOutputCoreForward shadow highlight white maximum distance amount knee
          height radius focus))) = some (height, radius) := by
  obtain ⟨hopen, hback⟩ := direct_focus_output_core_roundtrip shadow highlight white maximum
    distance amount knee height radius focus hshadow horder hhighlight hmaximum hdistance
    hamount hknee hmaxknee hheight hradius
  rw [direct_focus_output_capacity_left_inverse b white _ hopen (hatlas _ hopen) hinterior]
  exact congrArg some hback

/-- Focus Density uses a fraction of the available steering range at this knee. -/
def directFocusDensityMaximum (density knee : ℝ) : ℝ :=
  density * ((9/10) / max knee (9/10))

theorem direct_focus_density_bounds (density knee : ℝ)
    (hdensity : density ∈ Icc (0 : ℝ) 1) (hknee : 0 ≤ knee) :
    directFocusDensityMaximum density knee ∈ Icc (0 : ℝ) 1 ∧
    directFocusDensityMaximum density knee * knee ≤ 9/10 := by
  have hden : (0 : ℝ) < max knee (9/10) :=
    lt_of_lt_of_le (by norm_num) (le_max_right _ _)
  have hscale : 0 ≤ (9/10) / max knee (9/10) := by positivity
  have hle : directFocusDensityMaximum density knee ≤ (9/10) / max knee (9/10) := by
    calc
      _ ≤ 1 * ((9/10) / max knee (9/10)) :=
        mul_le_mul_of_nonneg_right hdensity.2 hscale
      _ = _ := one_mul _
  refine ⟨⟨mul_nonneg hdensity.1 hscale, hle.trans ((div_le_one hden).2 (le_max_right _ _))⟩, ?_⟩
  calc
    _ ≤ (9/10) / max knee (9/10) * knee :=
      mul_le_mul_of_nonneg_right hle hknee
    _ ≤ (9/10) / max knee (9/10) * max knee (9/10) :=
      mul_le_mul_of_nonneg_left (le_max_left _ _) hscale
    _ = 9/10 := div_mul_cancel₀ _ hden.ne'

/-- The fixed transitions and distance include zero steering and the horizontal tails. -/
theorem direct_focus_density_signed_output_left_inverse
    (white density amount knee ja radius : ℝ) (focus : Option ℝ)
    (hwhite : 985 < white) (hdensity : density ∈ Icc (0 : ℝ) 1)
    (hamount : 0 ≤ amount) (hknee : 0 ≤ knee) (hradius : 0 ≤ radius) :
    directFocusSignedOutputCoreInverse 10 985 white (directFocusDensityMaximum density knee)
      54 amount knee focus (directFocusSignedOutputCoreForward 10 985 white
        (directFocusDensityMaximum density knee) 54 amount knee ja radius focus) =
      (ja, radius) := by
  obtain ⟨hm, hmk⟩ := direct_focus_density_bounds density knee hdensity hknee
  exact direct_focus_signed_output_left_inverse 10 985 white _ 54 amount knee ja radius focus
    (by norm_num) (by norm_num) hwhite hm.1 (by norm_num) hamount hknee
    (lt_of_le_of_lt hmk (by norm_num)) hradius

/-- As for Direct Focus, the limited inverse requires the mapped point to be interior. -/
theorem direct_focus_density_output_left_inverse
    (white density amount knee height radius : ℝ) (focus : Option ℝ) (b : DirectFocusBoundary)
    (hwhite : 985 < white) (hdensity : density ∈ Icc (0 : ℝ) 1)
    (hamount : 0 ≤ amount) (hknee : 0 ≤ knee)
    (hheight : height ∈ Ioo (0 : ℝ) white) (hradius : 0 ≤ radius)
    (hatlas : ∀ h ∈ Ioo (0 : ℝ) white, 0 ≤ b.atlas h)
    (hinterior : directFocusInterior b
      (directFocusOutputCoreForward 10 985 white (directFocusDensityMaximum density knee)
        54 amount knee height radius focus)) :
    Option.map (directFocusOutputCoreInverse 10 985 white (directFocusDensityMaximum density knee)
      54 amount knee focus) (directFocusUnlimit b white (directFocusLimit b white
        (directFocusOutputCoreForward 10 985 white (directFocusDensityMaximum density knee)
          54 amount knee height radius focus))) = some (height, radius) := by
  obtain ⟨hm, hmk⟩ := direct_focus_density_bounds density knee hdensity hknee
  exact direct_focus_output_left_inverse 10 985 white _ 54 amount knee height radius focus b
    (by norm_num) (by norm_num) hwhite hm.1 (by norm_num) hamount hknee
    (lt_of_le_of_lt hmk (by norm_num)) hheight hradius hatlas hinterior

end
end PerceptualGrade
