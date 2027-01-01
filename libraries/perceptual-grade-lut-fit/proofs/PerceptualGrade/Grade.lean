import PerceptualGrade.Regional
import PerceptualGrade.Spline

namespace PerceptualGrade
noncomputable section

-- A chain records partial graphs in execution order. Reversal walks the
-- entries in reverse order and flips each direction, even for a mixed Stack.
def chain : List Stage → Stage
  | [] => exact id
  | s :: rest => serial s (chain rest)

theorem chain_exact {ss : List Stage} (good : ∀ s ∈ ss, reversible s) :
    reversible (chain ss) := by
  induction ss with
  | nil => exact exact_of_left (g := id) (fun _ => rfl)
  | cons s rest ih =>
    exact serial_exact (good s (by simp)) (ih fun t ht => good t (by simp [ht]))

theorem chain_append (ss ts : List Stage) : chain (ss ++ ts) = serial (chain ss) (chain ts) := by
  induction ss with
  | nil => funext x y; simp [chain, serial, exact]
  | cons s ss ih =>
    rw [List.cons_append, chain, ih, chain]
    funext x y
    apply propext
    exact ⟨fun ⟨a, p, b, q, r⟩ => ⟨b, ⟨a, p, q⟩, r⟩,
           fun ⟨b, ⟨a, p, q⟩, r⟩ => ⟨a, p, b, q, r⟩⟩

theorem reverse_chain (ss : List Stage) :
    chain (ss.reverse.map back) = back (chain ss) := by
  induction ss with
  | nil => funext x y; simp [chain, back, exact, eq_comm]
  | cons s ss ih =>
    rw [List.reverse_cons, List.map_append, chain_append, ih, chain, reverse_serial]
    have singleton : chain [back s] = back s := by
      funext x y; simp [chain, serial, exact]
    rw [List.map_singleton, singleton]

-- Physical parameters of the open operator after deriving coefficients.
-- Matrix determinants are checked for inversion. The hue representative
-- may change at a seam, so source and target use separate polar charts.
structure Grade where
  enter : Matrix (Fin 3) (Fin 3) ℝ
  leave : Matrix (Fin 3) (Fin 3) ℝ
  fl : ℝ
  aw : ℝ
  gamma : ℝ
  sourceHue : Pixel → ℝ
  warpedHue : Pixel → ℝ
  finalHue : Pixel → ℝ
  revolution : Set ℝ
  warp : ℝ → ℝ
  density : ℝ → ℝ
  tone : ℝ → ℝ
  initial : ℝ
  region : ℝ → ℝ
  weight : ℝ → ℝ
  lift : ℝ
  tint : ℝ → ℝ × ℝ
  contrast : ℝ
  saturation : ℝ
  pivot : ℝ
  ev : ℝ → ℝ
  protection : ℝ

structure ValidGrade (g : Grade) : Prop where
  enter : g.enter.det ≠ 0
  leave : g.leave.det ≠ 0
  fl : 0 < g.fl
  aw : 0 < g.aw
  gamma : 0 < g.gamma
  warp : CertifiedSpline g.warp g.revolution
  density : ∀ h, 0 < g.density h
  tone : CertifiedSpline g.tone (Set.Ici 0)
  tone_zero : g.tone 0 = 0
  initial : 0 < g.initial
  lift : g.lift ∈ Set.Icc 0 1
  contrast : 0 < g.contrast
  saturation : 0 < g.saturation
  region : ∀ t, |g.region t| ≤ 2
  weight : ∀ t, g.weight t ∈ Set.Icc 0 1

def openStages (g : Grade) : List Stage :=
  [matStage g.enter, exact (chartEnter g.fl g.aw g.gamma), polar g.sourceHue,
   warpStage g.revolution g.warp g.density,
   exact (tonePixel g.tone g.initial),
   regionalStage g.region g.weight,
   back (polar g.warpedHue), liftStage (blackRatio g.lift) (blackEnd g.lift), toningStage g.tint,
   polar g.finalHue, satStage g.contrast g.saturation g.pivot,
   exact (latePixel g.ev g.protection),
   back (polar g.finalHue), exact (chartLeave g.fl g.aw g.gamma), matStage g.leave]

theorem grade_stages_exact {g : Grade} (h : ValidGrade g) :
    ∀ s ∈ openStages g, reversible s := by
  simp only [openStages, List.forall_mem_cons, List.not_mem_nil, false_implies,
    forall_const, and_true]
  exact ⟨matrix_exact h.enter, exact_of_left (chart_left_inverse h.fl h.aw h.gamma),
    polar_exact _, ⟨fun _ _ _ => warp_forward h.density, fun _ _ _ => warp_inverse h.warp.strict h.density⟩,
    ⟨fun _ _ _ a b => a.symm.trans b,
     fun _ _ _ a b => tone_injective h.tone.strict h.tone_zero h.initial (a.trans b.symm)⟩,
    regional_exact g.region g.weight,
    back_exact (polar_exact _), black_exact (black_bounds h.lift).1 (black_bounds h.lift).2.1 (black_bounds h.lift).2.2, toning_exact _,
    polar_exact _, saturation_exact h.contrast h.saturation _,
    exposure_exact _ _, back_exact (polar_exact _),
    exact_of_left (chart_right_inverse h.fl h.aw h.gamma), matrix_exact h.leave⟩

theorem chain_round_trip {ss : List Stage} (good : ∀ s ∈ ss, reversible s) (x y : Pixel) :
    applyStage (chain (ss.reverse.map back)) y = some x ↔
    applyStage (chain ss) x = some y := by
  rw [reverse_chain, stage_some (chain_exact good).2, stage_some (chain_exact good).1]
  rfl

theorem grade_round_trip {g : Grade} (h : ValidGrade g) (x y : Pixel) :
    applyStage (chain ((openStages g).reverse.map back)) y = some x ↔
    applyStage (chain (openStages g)) x = some y :=
  chain_round_trip (grade_stages_exact h) x y

def entry (e : Grade × Bool) : Stage :=
  let s := chain (openStages e.1)
  if e.2 then back s else s

theorem stack_round_trip (stack : List (Grade × Bool)) (h : ∀ e ∈ stack, ValidGrade e.1)
    (x y : Pixel) :
    applyStage (chain ((stack.map entry).reverse.map back)) y = some x ↔
    applyStage (chain (stack.map entry)) x = some y := by
  apply chain_round_trip
  intro s hs
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hs
  have good := chain_exact (grade_stages_exact (h e he))
  unfold entry
  dsimp only
  split
  · exact back_exact good
  · exact good

theorem chain_unreachable (ss : List Stage) (y : Pixel) :
    applyStage (chain (ss.reverse.map back)) y = none ↔ ¬ ∃ x, chain ss x y := by
  rw [reverse_chain, stage_unreachable]

end
end PerceptualGrade
