# Output Gizmo implementation checklist

Read [GOAL.md](GOAL.md) for the confirmed design. Paths here are relative to
`products/perceptual-grade-next-blender/` unless stated otherwise. Run commands
from the repository root.

## Output and ownership

- [x] Decode to signed RGB and apply the A02_1000 quadratic shoulders once
  at the consuming node. Grade parameters and Stack lookup data stay open.
- [x] Store the switch, three Thresholds and Shared Limit on each node.
  Reconcile private inputs on publication, file load and render preflight.
  Track Output in bake and capture dependencies.
- [x] Include `src/features/vectorscope/output_geometry.py` in the extension.
- [x] That module implements native secondary rays, shortened outer segments,
  offset ticks, hit testing, projected drag values and a linear Shared Limit slider.
  `guides(rect, space, settings, scale)` returns C, M, Y in order. Each Guide
  has origin, boundary, end, threshold and limit. Each Tick has field, anchor,
  center, start and end. Use center for simulated presses and anchor for
  ratio assertions. `control_at` and `drag_value` are the input helpers.
- [x] In the same directory, `geometry.py` lays out the panel and permanent
  right column. `display.py` draws the guides, handles, readouts and slider.
  `interaction.py` and `ui.py` handle hover, dragging, reset and stale
  gestures. English and Simplified Chinese column headers are in `src/locales`.
- [x] `src/features/grade/host.py` now returns
  `(working_space, OutputSettings, inspecting)` from `_scope_output_settings`.
  The gesture path accepts one field from `OUTPUT_LIMITS`, selects the consuming
  node and updates its reader without requesting a new Grade or LUT.
  Installed tests in `runner.py` and `animation_runner.py` cover the tuple,
  shared-reader isolation, empty Stack, changed active entry, cancellation and bounds.

## Interaction and verification

- [x] `tests/runtime/test_gizmo_geometry.py` derives native white and CMY
  secondaries independently from the RGB-to-XYZ matrices in all three spaces.
  It checks border coincidence at 1, shortened tracks, projected drags,
  perpendicular motion, bounds and the linear Shared Limit slider across
  default, minimum, enlarged and high-DPI sizes.
- [x] Rounded center hits cover defaults, coincident ticks, zero thresholds,
  mixed thresholds and maximum Shared Limit. The white ring scales with the ticks.
  Neighboring thresholds separate along their normals and overlapping strokes
  favor the closest center. Tests also cover read-only values, highlights,
  disabled controls and clearance from the chart and buttons.
- [x] `tests/installed/vectorscope_drag_checks.py` presses the visible tick
  centers and the Shared Limit thumb.
- [x] `tests/installed/vectorscope_runner.py` drives all six ticks and the
  slider through Blender pointer events. It verifies that each outer tick
  edits the same limit and tests the slider on an empty Stack. It checks
  isolated edits, sidebar synchronization, disabled controls, **R** with continued motion,
  Escape and right-click, including restoration of unset properties. Changes
  to limiting, working space, frame, stage or selection cancel the drag.
  Affected Only shows soft compression, the original color during bypass
  and hard clipping after reset. Stack edits and inspection changes mark
  the trace as updating until the replacement is ready.
- [x] The native Blender test verifies static Output with Auto Key enabled, undo, redo and
  the open Output page with fresh node wrappers.
- [x] [Gizmo design](docs/GIZMO_DESIGN.md#output-chromaticity-diagram)
  explains the guide ratios, shorter exterior tracks, tick separation,
  readouts, shared slider, reset, cancellation and inspection.

## Verification commands

Read root `AGENTS.md`. Use only Buck2 remote execution for build, tests and
proofs. Keep validation scoped to next-Blender. The fixed formatter runner
is the sole exception. Do not run Python tests, Blender, scripts or other
validators directly.

```sh
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-next-blender/tests:{output,preparation,stack_cpu,stack_gpu,vectorscope,installed,installed_lts,installed_animation,installed_animation_lts,localization,architecture,policy_gesture,policy_coverage,package} \
  //products/perceptual-grade-next-blender/tests:{vectorscope_native,localization_installed,localization_installed_lts} \
  //products/perceptual-grade-next-blender/tests:template_parity_{shader,compositor}_{grade,stack}
buck2 run //tools/ci:format --
buck2 build --remote-only --show-output \
  '//products/perceptual-grade-next-blender:extension[zip]' \
  //products/perceptual-grade-next-blender:verify_policies
sl status
```

Use Bash for brace expansion. If formatting needs changes, use the approved
`buck2 run //tools/ci:format -- --fix` runner and rerun the affected checks.
Keep all validation scoped to this extension.
