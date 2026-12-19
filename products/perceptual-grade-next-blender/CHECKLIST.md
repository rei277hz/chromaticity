# Output Gizmo implementation checklist

Read [GOAL.md](GOAL.md) for the confirmed design. Paths here are relative to
`products/perceptual-grade-next-blender/` unless stated otherwise. Run commands
from the repository root.

## Current working copy

- [x] Work remains uncommitted on local Sapling `main`, parent `b06fef2929dd`.
  The working copy also contains the earlier compression port, Warp Bend
  removal and handbook changes. Preserve these changes.
- [x] Buck includes `src/features/vectorscope/output_geometry.py` in the
  extension ZIP. **This source file is still untracked** and needs to be
  included if a commit is requested later.
- [x] That module implements native secondary rays, shortened outer segments,
  offset ticks, hit testing, projected drag values and logarithmic Roll-off.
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
  The gesture path accepts one field from `OUTPUT_LIMITS`, selects the Grade
  or Stack owner, and suppresses duplicate Stack refreshes during writes.
  Installed tests in `runner.py` and `animation_runner.py` cover the tuple,
  shared ownership, empty Stack, changed active entry, cancellation and bounds.

## Interaction and verification

- [x] `tests/runtime/test_gizmo_geometry.py` derives native white and CMY
  secondaries independently from the RGB-to-XYZ matrices in all three spaces.
  It checks border coincidence at 1, shortened tracks, projected drags,
  perpendicular motion, bounds and logarithmic Roll-off at default, minimum,
  enlarged and high-DPI sizes.
- [x] Rounded center hits cover defaults, coincident ticks, zero thresholds,
  mixed thresholds and maximum limits. The white ring scales with the ticks.
  Neighboring thresholds separate along their normals and overlapping strokes
  favor the closest center. Tests also cover read-only values, highlights,
  disabled controls and clearance from the chart and buttons.
- [x] `tests/installed/vectorscope_drag_checks.py` presses the visible tick
  centers and the logarithmically positioned Roll-off thumb.
- [x] `tests/installed/vectorscope_runner.py` drives all seven controls through
  Blender pointer events, including an empty Stack. It verifies isolated
  edits, sidebar synchronization, disabled controls, R with continued motion,
  Escape and right-click, including restoration of unset properties. Changes
  to limiting, working space, frame, stage or selection cancel the drag.
  Affected Only shows soft compression, the original color during bypass
  and hard clipping after reset. Stack edits and inspection changes mark
  the trace as updating until the replacement is ready.
- [x] The native Blender test verifies press-frame Auto Key, undo, redo and
  the open Output page with fresh node wrappers. Reviewed GPU framebuffer
  views at 560 × 500 and 280 × 232. The title and working-space label no
  longer overlap. The shared header fits the full wordmark at default size.
  Ticks draw above all guides and connectors.
  `tests/installed/test_vectorscope_native.py` requires the new results.
- [x] Updated `docs/GIZMO_DESIGN.md`, `README.md` and both handbook color
  guides in English and Simplified Chinese. They explain the guide ratios,
  shorter exterior tracks, tick separation, readouts, logarithmic slider,
  reset, cancellation and inspection.
- [x] Checked the final package, test and policy results, formatting and `sl status`.

## Validation record and commands

The final run passed **17 targets** with no failures or skips. The log is
`/tmp/pg-output-gizmo-header.log`. Coverage includes 136 vectorscope tests,
native Blender interaction, installed and LTS coverage, localization and
all four Shader and Compositor template parity checks. The formatting check
and all 11 policy proof targets passed. Handbook edits are outside the
next-Blender validation scope.

The extension ZIP was built at
`buck-out/v2/art/root/a8ac7ec86a6bee54/products/perceptual-grade-next-blender/__extension__/output/perceptual_grade.zip`.

Read root `AGENTS.md`. Use only Buck2 remote execution for build, tests and
proofs. Keep validation scoped to next-Blender. The fixed formatter runner
is the sole exception. Do not run Python tests, Blender, scripts or other
validators directly.

```sh
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-next-blender/tests:{vectorscope,installed,installed_lts,installed_animation,installed_animation_lts,localization,architecture,policy_gesture,policy_coverage,package} \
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
Do not validate legacy Blender, core or unrelated products.
