# Shader slider display timing

For visible changes **inside the Gizmo plots** during native Shading drags,
see [Gizmo plot delivery](gizmo-drag.md). That report follows the cached CPU
analysis through the scheduler, draw callbacks and X11 screen samples.

The benchmark measures the installed Shader Grade in Blender's rendered Eevee
viewport on the pinned Linux Xvfb/Mesa llvmpipe fixture. Exposure and Input Midtones EV
exercise the Linear and Tone update paths. llvmpipe executes GPU work on the CPU.

## Historical drag sample before signed JMh

One three-second drag per control on the Blender 5.3.1 llvmpipe worker
produced these acceptance-to-capture times. Both final palettes matched
the independent lut-fit evaluation. This single session exercises the
measurement path. Use the full five-session profile for comparisons.

| Control | Displayed / accepted | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Exposure | 16 / 16 | 217.0 | 376.4 |
| Input Midtones EV | 16 / 16 | 222.7 | 315.8 |

To repeat the short profile, add `-c shader_display_timing.sessions=1 -c shader_display_timing.samples=2`
to the build command.

## Run and compare

Use an idle worker and a fresh output directory.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:shader_display_timing_report --out /tmp/pg-shader-display
```

Each of five fresh Blender processes performs 100
isolated edits per control and a three-second drag per control. The requested
drag input interval is 50 ms. The requested capture interval is 5 ms. The report
preserves actual injection times, capture intervals, raw settings, and logs.
It also runs a two-second plot-pressure drag for each control with a Grade-only
fixture and a Grade plus dependent Stack fixture. Those runs submit a synthetic
foreground plot task every 2 ms under a stable key. They measure scheduler
admission and request replacement. The fixture excludes vectorscope calculations
and Gizmo input. The report separates Grade parameter publication from first matching
viewport pixels. The scheduler's 100 ms preview service turn is not a 100 ms
publication or display guarantee.

A shorter native integration check exercises the same calibration.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:shader_display_native
```

## What the clock measures

The primary clock starts when the actual sidebar widget's new RNA value reaches
the Grade callback and ends when an external X11 capture first contains the
matching graded swatch palette. Event-injection-to-capture time is reported
separately. Input comes through Blender's native simulated events. Timer delays
are recorded and skipped input deadlines do not produce catch-up bursts. One
native motion must be accepted before injecting the next. The achieved rate can
therefore fall below the requested 20 Hz when Blender's event loop is busy.

The fixture uses fixed emission swatches, display settings, viewport size, and
sampling. The lut-fit previous model evaluator supplies expected display colors
outside measured intervals. Calibration verifies that the mouse recipes actually change
the intended controls and produce distinguishable palettes. A match requires
all four swatches. Stale or ambiguous colors do not complete an edit.

Pixels identify settings values. Consecutive isolated edits must have distinct
palettes, and observations must follow value acceptance. The benchmark waits for
each isolated target's matching capture before advancing. During a drag it
retains every accepted callback, including values superseded before display,
and observes the final value after release. The fixed workload alternates two
calibrated endpoints. Only an observed palette transition counts as another
displayed update. A separate final endpoint makes final progress distinguishable.

Each X11 capture has start and completion timestamps. Completion gives an upper
observed latency that includes readback and sampling delay. The report retains
capture duration, achieved cadence, and observer-on/off activity checks. Window
pixels establish neither physical monitor scanout nor one displayed frame per
texture upload. Initialization and warmup are excluded from steady edit timings.
The capture-disabled repeat also disables acceptance snapshots, while retaining
the draw counter. Its cadence comparison estimates observation cost, with actual
input and draw counts reported for each repeat.

## Compare with an earlier run

Read `report.md` for isolated and drag p50/p95 and final settling.
The individual sessions and samples are in `report.json`. Session aggregates
are medians of session statistics, with nearest-rank p95. Supersession and gaps
between displayed updates describe drag responsiveness alongside latency.

Comparisons require matching CPU/affinity, OS, Blender/GPU/driver identities,
and workload settings. Measurement code hashes are part of the profile. Changing
the benchmark requires a new baseline. The extension hash identifies the measured
subject and may differ between candidate and baseline. An environment mismatch is
reported as incomparable. Timing increases warn only when they exceed baseline
session variation and recorded capture uncertainty. Every signed change remains
available for review. These warnings are descriptive, without a statistical
confidence claim. Invalid pixel evidence or missing isolated/final targets fails
the measurement, preserving its partial report and logs.

Save the reviewed JSON, Markdown, session logs and capture traces as run
artifacts. Supply a compatible prior report through
`-c shader_display_timing.baseline=//path/to/package:report_json`, where the
target provides the reviewed JSON to the remote worker. Check calibration and
the final targets before interpreting timings.
