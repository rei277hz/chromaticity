# Compositor slider display timing

This benchmark measures the installed Compositor Grade through the live Viewer
image displayed in Blender's Image Editor. It shares the Shader benchmark's
Exposure and Tone Fit widgets, source colors, Tone anchors, native slider
recipes and latency definitions. The Compositor evaluates a 438 × 841 image.
The Shader fixture shades a plane in a viewport.

## Run and compare

Use a fresh output directory and an idle worker.

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:compositor_display_timing -- --output-dir /tmp/pg-compositor-display
```

Five fresh Blender processes each drag both controls for three seconds,
then repeat with observation disabled. Requested input spacing is 50 ms
and external X11 capture spacing is 5 ms. The report retains actual
intervals and accepted values. This benchmark measures drags only.

A shorter native integration check exercises the same calibration.

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:compositor_display_native
```

## Measurement contract

The main clock starts on entry to the actual Grade property callback and ends
when an external capture first contains all four independently calculated
graded swatches. Event injection to capture is also reported. The source is a
full-size floating-point image of four broad vertical stripes feeding the
installed Grade into a live Viewer, with the GPU Compositor and AUTO precision.
The display uses Standard/sRGB, with fixed view settings and no dithering.

Inputs use Blender's native simulated events on the production sidebar. A held
slider alternates two calibrated endpoints and ends on a third distinct value.
The next motion waits only for acceptance, allowing updates to supersede each
other. Missed deadlines skip catch-up bursts. Calibration and independent
reference calculations happen outside measured intervals.

Only observed palette transitions count as displayed updates. Every accepted
callback remains in the report, including superseded values. The final value
must receive a matching capture after release. Compositor evaluation receipts
tie matching pixels to settings evaluated after the acceptance; canceled
evaluations cannot supply a completion witness. The benchmark observes native
refresh, without issuing renders or manually publishing replacement previews.

Reports include accepted and displayed updates per second, displayed/superseded
fractions, p50/p95 latency, gaps between displayed updates, release-to-final
settling, and observer-on/off input and Image Editor draw cadence. The displayed
rate uses the active drag interval up to release; the displayed fraction also
includes final observations after release. Capture completion includes sampling
delay and X11 readback and does not establish physical monitor scanout.

## Compare with an earlier run

Save the reviewed `report.json`, `report.md`, capture traces and logs as run
artifacts. Add `--baseline /path/to/prior/report.json` to the benchmark
arguments to compare with a valid Compositor run. Use the same environment,
image dimensions, device, precision, display geometry and measurement code.
The comparator rejects cross-context and incompatible reports.

Timing warnings require changes beyond session variation and capture
uncertainty. The native fixture has previously failed to calibrate the slider
endpoints. Check calibration and the final target before interpreting timings.
Invalid pixel evidence or a missing final target fails the measurement and
preserves partial evidence.
