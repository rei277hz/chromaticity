# Gizmo plot delivery during Shading drags

Use this benchmark to answer two different questions.

* **Cadence** measures how often the plotted data changes on screen while the pointer moves.
* **Latency** measures how old the producing edit is by the time the new plot appears. An earlier edit can still produce a useful update while Blender is processing newer input.

Run the four sessions and aggregate their traces with a fresh run ID.

```sh
buck2 build --remote-only --show-output \
  //products/perceptual-grade-blender/tools/reports:gizmo_drag_timing \
  -c "gizmo_drag_timing.run_id=$(date -u +%s%N)"
```

The default profile uses three six-second gestures per control. The first and third collect detailed observations. The middle run omits the additional scheduler, worker and drawing probes to expose large measurement effects. The order is fixed, so first-use stalls can affect the comparison. Use `-c gizmo_drag_timing.profile=smoke` for one two-second instrumented gesture per control. Reusing a run ID can return cached observations.

The target writes `report.md` and `report.json`. Each session also has a separate target such as `gizmo_drag_grade_material[json]`. Changes to the report renderer can reuse those sessions. All observers live in the benchmark process. The extension ZIP contains no extra instrumentation.

## Workload

Blender runs under Xvfb with Mesa software rendering. Each session uses the installed extension, the Appearance timing scene and a pinned Shader Editor. The viewport uses either Solid or Material Preview. The Grade is edited both alone and with another object using a Stack that references it. Compare viewport modes within a scene after checking the source hashes. Adding the second object can change the sampled image.

| Page | Native gesture | Observed result |
| --- | --- | --- |
| Linear | Move the white point | Vectorscope |
| Tone | Move Input Midtones EV horizontally | Appearance Distribution and lightness histogram, counted separately |
| Warp | Move the Red corner radially | Full saturation disk |
| Warp | Drag the Midtones Toning ring | Held Midtones slice |
| Output | Move Compression Strength | Chromaticity distribution |

The driver presses the actual control, checks the selected gesture, and waits for the current held plot. It requests pointer moves at 60 Hz using elapsed time. When Blender is busy, it skips expired input slots. The trace records intended and submitted times, actual pointer callbacks, accepted setting changes and release. The measured rate of accepted edits can be much lower than 60 Hz. The benchmark does not force extra redraws during native motion.

Material Preview also repeats the earlier Input Midtones EV test using direct RNA assignments. The driver registers after the editor refresh timer. Two warmups precede ten isolated edits in the full profile or two in smoke. A separate 48-edit stream uses a 20 ms minimum interval. These workloads help explain the old edit-to-trace numbers. They have no X11 FPS estimate.

## What counts as an update

The benchmark fingerprints the immutable data passed to each trace draw and the Tone histogram bins. A change from A to B and back to A gives two changed draws. Repainting A, publishing equivalent data under another generation, switching between the full Warp disk and the held slice, or moving a control without changing its plot gives none.

An independent X11 sampler records 48 fixed 5 × 5 RGB averages per plot, sleeping 5 ms between captures. The JSON includes each capture interval and the actual RGB palettes indexed by digest. The selected regions avoid moving handles and curves. A screen observation counts only when a changed palette follows one unambiguous completed change to the corresponding data. Changes with no matching draw and ambiguous matches are reported separately. Sampling can miss updates through rounding, occlusion or changes outside those regions. A sampled change is evidence of a displayed difference, with no threshold for human perception.

FPS uses the whole interval from the first move to the release callback. The JSON also gives the rate over the requested interval, excluding delayed release. Gap percentiles use successive observations within a trial. The maximum stall includes the wait for the first change and the final gap before release. Settle time ends at the first current draw of the released demand, with the full Warp disk restored. It does not include display scanout.

## Reading the latency breakdown

* Input and derived Appearance generations belong to different sequences. Each measured path follows the input ticket that produced the result through submission, worker entry and exit, the ready poll, publication, drawing and, when observed, the X11 sample. The trace preserves the newer demand separately. A retained or updating result contributes to cadence but never counts as current.
* The isolated interval ends when the matching Appearance trace returns. Native draw latency ends at the end of the whole Gizmo overlay. Native screen latency uses the end of the first qualifying X11 capture and includes sampling delay. Only matched paths enter that mean. The report keeps skipped paths, cached publications and per-trial distributions in JSON.
* Scheduler wait begins at worker exit. The report splits it into time until the next scheduler call, elapsed time across intervening turns, and dispatch inside the polling turn. Time spent in a competing task is part of the intervening interval. The rest can include Blender's event loop, rendering and further input. Adding worker, editor and viewport spans together would double-count overlapping work.
* The numerical breakdown uses original worker timestamps. The cost of a repeated function is summed per job that calls it. Warp produces five regional traces and one full disk. Shader viewport FPS, Grade parameter preparations per second and timer callback frequency each measure different events.

A session fails if it loses its warmed source, cannot finish a gesture, or ends with settings that differ from the authored Grade. There is no machine-specific pass threshold for FPS.

## Measured baseline

The full run on Blender 5.3.1, AMD EPYC 7763 and Mesa llvmpipe (LLVM 19.1.7) used extension SHA-256 `1a2ae6a7b688f1290b1e6d859a435f30f2ac6137c3c373637385c437fb41531d`. This is one run of four independent Blender processes with 60 drags in total. Each used a warmed 156 × 512 input. The source digest matched across viewport modes within each scene and differed across scenes. These comparisons cannot isolate the incremental cost of a Stack.

Median confirmed changes per second over three trials per cell were as follows.

| Plot and gesture | Grade Material | Grade Solid | Stack Material | Stack Solid |
| --- | ---: | ---: | ---: | ---: |
| Linear white point | 1.43 | 2.10 | 1.61 | 2.12 |
| Tone distribution | 1.44 | 2.10 | 1.59 | 2.13 |
| Tone histogram | 1.44 | 1.95 | 1.30 | 2.13 |
| Warp Red | 1.45 | 2.12 | 1.62 | 2.14 |
| Warp Midtones ring | 1.45 | 2.11 | 1.63 | 2.43 |
| Output strength | 2.73 | 5.05 | 2.59 | 5.54 |

The sampler confirmed 952 of 970 changed plot draws, counting the two Tone plots separately. It saw two ambiguous changes, both histograms, and zero unmatched changes. All 27 Grade Material Appearance changes were confirmed. The UI still had newer input pending at each of those 27 draws. The median release-to-current draw took 547 ms. The two detailed runs averaged 1.44 confirmed changes per second and the lighter run delivered 1.43.

### Where the delay came from

These **mean** timings for Grade alone in Material Preview follow a single producing edit. The isolated workload uses 10 edits. The drag column covers 18 matched Appearance draws during the two instrumented gestures.

| Interval in ms | Isolated assignment | Native drag |
| --- | ---: | ---: |
| Edit to start of route observation | 122.54 | 12.35 |
| Route and request work | 5.85 | 6.49 |
| Request to plot task | 84.69 | 176.99 |
| Submission and executor wait | 5.03 | 5.09 |
| Worker execution | 48.00 | 34.76 |
| Worker exit to ready poll | 227.92 | 280.41 |
| Poll to Appearance publication | 0.28 | 0.27 |
| Publication to start of overlay draw | 91.30 | 101.66 |
| Draw through Appearance trace | 3.73 | 3.74 |
| **Edit to trace** | **589.36** | **621.76** |

The native overlay finished another 10.92 ms later. The first changed X11 sample arrived a further 17.62 ms later on average, or **650.30 ms from accepted edit**. Including the simulated event queue and pointer handling gave 760.92 ms from submitting the move. The isolated driver issues RNA assignments after the Gizmo timer. A pointer event usually reaches the extension before the refresh. This changes which side of request creation contains a long wait.

In the separate 48-assignment stream, each Material scene submitted 13 jobs. Twelve first draws showed retained data followed by one current draw. Final edit to current trace took 613 ms for Grade and 545 ms with a dependent Stack. None of the workloads recaptured input.

### What to test first

1. **Service an already finished job on the next main-thread opportunity.** In all 20 isolated edits and all 36 matched native Tone paths across the two Material sessions, a plot was eligible at the next scheduler call after worker exit. The scheduler owed preview a turn and selected it. In Grade Material drags the first call arrived after 80.49 ms. Another 199.73 ms elapsed before the polling turn, including only 12.45 ms inside the preview task. [The scheduler policy](../../src/policy/scheduler.py) alternates service through `_choose` and `_served`. [WorkScheduler.advance](../../src/runtime/scheduler.py) advances one task phase. Evaluate a bounded, policy-authorized completion step alongside preview, preserving fairness, cancellation and the existing receipt checks. Reassigning preview's slot to the plot could hurt viewport cadence.
2. **Reduce the number of turns between request, dispatch and replacement.** [Editor refresh](../../src/features/vectorscope/ui.py) and [the scheduler timer](../../src/application.py) ran roughly every 161 ms in Grade Material Tone drags. The scheduler requested about 8 ms. The first subsequent scheduler turn started each measured Tone task, so most of the 177 ms queue delay came before the scheduler had an opportunity to act. [The scheduled plot path](../../src/features/vectorscope/runtime.py) returns after polling, even with queued demand. Evaluate coordinated admission of the latest cached work when a slot becomes free. Measure both plot and viewport delivery. The measurements give elapsed waits, with no guarantee that changing the timer interval will reclaim them.
3. **Target the expensive numerical work by page.** In Grade Material, [Warp analysis](../../src/features/vectorscope/warp_scope.py) built six rasters even when only one was visible. Across the Red gesture, [Gaussian spreading and RGBA generation](../../src/features/vectorscope/analysis.py) averaged 29.15 and 15.29 ms per job. Investigate computing the requested slice and preserving immediate slice changes. Linear white-target selection averaged 16.87 ms. Tone distribution itself averaged 10.18 ms and the texture constructor took 0.29 ms. Accelerating the latter has little effect on this trace.

The 280.41 ms native Tone poll wait includes 60.07 ms inside Node Editor draw markers and 30.44 ms inside 3D viewport markers. Another 159.43 ms fell outside all host spans. The trace establishes why an extra scheduler turn occurred but cannot identify the native work in those unobserved intervals.

Output behaves differently. No preview task intervened on its matched Material paths. The first X11 change in the first gesture took 2.56 and 2.61 seconds in the Material scenes, compared with 0.46–0.55 seconds on subsequent gestures. The longest gaps between scheduler calls exceeded one second. The trace does not establish a shader compilation cause. Keep first-use latency separate from steady delivery when comparing future changes.
