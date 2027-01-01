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

To isolate the cost of the second Shader Editor, repeat the command with a fresh run ID and `-c gizmo_drag_timing.other_editor=text`. This replaces just that area with a blank Text Editor inside the benchmark. The default is `node`. Compare the recorded editor and viewport dimensions, source digests and capture dimensions before comparing rates.

The viewport table splits each complete PRE_VIEW to POST_PIXEL interval at POST_VIEW. It reports the gap from the last dependency graph update only when no new edit or graph update intervened. Shader compilation samples at the viewport markers and reasons returned by the publication gate are separate observations. A long draw can occur between negative samples. These measurements do not identify GPU execution time.

## Workload

Blender runs under Xvfb with Mesa software rendering. Each session uses the installed extension, the Appearance timing scene and a pinned Shader Editor. The viewport uses either Solid or Material Preview. The Grade is edited both alone and with another object using a Stack that references it. Compare viewport modes within a scene after checking the source hashes. Adding the second object can change the sampled image.

| Page | Native gesture | Observed result |
| --- | --- | --- |
| Linear | Move the white point | Vectorscope |
| Tone | Move Input Midtones EV horizontally | Appearance Distribution and lightness histogram, counted separately |
| Warp | Move the Red corner radially | Full saturation disk |
| Warp | Drag the Midtones Toning ring | Held Midtones slice |
| Output | Move Compression Reach | Chromaticity distribution |

Historical rows labeled “Output strength” used the earlier shoulder. PG 0.1.4 uses Compression Reach at Protection 0.45 for this gesture.

The driver presses the actual control, checks the selected gesture, and waits for the current held plot. It requests pointer moves at 60 Hz using elapsed time. When Blender is busy, it skips expired input slots. The trace records intended and submitted times, actual pointer callbacks, accepted setting changes and release. The measured rate of accepted edits can be much lower than 60 Hz. The benchmark does not force extra redraws during native motion.

Material Preview also repeats the earlier Input Midtones EV test using direct RNA assignments. The driver registers after the editor refresh timer. Two warmups precede ten isolated edits in the full profile or two in smoke. A separate 48-edit stream uses a 20 ms minimum interval. These workloads help explain the old edit-to-trace numbers. They have no X11 FPS estimate.

## What counts as an update

The benchmark fingerprints the immutable data passed to each trace draw and the Tone histogram bins. A change from A to B and back to A gives two changed draws. Repainting A, publishing equivalent data under another generation, switching between the full Warp disk and the held slice, or moving a control without changing its plot gives none.

An independent X11 sampler records 48 fixed 5 × 5 RGB averages per plot, sleeping 5 ms between captures. The JSON includes each capture interval and the actual RGB palettes indexed by digest. The selected regions avoid moving handles and curves. A screen observation counts only when a changed palette follows one unambiguous completed change to the corresponding data. Changes with no matching draw and ambiguous matches are reported separately. Sampling can miss updates through rounding, occlusion or changes outside those regions. A sampled change is evidence of a displayed difference, with no threshold for human perception.

FPS uses the whole interval from the first move to the release callback. The JSON also gives the rate over the requested interval, excluding delayed release. Gap percentiles use successive observations within a trial. The maximum stall includes the wait for the first change and the final gap before release. Settle time ends at the first current draw of the released demand, with the full Warp disk restored. It does not include display scanout.

## Reading the latency breakdown

* Input and derived Appearance generations belong to different sequences. Each measured path follows the input ticket that produced the result through submission, worker entry and exit, the first draw and, when observed, the X11 sample. The trace preserves the newer demand separately. A preview, retained or updating result contributes to cadence but never counts as current.
* A native drag can show a completed analysis before the scheduler polls it. Both Tone plots use the worker's input ticket. Early paths measure worker exit to that draw directly. The report records the later poll and publication separately, even when the same data appears again. A result first drawn after publication retains the original breakdown through collection and redraw. The direct RNA workload always measures published results.
* The isolated interval ends when the matching Appearance trace returns. Native draw latency ends at the end of the whole Gizmo overlay. Native screen latency uses the end of the first qualifying X11 capture and includes sampling delay. Only matched paths enter that mean. The report keeps skipped paths, cached publications and per-trial distributions in JSON.
* The submissions table also includes jobs with no visible result. A refresh start happens in the editor callback. An overtaken job already had a newer accepted edit when the host submitted it. Queue time starts at the producing request, and edit age starts at its accepted pointer edit. Worker utilization counts only execution inside the measured drag window, including partial jobs at either end.
* Scheduler wait begins at worker exit. The report splits it into time until the next scheduler call, elapsed time across intervening turns, and dispatch inside the polling turn. A paired poll occurs in the same callback as a viewport preview or an Output retry. Its dispatch interval includes any host work in that callback after worker exit. A worker finishing mid-preview can therefore have zero wait until the polling turn. The separate plot check timing includes unsuccessful checks. Only an actual ready poll joined to a displayed result counts as paired.
* Time spent in a competing task on an earlier turn is part of the intervening interval. The rest can include Blender's event loop, rendering and further input. Adding worker, editor and viewport spans together would double-count overlapping work.
* The numerical breakdown uses original worker timestamps. The cost of a repeated function is summed per job that calls it. Warp bins five regions. The `warp_rasters` counts show how many traces each job actually smoothed and encoded. Shader viewport FPS, Grade parameter preparations per second and timer callback frequency each measure different events.
* The next-draw count tests whether the first overlay starting after submission shows the job's result. A submission is eligible only if that overlay starts before release with the same demand and no intervening accepted edit. This measures delivery to the overlay. The separate X11 count requires a visible change.
* Detailed traces record the editor's cached dispatch offers, selected task keys, resource reservations and the phase of any retiring Stack writer. A turn that polls a writer and runs independent work lists the poll under `retirement` and the ordinary task under `selected`. Draws in other node editors have their own `other_editor` spans.

A session fails if it loses its warmed source, cannot finish a gesture, or ends with settings that differ from the authored Grade. Every plot marked current must have a full result matching the demand's source, capture and analysis. The report records both the initial result and the initial demand because Blender can reissue an equivalent request before the drag. There is no machine-specific pass threshold for FPS.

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

### Findings from the original scheduler

1. **Finished jobs waited through a preview turn.** In all 20 isolated edits and all 36 matched native Tone paths across the two Material sessions, a plot was eligible at the next scheduler call after worker exit. The scheduler owed preview a turn and selected it. In Grade Material drags the first call arrived after 80.49 ms. Another 199.73 ms elapsed before the polling turn, including only 12.45 ms inside the preview task. This was the first optimization target.
2. **Reduce the number of turns between request, dispatch and replacement.** [Editor refresh](../../src/features/vectorscope/ui.py) and [the scheduler timer](../../src/application.py) ran roughly every 161 ms in Grade Material Tone drags. The scheduler requested about 8 ms. The first subsequent scheduler turn started each measured Tone task, so most of the 177 ms queue delay came before the scheduler had an opportunity to act. [The scheduled plot path](../../src/features/vectorscope/runtime.py) returns after polling, even with queued demand. Evaluate coordinated admission of the latest cached work when a slot becomes free. Measure both plot and viewport delivery. The measurements give elapsed waits, with no guarantee that changing the timer interval will reclaim them.
3. **Target the expensive numerical work by page.** In Grade Material, [Warp analysis](../../src/features/vectorscope/warp_scope.py) built six rasters even when only one was visible. Across the Red gesture, [Gaussian spreading and RGBA generation](../../src/features/vectorscope/analysis.py) averaged 29.15 and 15.29 ms per job. Investigate computing the requested slice and preserving immediate slice changes. Linear white-target selection averaged 16.87 ms. Tone distribution itself averaged 10.18 ms and the texture constructor took 0.29 ms. Accelerating the latter has little effect on this trace.

The 280.41 ms native Tone poll wait includes 60.07 ms inside Node Editor draw markers and 30.44 ms inside 3D viewport markers. Another 159.43 ms fell outside all host spans. The trace establishes why an extra scheduler turn occurred but cannot identify the native work in those unobserved intervals.

Output behaves differently. No preview task intervened on its matched Material paths. The first X11 change in the first gesture took 2.56 and 2.61 seconds in the Material scenes, compared with 0.46–0.55 seconds on subsequent gestures. The longest gaps between scheduler calls exceeded one second. The trace does not establish a shader compilation cause. Keep first-use latency separate from steady delivery when comparing future changes.

## Collecting completed analysis after preview

The [scheduler policy](../../src/policy/scheduler.py) now lets an ordinary preview check the exact plot submission that was runnable alongside it. The [Gizmo](../../src/features/vectorscope/runtime.py) can collect a finished cached CPU analysis during that callback. The check keeps the next ordinary turn available for dispatch. Sampling, plot resolution, numerical evaluation and timer intervals are unchanged.

For a fresh comparison, run both reports together on each revision with a different run ID.

```sh
run_id=$(date -u +%s%N)
buck2 build --remote-only --show-output \
  //products/perceptual-grade-blender/tools/reports:gizmo_drag_timing \
  //products/perceptual-grade-blender/tools/reports:white_drag_timing \
  -c "gizmo_drag_timing.run_id=$run_id" -c "white_drag_timing.run_id=$run_id"
```

Each full run used four Blender 5.3.1 processes for the plots, with the same EPYC 7763 and llvmpipe configuration as above. Input digests matched across revisions for each scene. The fresh baseline was `before-7c56bcc50e7e-1798791319897744422`, using the original extension hash above. Run `after-preview-1798792023158872875` used extension SHA-256 `61cbb895a651055c9d108d4153ff23abf3db8690d702871953adcb2207303bc2`.

### Plot results

Each cell shows before → after. FPS and release-to-current time are medians across three trials. Poll wait and accepted edit to X11 sample are means for matched paths in the two instrumented trials. Timing columns use milliseconds.

| Scene | Plot | Visible FPS | Poll wait | Edit to sample | Release to current |
| --- | --- | ---: | ---: | ---: | ---: |
| Grade Material | Tone distribution | 1.45 → 2.92 | 290 → 87 | 671 → 525 | 534 → 303 |
| Grade Material | Tone histogram | 1.45 → 2.69 | 290 → 87 | 671 → 524 | 534 → 303 |
| Grade Material | Linear white | 1.46 → 3.22 | 267 → 68 | 642 → 485 | 487 → 406 |
| Grade Material | Warp Red | 1.45 → 2.70 | 205 → 52 | 609 → 516 | 402 → 305 |
| Grade Material | Warp Midtones | 1.46 → 3.03 | 229 → 56 | 625 → 506 | 542 → 399 |
| Grade Material | Output strength | 2.54 → 2.72 | 165 → 149 | 605 → 569 | 194 → 158 |
| Grade Solid | Tone distribution | 1.96 → 4.24 | 179 → 69 | 476 → 367 | 323 → 266 |
| Grade Solid | Tone histogram | 1.96 → 3.91 | 179 → 69 | 476 → 367 | 323 → 266 |
| Grade Solid | Linear white | 2.10 → 4.39 | 163 → 49 | 457 → 334 | 256 → 216 |
| Grade Solid | Warp Red | 2.26 → 2.79 | 99 → 58 | 426 → 383 | 399 → 240 |
| Grade Solid | Warp Midtones | 2.12 → 3.41 | 120 → 43 | 451 → 364 | 390 → 213 |
| Grade Solid | Output strength | 4.69 → 5.03 | 52 → 48 | 300 → 285 | 123 → 165 |
| Stack Material | Tone distribution | 1.63 → 3.04 | 239 → 83 | 564 → 495 | 360 → 265 |
| Stack Material | Tone histogram | 1.63 → 3.04 | 239 → 83 | 564 → 495 | 360 → 265 |
| Stack Material | Linear white | 1.61 → 2.88 | 238 → 73 | 583 → 512 | 372 → 303 |
| Stack Material | Warp Red | 1.75 → 2.71 | 181 → 63 | 543 → 538 | 353 → 383 |
| Stack Material | Warp Midtones | 1.45 → 2.59 | 219 → 48 | 624 → 511 | 416 → 462 |
| Stack Material | Output strength | 2.68 → 2.54 | 154 → 165 | 579 → 617 | 168 → 213 |
| Stack Solid | Tone distribution | 2.13 → 4.21 | 166 → 55 | 457 → 339 | 421 → 275 |
| Stack Solid | Tone histogram | 2.13 → 4.21 | 166 → 55 | 457 → 337 | 421 → 275 |
| Stack Solid | Linear white | 2.10 → 4.42 | 168 → 49 | 452 → 323 | 342 → 256 |
| Stack Solid | Warp Red | 2.26 → 2.76 | 94 → 59 | 434 → 382 | 328 → 273 |
| Stack Solid | Warp Midtones | 2.30 → 3.09 | 101 → 64 | 410 → 371 | 335 → 370 |
| Stack Solid | Output strength | 5.42 → 5.57 | 46 → 44 | 270 → 269 | 122 → 128 |

All 60 gestures per run reached the released settings with no recaptures. The sampler confirmed 952 of 977 changed plot draws before and 1,505 of 1,542 after. The latter run had four ambiguous samples. Neither run had unmatched sample changes. During the Grade Material Tone drag, 53 of 54 confirmed distribution changes still showed earlier settings while a newer edit was pending.

The 40 instrumented gestures submitted 626 worker jobs before and 916 after. The trace could not match six earlier jobs to a publication before the change and nine after it. Each had a later published generation. A further five and seven jobs respectively had a publication without a matching draw. These intermediate results are excluded from latency measurements.

Counting each shared Tone job once, the instrumented drags had 292 of 553 matched paths wait through at least one extra scheduler turn before collection. This fell to zero of 837. Of those 837 paths, 546 shared a callback with preview. All 37 Grade Material Tone paths did so. The extra check there averaged 0.32 ms. In the separate isolated Grade Material workload, assignment to trace fell from 573 to 475 ms. The 48-edit stream submitted 25 jobs instead of 13 and reached a current final trace in 574 ms, down from 669 ms.

Output had no paired polls. Its Stack Material rate fell by 0.14 FPS and mean latency rose by 38 ms. Its first change in the first gesture still took 2.66 seconds. Release settling also took longer in some trials, particularly both Warp gestures with a Stack in Material Preview. The table includes these increases. Three trials cannot establish a cause for small differences between runs.

### Viewport response

The separate white-point benchmark tracked visible changes in the 3D viewport on the same 3840 × 2160 Linear Rec.2020 image. Both runs used the same CPU affinity, 16 worker threads and a 1920 × 1080 Xvfb display. The following are medians across five ten-second native drags per revision. For latency percentiles each session contributes one percentile value.

| Viewport measurement | Before | After |
| --- | ---: | ---: |
| FPS between confirmed previews | 4.40 | 4.39 |
| Confirmed updates per second over the whole drag | 3.80 | 3.80 |
| Accepted edit to preview p50 | 363 ms | 362 ms |
| Accepted edit to preview p95 | 1,013 ms | 1,055 ms |
| Release to final preview | 432 ms | 262 ms |

Typical viewport cadence and latency stayed close. The p95 increased by 42 ms and varied considerably across sessions. Three sessions per revision exceeded one second at p95. Two additional instrumented drags gave 4.66 → 4.37 FPS. Within each revision, two replay pairs applied the same recorded edits with the Gizmo open and closed. Opening the Gizmo cost 3.03 FPS before and 2.97 FPS after, measured between confirmed previews. Faster plot updates leave substantial viewport overhead to investigate.

### Bottlenecks after preview collection

For Grade Material Tone, request to dispatch still took 181 ms and publication to the next overlay rose from 99 to 163 ms. The worker took 37 ms. The next experiment should measure whether the latest observed cached request can start earlier, preserving the viewport turn and all receipt checks. A scheduler callback that starts work before the next editor observation can analyze an older edit.

Warp in Solid has a different constraint. For Grade alone, Red analysis averaged 103 ms against a 98 ms scheduler interval. Only 11 of 35 matched results shared a preview callback. Computing the visible slice first is worth investigating separately, including what happens on release when the full disk must be available.

## Starting cached analysis at editor refresh

The [editor refresh](../../src/features/vectorscope/ui.py) usually observed a new request just after the scheduler timer ran. The next timer call could be a frame away. By then the pointer had often moved again. A new refresh can offer one start after observing every editor, while the just-observed settings are still fresh. The [scheduler](../../src/runtime/scheduler.py) checks for pending Grade work and chooses among the same runnable tasks it would see on its own turn. An accepted start uses that plot's turn, preserving the next preview. The [scope](../../src/features/vectorscope/runtime.py) checks the active drag, source and exact queued ticket before using cached samples. Capture, playback and ordinary polling retain their existing paths.

The experiment keeps the same timer intervals, single analysis worker, input resolution and plot calculations. It changes no drawing callbacks. The submission counts below cover the two instrumented drags per control, including results the sampler never saw. Each Tone job supplies both plots and counts once. The baseline uses the same calculation on its recorded request, task and worker timestamps. The earlier extension started all jobs on ordinary scheduler turns.

The full runs used Blender 5.3.1 and llvmpipe on the same EPYC configuration. Baseline `735cb0c29dd1-1798796980544694618` used extension SHA-256 `e453727f706cc48603822890fa0ad8890e31c0fc49b079b83fb4b8ee1a571cd3`. Run `cached-dispatch-1798797660406003908` used `b97903e184fff94b5777e24ba15f01d53afbe827af5ecf66a6ef2f7e3047b14d`. Each scene retained the same 156 × 512 input and matching source digest across runs. All 60 gestures per run settled at the released settings without recapturing pixels.

### Submissions during motion

| Measurement across 40 instrumented gestures | Before | After |
| --- | ---: | ---: |
| Jobs submitted | 857 | 1,534 |
| Jobs started by editor refresh | 0 | 1,534 |
| Jobs with a newer edit already accepted at submission | 833 | 0 |
| Mean request to plot task | 131.56 ms | 0.60 ms |
| Mean age of the edit at submission | 149.25 ms | 17.23 ms |
| Worker utilization during motion | 21.3% | 33.8% |

Submission freshness ends at the worker handoff. New input can still arrive before the result is drawn. For Grade Material Tone, 86 of 91 confirmed distribution changes after the optimization showed a retained result while newer input was pending. All 61 matched distribution draws during the two instrumented drags used a poll shared with preview.

### Confirmed plot changes

Values show before → after. Visible FPS and release to current draw are medians across three native drags. Queue time is the mean from request to task for jobs first drawn during motion. Edit to sample is the mean from accepted edit to the first matched X11 observation. Timings use milliseconds.

| Scene | Plot | Visible FPS | Queue | Edit to sample | Release to current |
| --- | --- | ---: | ---: | ---: | ---: |
| Grade Material | Tone distribution | 3.07 → 4.79 | 167 → 0.36 | 484 → 388 | 363 → 174 |
| Grade Material | Tone histogram | 2.86 → 4.42 | 167 → 0.36 | 484 → 388 | 363 → 174 |
| Grade Material | Linear white | 3.07 → 4.93 | 172 → 0.58 | 497 → 378 | 389 → 178 |
| Grade Material | Warp Red | 2.73 → 4.36 | 154 → 0.32 | 471 → 384 | 345 → 166 |
| Grade Material | Warp Midtones | 2.78 → 4.67 | 166 → 0.32 | 505 → 382 | 439 → 176 |
| Grade Material | Output strength | 2.86 → 5.41 | 194 → 0.35 | 563 → 369 | 198 → 74 |
| Grade Solid | Tone distribution | 4.21 → 7.42 | 107 → 0.35 | 357 → 256 | 200 → 106 |
| Grade Solid | Tone histogram | 3.58 → 6.00 | 107 → 0.35 | 355 → 257 | 200 → 106 |
| Grade Solid | Linear white | 4.06 → 7.73 | 106 → 0.63 | 357 → 236 | 278 → 98 |
| Grade Solid | Warp Red | 2.77 → 4.71 | 99 → 3.76 | 395 → 270 | 278 → 174 |
| Grade Solid | Warp Midtones | 3.57 → 6.47 | 99 → 0.32 | 378 → 246 | 293 → 106 |
| Grade Solid | Output strength | 4.87 → 10.00 | 85 → 0.37 | 288 → 193 | 128 → 55 |
| Stack Material | Tone distribution | 2.89 → 4.27 | 186 → 0.38 | 545 → 408 | 305 → 178 |
| Stack Material | Tone histogram | 2.89 → 4.27 | 186 → 0.38 | 547 → 409 | 305 → 178 |
| Stack Material | Linear white | 2.94 → 4.50 | 173 → 0.63 | 507 → 412 | 384 → 185 |
| Stack Material | Warp Red | 2.73 → 4.36 | 169 → 0.34 | 504 → 377 | 397 → 178 |
| Stack Material | Warp Midtones | 2.78 → 4.71 | 168 → 0.32 | 501 → 394 | 437 → 198 |
| Stack Material | Output strength | 2.53 → 4.88 | 215 → 0.34 | 620 → 419 | 214 → 83 |
| Stack Solid | Tone distribution | 3.75 → 7.18 | 110 → 0.36 | 383 → 269 | 220 → 112 |
| Stack Solid | Tone histogram | 3.75 → 5.99 | 110 → 0.36 | 383 → 269 | 220 → 112 |
| Stack Solid | Linear white | 4.05 → 8.03 | 104 → 0.58 | 354 → 232 | 201 → 101 |
| Stack Solid | Warp Red | 2.91 → 5.06 | 102 → 2.33 | 389 → 282 | 305 → 103 |
| Stack Solid | Warp Midtones | 3.11 → 7.02 | 96 → 0.34 | 387 → 265 | 295 → 128 |
| Stack Solid | Output strength | 5.36 → 10.25 | 84 → 0.34 | 277 → 191 | 169 → 54 |

The sampler confirmed 1,467 of 1,512 changed draws before and 2,607 of 2,726 after. Ambiguous changes rose from 8 to 23. Neither run showed unmatched sample changes. Counts include the Tone histogram separately. First use of Output still stalled for over two seconds in both Material Preview scenes.

### Input and remaining waits

Grade Material Tone accepted fewer edits per second, from 6.47 to 5.11. The native driver skips missed move deadlines. Its sent rate fell from 6.74 to 5.46 per second. For matched draws the mean delay from sending a move to its callback rose from 100 to 163 ms. Counting that delay, the mean move to visible change improved from 585 to 552 ms. Linear accepted 6.63 → 5.30 edits per second, with move to visible change improving from 599 to 542 ms.

The instrumented Tone drags show why timer cadence matters. Before the change the next scheduler callback came after 110 ms on average following a plot turn and 180 ms following a preview. Afterward all 65 measured intervals followed previews and averaged 186 ms. The refresh itself took 5.89 → 6.83 ms. These timings include host scheduling and rendering between callbacks and cannot attribute the entire gap to a single task.

For matched Tone draws, worker execution took 37 → 36 ms. Waiting for the ready poll rose from 80 to 144 ms, and waiting for the overlay after publication took 149 → 158 ms. The two waits now dominate latency. In the separate direct-assignment workload, isolated edit to trace rose from 415 to 428 ms. The 48-edit stream dispatched 25 → 48 jobs and reached its final trace in 481 → 369 ms after the last edit.

### Viewport response during a white-point drag

The separate viewport benchmark used the same extension hashes as the plot runs. Both revisions used the same 3840 × 2160 Linear Rec.2020 EXR, CPU affinity, 16 threads and Xvfb display. Each cell gives the median of five ten-second native drags. Each latency percentile was calculated per session before taking the median.

| Viewport measurement | Before | After |
| --- | ---: | ---: |
| Confirmed updates per second over the whole drag | 3.90 | 6.30 |
| FPS between confirmed previews | 4.44 | 6.75 |
| Accepted settings per drag | 83 | 69 |
| Settings superseded before publication per drag | 42 | 3 |
| Accepted edit to preview p50 | 356 ms | 275 ms |
| Accepted edit to preview p95 | 1,216 ms | 301 ms |
| Release to final preview | 433 ms | 268 ms |

Fewer edits reached the Grade, but many more of those edits reached the viewport. The slowest run after the change delivered 5.80 updates per second, compared with 4.00 for the fastest baseline run. The baseline p95 varied from 363 to 1,259 ms. The corresponding range after the change was 281 to 321 ms.

Within each revision, two replay pairs applied a recorded trajectory with the Gizmo open and closed. The median whole-drag cost of opening the Gizmo was 2.95 FPS before and 1.85 FPS after. Each revision recorded its own input sequence, so the replay comparisons apply within a revision. The native drag results measure software rendering on this host. Hardware GPU timing may differ.

## Drawing completed analysis during a drag

The [overlay](../../src/features/vectorscope/ui.py) now checks for a finished cached analysis on its ordinary draw. The [policy](../../src/features/vectorscope/policy/scope.py) requires an active drag, matching editor and live settings, unchanged input pixels and the exact worker ticket. The draw borrows one complete result. Both Tone plots come from that same analysis. A small clock remains visible until publication. The plot can lead the viewport by a frame.

The scheduler still polls the worker and publishes the result. Only that publication supplies a current readout or a white-point target. When a job is still running, has failed, or belongs to a previous edit, the normal readout stays in place. This change keeps the same capture, sample resolution, math, worker count and timer intervals.

### Measurements

The baseline is the cached dispatch run above. The comparison used Blender 5.3.1 on the same EPYC 7763 and llvmpipe configuration. Both new runs used the same source code and matching input digests for each scene. The repeat used a separate Buck isolation directory. The two package manifests differ only in the hashes of the generated node template library and its JSON index. Each run comprised 60 native drags.

| Run | Extension SHA-256 |
| --- | --- |
| `early-draw-1798799646288444653` | `0ecc6bd69b7e29c17fb8388b8ae1b9c4806e2ec373e1fd8b376649fc60254f19` |
| `early-draw-repeat-1798800021599453719` | `a2f595841cfafe0608bddf8348f46d9f818c0d6fa709f553086c7a782fa58446` |

Times are mean milliseconds from the accepted edit to a matched X11 sample. FPS is the median confirmed change rate over three gestures. Arrows compare baseline with the first listed run. Early counts results first drawn before publication among the instrumented jobs drawn during motion. Overtaken counts distinct published results skipped when a fresher result was already ready to draw, across all three gestures. A skipped result might have had identical pixels. The final columns give the independent repeat.

| Scene | Plot | Edit to sample (ms) | Visible FPS | Early | Overtaken | Repeat (ms) | Repeat FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grade Material | Tone distribution | 388 → 192 | 4.79 → 5.10 | 65/65 | 0 | 193 | 4.81 |
| Grade Material | Tone histogram | 388 → 192 | 4.42 → 4.81 | 65/65 | 0 | 190 | 4.36 |
| Grade Material | Linear white | 378 → 186 | 4.93 → 5.08 | 66/66 | 0 | 204 | 4.78 |
| Grade Material | Warp Red | 384 → 187 | 4.36 → 4.91 | 62/62 | 4 | 196 | 4.59 |
| Grade Material | Warp Midtones | 382 → 196 | 4.67 → 4.85 | 63/63 | 2 | 205 | 4.56 |
| Grade Material | Output strength | 369 → 191 | 5.41 → 5.73 | 61/61 | 0 | 201 | 5.45 |
| Grade Solid | Tone distribution | 256 → 135 | 7.42 → 7.27 | 94/94 | 0 | 122 | 7.83 |
| Grade Solid | Tone histogram | 257 → 136 | 6.00 → 6.60 | 94/94 | 0 | 123 | 7.02 |
| Grade Solid | Linear white | 236 → 124 | 7.73 → 8.04 | 98/98 | 0 | 117 | 8.03 |
| Grade Solid | Warp Red | 270 → 222 | 4.71 → 4.07 | 25/55 | 12 | 257 | 4.41 |
| Grade Solid | Warp Midtones | 246 → 157 | 6.47 → 5.90 | 56/74 | 28 | 203 | 4.87 |
| Grade Solid | Output strength | 193 → 104 | 10.00 → 9.62 | 120/120 | 3 | 100 | 10.15 |
| Stack Material | Tone distribution | 408 → 204 | 4.27 → 4.55 | 59/59 | 0 | 195 | 4.77 |
| Stack Material | Tone histogram | 409 → 201 | 4.27 → 4.46 | 59/59 | 0 | 195 | 4.46 |
| Stack Material | Linear white | 412 → 197 | 4.50 → 4.73 | 63/63 | 0 | 197 | 4.84 |
| Stack Material | Warp Red | 377 → 199 | 4.36 → 4.68 | 59/59 | 2 | 200 | 4.62 |
| Stack Material | Warp Midtones | 394 → 200 | 4.71 → 4.80 | 61/61 | 0 | 190 | 5.08 |
| Stack Material | Output strength | 419 → 203 | 4.88 → 5.28 | 58/58 | 0 | 196 | 5.70 |
| Stack Solid | Tone distribution | 269 → 196 | 7.18 → 7.09 | 45/89 | 0 | 194 | 7.36 |
| Stack Solid | Tone histogram | 269 → 194 | 5.99 → 5.80 | 45/89 | 0 | 194 | 6.51 |
| Stack Solid | Linear white | 232 → 134 | 8.03 → 7.04 | 87/87 | 0 | 129 | 7.57 |
| Stack Solid | Warp Red | 282 → 177 | 5.06 → 4.82 | 48/62 | 17 | 215 | 4.38 |
| Stack Solid | Warp Midtones | 265 → 141 | 7.02 → 6.07 | 73/78 | 21 | 170 | 5.55 |
| Stack Solid | Output strength | 191 → 95 | 10.25 → 10.74 | 135/135 | 2 | 99 | 10.01 |

For Grade Material Tone, the worker took 38 ms and the first overlay started 105 ms after worker exit. The overlay finished on average 21 ms **before** publication. Previously it started 158 ms **after** publication. Including the time Blender took to accept simulated moves, mean move to sampled distribution fell from 552 to 352 ms. The same measure for Linear fell from 542 to 349 ms.

Across all plot windows, confirmed changes divided by elapsed time gave 5.83 FPS at baseline, 5.85 FPS in the first run and 5.64 FPS in the repeat. The two Tone plots count separately. In the first run, 2,433 of 2,622 confirmed changes were early draws. All 120 gestures across the two runs settled at the released settings without recapture. All 621 plot observations marked current matched the requested source, capture and analysis. No preview was marked current and no producer sequence ran backwards.

### Tradeoffs and remaining delays

* **Solid Warp** sometimes shows fewer intermediate results. A finished new job can displace a published job before its first draw. This happened 78 times across the four Solid Warp cases in the first run. Grade Solid Red improved from 270 to 222 ms while falling from 4.71 to 4.07 FPS. Only 25 of 55 instrumented results arrived early. Red still requires all six Warp rasters and averaged 94 ms of worker time. Stack Solid Linear also fell from 8.03 to 7.04 FPS while accepted input fell from 8.65 to 7.20 edits per second. It had no overtaken publications.
* **Stack scheduling** stalled in two gestures in the repeat. A single lifecycle task took all 55 scheduler turns in one Stack Material Red drag and all 71 in one Stack Solid Midtones drag. No plot job started during either drag. The plots recovered on release. The timing probe recorded the task class and serial, which are insufficient to identify the specific lifecycle callback. These gestures contribute to the FPS sample and have no matched edit latency. Earlier drawing cannot help when no job runs.
* **Viewport response** was measured separately on the same 3840 × 2160 Linear Rec.2020 EXR with 16 threads. Median whole-drag delivery over five ten-second white-point drags changed from 6.30 to 6.00 FPS (−4.8%). The session ranges overlapped at 5.80–6.40 and 5.50–6.50 FPS. Median accepted edit to viewport p50 changed from 275 to 285 ms, p95 from 301 to 321 ms, and release to final preview from 268 to 288 ms. Hardware GPU timings may differ.

## Warp raster work and Stack writer retirement

The [Warp reducer](../../src/features/vectorscope/warp_scope.py) still bins every sample into its nearest Toning band and sums the five histograms in the original order. Once a complete result and its input are cached, an active edit smooths and encodes just the disk, plus the pressed band for Toning. The saved work is Gaussian filtering and RGBA encoding. Sample count, trace resolution, color math and the single analysis worker are unchanged.

The [scope policy](../../src/features/vectorscope/policy/scope.py) keeps these results provisional. The display can use the disk when the button goes up, or a slice only for its original ring. Other rings can use the previous complete result. Release requests all six traces again from the same pixels. Returning to the previous exact settings can reuse the original result instead. The clock clears only when a full result matches the demand.

### Scheduler regression

The original two stalls recorded only the lifecycle class. With task keys added, the two follow-up Stack sessions before the scheduler change recorded two polls of `grade/preparation-retirement` in the cancelling phase before a drag, without reproducing the long stall. That evidence leaves the exact cause of the two historical stalls open.

The [regression test](../../tests/runtime/test_preparation_runtime.py) holds a real preparation lane open with a test writer for 71 scheduler turns. With the old scheduling rule, the cached plot and Grade preview got zero turns. The [scheduler](../../src/runtime/scheduler.py) now polls the writer while keeping its GPU reservation, then checks the live queue again. It can run one independent CPU task and retains the existing nonblocking completion check after a preview. In the same 71 turns it serviced 36 plots and 35 Grade previews with 35 completion checks. The 72nd and final poll also allowed a preview and a completion check. GPU capture waited for the writer to close. Render, recovery, frame work and pinned playback all block the extra turn. A failed close switches to a lifecycle retry.

An intermediate run (`warp-1798803051487063633`) recorded 66 writer polls and three occasions when a Stack overlay fell back one generation. Each followed the last poll of a writer. That poll had removed its own task before scheduling the extra turn, leaving the previously drawn result uncollected when the next edit arrived. The scheduler now permits independent work after a successful final poll too. Replacement, withdrawal and failed cleanup still prevent sharing. A dedicated test exercises the final poll with a waiting preview and plot.

### Native measurements

Runs `warp-1798804076235930012` and `warp-final-1798804843151488205` used the same installed extension with SHA-256 `065b848a2836890def9ab72373de6e99318e163c4d703c6134f7c43421df0ead`. The two early-draw runs above supply the baseline. Each run used Blender 5.3.1 on an EPYC 7763 with Mesa llvmpipe under Xvfb. The capture digest for each scene matched across all runs. The first run after the fix overlapped separate regression tests on remote execution. The second ran separately.

For each scene and control, visible FPS divides total confirmed changes by total gesture time across six drags per revision. The four detailed gestures per cell supply the timing and next-draw columns. Job time runs from worker submission to completion for jobs eligible for the next draw, including misses. Edit to sample is the mean over matched changes. Release to current is the median time until the complete six-trace result was drawn.

| Scene | Drag | Visible FPS | Eligible job p50 (ms) | Next draw | Edit to sample (ms) | Release to current (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Grade Solid | Red | 4.24 → 7.68 | 93.9 → 48.7 | 33/126 → 191/191 | 240 → 124 | 199 → 266 |
| Grade Solid | Midtones | 5.43 → 7.65 | 83.0 → 50.6 | 90/163 → 196/196 | 178 → 125 | 122 → 271 |
| Stack Solid | Red | 4.49 → 7.36 | 88.8 → 48.5 | 74/142 → 184/184 | 195 → 129 | 142 → 264 |
| Stack Solid | Midtones | 4.94 → 7.55 | 79.5 → 50.1 | 95/137 → 196/196 | 150 → 126 | 113 → 283 |
| Grade Material | Red | 4.74 → 4.96 | 75.8 → 46.5 | 121/128 → 128/128 | 192 → 186 | 167 → 334 |
| Grade Material | Midtones | 4.72 → 4.82 | 69.2 → 46.2 | 125/127 → 130/130 | 200 → 190 | 200 → 360 |
| Stack Material | Red | 3.89 → 5.11 | 74.3 → 47.0 | 88/90 → 133/133 | 200 → 183 | 178 → 346 |
| Stack Material | Midtones | 4.90 → 5.04 | 68.9 → 46.4 | 127/128 → 132/132 | 195 → 193 | 188 → 372 |

Every eligible Warp job reached the next draw. Across both runs, 638 instrumented Red jobs each built one raster and 656 Midtones jobs each built two. The number of Warp publications displaced before their first draw fell from 146 to zero. The measured rate across all Warp gestures rose from 4.67 to 6.26 FPS. Counting all plots, including both Tone plots, the rate rose from 5.75 to 6.27 FPS.

All 120 gestures settled without recapture. All 528 plot observations marked current matched the requested source, capture and analysis. No producer sequence went backwards. No gesture had zero visible updates. Neither final run happened to record a retiring writer in its detailed gestures. The controlled writer tests supply the evidence for progress during retirement.

### What the timings mean

* **Release** takes longer to mark current. For all 48 Warp drags, the first disk drawn after release already had the same data digest as the eventual complete result. Median time to that disk was 106 ms in Solid and 174 ms in Material Preview. All six traces became current after 271 and 349 ms respectively. The previous complete set remains available if a different ring is pressed in the meantime.
* **Material Preview** accepted 5.17 Red edits per second on the Grade alone and delivered 4.96 visible changes per second. Despite a 46.5 ms median job, mean refresh intervals were 179 and 181 ms across the two runs. The other node editor took about 17 ms per measured draw. Region times can overlap the worker and do not account for the entire interval.
* **Other plots** still have some delays. Stack Solid Tone delivered 86 of 177 eligible jobs on the next draw, close to the previous 93 of 187. Stack Material Output delivered 4.72 FPS compared with 4.90 before, with a longest stall of 1.42 seconds. Grade Solid Linear delivered 7.59 FPS compared with 7.95 before.
* **Viewport response** was measured on the intermediate build (`4b358fbc313697a33e2802ea02b75a046de42eb26a4b0e0fc63feeb230181abe`) before changing the final Stack poll. This single-Grade workload has no Stack writer. Run `warp-white-1798803809451641673` used the same 3840 × 2160 Linear Rec.2020 EXR and 16 threads. Median whole-drag delivery over five ten-second white-point drags was 6.30 FPS compared with 6.00 before. Median edit-to-preview p50 changed from 285 to 272 ms, p95 from 321 to 290 ms, and release to final preview from 288 to 270 ms. These observations apply to software rendering on this host.

## PG 0.1.4 with compression enabled

The previous measurements predate the change to enable compression by default. Fresh baseline runs `next-1798813673544942597` and `next-repeat-1798813970526755668` used revision `c341e29598e4`, ZIP SHA-256 `708f96a925365d3a0ba7dbc231972e17c2f89098ada960e5031e3399ddc59faf`. In Solid, median Output processing alone took 19.8 ms across the four Grade gestures. The scope decoded the open Grade back to RGB, encoded it again for compression and then encoded the final RGB once more for Tone and Warp.

The [scope worker](../../src/features/vectorscope/runtime.py) now reuses the signed JMh coordinates already computed by the Grade. Compression writes into a private copy. Tone takes its histogram and Appearance Distribution directly from this result. Warp decodes once for the disk tint and Linear decodes once for the vectorscope and white target. Identity Grades, RGB clipping, Output inspection and captured final pixels retain their RGB semantics. The [capacity bound](../kernel/OUTPUT.md) also avoids looking up the exact hue boundary of samples guaranteed to be protected. Sample counts, trace resolution and the cache budget are unchanged.

### Deferred Output writes

On the first Material Preview Output drag, each baseline session showed an early plot followed by an older one. The host deferred a socket write, so a sequence of high-priority retries prevented collection of the finished plot. The next edit invalidated the early view and exposed the previous published result. The deferred writes still take priority. After a successful retry callback the scheduler can now collect an already finished analysis, including on the last retry. A held drag can then start the next cached analysis while the host write waits. See the [policy](../../POLICY.md), [proof](../../proofs/scheduler_proof.py) and [sequenced drag test](../../tests/runtime/test_vectorscope.py).

### Stack dependency updates

The shorter worker time exposed another delay in Solid with a dependent Stack. In a two-second Tone drag (`stack-before-1798816916101417334`), 17 edits prompted 37 requests to set Use Bake to its existing value of false. Assigning the same value still tagged Blender data for an update. The trace recorded 19 invalidations and no early draws. The [Bake controller](../../src/features/bake/controller.py) now skips that assignment when the value agrees. It still checks the native branch whenever reconciliation is requested.

The repeat (`stack-mode-1798817088172927723`) had 16 edits, 35 equal requests, one invalidation and 16 early draws. These counts include initialization and release within the observation window. The [regression test](../../tests/runtime/test_bake_manager.py) checks both the assignment count and the native branch reconciliation. Genuine dependency changes still invalidate the capture.

### Comparing layouts and revisions

The benchmark used Blender 5.3.1 on an AMD EPYC 7763 with Mesa llvmpipe under Xvfb. All captures were 156 × 512. Grade input digest `be688bba453cd4fcd2bfd375` and dependent Stack input digest `eae545922bdd35751b143eb2` matched across runs within each scene. The new layout probe recorded an 853 × 426 Gizmo region, an 853 × 453 second area and a 225 × 740 viewport. Only the benchmark switches the second area to a blank Text Editor.

Each full run has 60 six-second drags. The four Grade gestures are Tone, Linear, Warp Red and Warp Midtones. Tone counts the Appearance Distribution once. The histogram shares its job. Output has a separate row because dragging Compression Reach can reuse the opened RGB. Rates divide total confirmed changes or accepted edits by total elapsed time. Job times and misses use first-draw eligibility in instrumented gestures. Edit to sample is the mean for matched changes, and release to current is the median across gestures.

The two runs with a second Shader Editor (`pg014-chart-a-1798817207439908673` and `pg014-chart-b-1798817627949469945`) bracketed the Text Editor run (`pg014-chart-text-1798817438330873699`). All three used extension SHA-256 `0559ea4eab0c689dcd474d17cf724f4625566fca29256c150c058e86703d12e4`. The table compares the two baseline runs with the two new Shader Editor runs.

| View | Gesture | Visible FPS | Edits/s | Job p50 (ms) | Missed next draw | Edit to sample (ms) | Release to current (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid | Tone | 6.94 → 7.28 | 7.73 → 7.66 | 58.0 → 27.1 | 18/364 → 0/372 | 138.2 → 135.1 | 103.7 → 111.9 |
| Solid | Linear | 6.66 → 7.10 | 7.41 → 7.29 | 70.3 → 52.3 | 27/354 → 0/357 | 133.1 → 132.0 | 116.2 → 119.6 |
| Solid | Warp Red | 6.50 → 7.15 | 7.59 → 7.49 | 71.2 → 42.4 | 42/349 → 1/361 | 141.9 → 132.4 | 282.5 → 269.2 |
| Solid | Warp Midtones | 6.44 → 7.03 | 7.93 → 7.85 | 71.3 → 42.4 | 36/356 → 0/365 | 142.2 → 134.2 | 308.3 → 293.4 |
| Solid | Four Grade gestures | 6.63 → 7.14 | 7.66 → 7.57 | 69.1 → 42.5 | 123/1423 → 1/1455 | 138.8 → 133.4 | 198.9 → 194.5 |
| Solid | Output | 9.30 → 9.19 | 9.65 → 9.62 | 33.6 → 23.9 | 0/465 → 0/460 | 108.0 → 108.5 | 57.5 → 61.5 |
| Material | Four Grade gestures | 4.71 → 4.72 | 4.99 → 5.02 | 62.3 → 40.6 | 2/982 → 0/989 | 198.1 → 195.7 | 286.3 → 266.2 |
| Material | Output | 5.14 → 5.15 | 5.53 → 5.47 | 33.9 → 25.6 | 0/254 → 0/267 | 179.6 → 193.9 | 73.5 → 73.6 |

For the four Solid gestures, the median time inside Output fell from 19.8 to 3.0 ms. The median worker finished 43.3 ms before the next overlay, up from 16.9 ms. The 55 ms job target and the 3% missed-draw target were met. Visible FPS was 6.92 in the first run and 7.37 in the repeat. The pooled 7.14 falls short of the 7.3 goal. The overlay drew 7.30 changed results per second and X11 confirmed 7.14. Counting every plot including the histogram and Output, pooled FPS rose from 5.83 to 6.04.

All 120 gestures settled without recapture, and all 531 current plot observations matched their requests. The first draw after release matched the final data in all 144 plot windows. There were no backward producer steps or confirmed screen reversals, compared with four of each at baseline. The two Material Preview sessions in each run collected a total of 14 finished Output results during retries.

### What still limits delivery

| View | Second editor | Visible FPS | Edits/s | Job p50 (ms) | Graph update to PRE_VIEW p50 (ms) | Viewport p50 (ms) | Viewport end to Gizmo editor start p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid | Shader | 7.14 | 7.57 | 42.5 | 5.2 | 12.5 | 42.1 |
| Solid | Text | 8.64 | 9.28 | 41.6 | 5.1 | 11.7 | 22.1 |
| Material | Shader | 4.72 | 5.02 | 40.6 | 67.8 | 24.7 | 37.9 |
| Material | Text | 5.19 | 5.46 | 40.7 | 67.3 | 24.9 | 21.4 |

These rows use the four Grade gestures. The last column requires a complete viewport and Gizmo editor sequence between two edits. The other Shader Editor itself drew in a median 18.7 ms in Solid and 17.2 ms in Material Preview. The Grade host requested no full redraw of all node editors during instrumented motion. It requested header redraws, and the Gizmo refreshed its own area. Closing an unused Shader Editor can help on this software renderer. Layout changes remain the user's choice.

In Material Preview, the worker was already finished a median 115.7 ms before the overlay. Changing the second editor barely affected the roughly 68 ms from dependency update to PRE_VIEW. The benchmark cannot attribute that gap to a specific Blender subsystem.

On the first Material Preview Output drag in each Shader Editor session, the longest PRE_VIEW to POST_VIEW interval was 970–1007 ms. The publication gate reported 20 shader compilation blocks across those four drags. They preceded the long intervals. The job samples at the draw markers were negative, so the trace cannot establish that compilation consumed those intervals. The Text Editor run also had two such stalls. The longest gap between visible Output changes fell from 1.48 to 1.39 seconds. Four matched changes crossed the long draws, raising mean edit-to-sample time despite a similar median (179.2 → 180.7 ms). Stack Material also spent 895–952 ms inside a viewport draw before the first Tone edit in the two Shader Editor runs.

### 4K white-point viewport check

The separate `white_drag_timing` runs `pg014-before-1798814661312960399` and `pg014-chart-white-1798817819030003832` measured the Material Preview image during a white-point drag. Both used the 3840 × 2160 Linear Rec.2020 EXR, 16 threads and the same extension builds as the plot comparison. Each completed five ten-second native drags, two traces and four replays.

| Median across native drags | Baseline | New |
| --- | ---: | ---: |
| Visible updates per second over the full drag | 6.20 | 6.30 |
| First visible update (ms) | 1505 | 679 |
| FPS between first and last visible updates | 7.26 | 6.64 |
| Gap between updates, p50 (ms) | 138.2 | 137.4 |
| Accepted edit to visible update, p50 (ms) | 269.1 | 268.0 |
| Release to final pixels (ms) | 260 | 259 |

The interval rate excludes the wait before the first update. All five baseline drags waited about 1.5 seconds for that update. In four new drags, the first update appeared earlier and a 937–1043 ms gap followed it. The interval rate now includes that gap. The full-drag ranges overlapped at 6.10–6.20 and 6.10–6.40 FPS. The traces put median scope analysis at 81.6 ms compared with 98.1 and 99.3 ms before. In paired replays, opening the Gizmo still cost about 1.9 visible viewport updates per second. These timings describe software rendering on this host.
