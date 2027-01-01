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
* The submissions table also includes jobs with no visible result. A refresh start happens in the editor callback. An overtaken job already had a newer accepted edit when the host submitted it. Queue time starts at the producing request, and edit age starts at its accepted pointer edit. Worker utilization counts only execution inside the measured drag window, including partial jobs at either end.
* Scheduler wait begins at worker exit. The report splits it into time until the next scheduler call, elapsed time across intervening turns, and dispatch inside the polling turn. A paired poll occurs in the same callback as preview. Its dispatch interval includes any preview time after worker exit. A worker finishing mid-preview can therefore have zero wait until the polling turn. The separate plot check timing includes unsuccessful checks. Only an actual ready poll joined to a displayed result counts as paired.
* Time spent in a competing task on an earlier turn is part of the intervening interval. The rest can include Blender's event loop, rendering and further input. Adding worker, editor and viewport spans together would double-count overlapping work.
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
