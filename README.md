# Linux build and test results

- Commit: `7fa4a3d34a1faf1b5039632f26d039f048e97afc`
- Recorded at: 2027-01-01T18:33:54+00:00
- Run: https://github.com/rei277hz/chromaticity/actions/runs/53173071868

Each test row represents one selected Buck suite. A suite may contain several test cases.

## Linux build targets: 3/3 passed

Run outcome: **passed**. Command exit: `0`.

| Target | Result |
| --- | --- |
| `//products/perceptual-grade-blender:verify_policies` | passed |
| `//products/perceptual-grade-blender:pg01_proof` | passed |
| `//products/perceptual-grade-blender:extension` | passed |

## Linux test suites: 60/60 passed

Run outcome: **passed**. Command exit: `0`.

Duration sums Buck-reported execution time across attempts. 'n/a' means no complete timing is available.

| Test ID | Purpose | Result | Duration | Attempts |
| --- | --- | --- | ---: | ---: |
| `//products/perceptual-grade-blender/tests:timing_recording_gui` | Checks live compositor probe setup, playback, cancellation and restoration. | passed | 04:26.44 | 1 |
| `//products/perceptual-grade-blender/tests:vectorscope_native` | Checks live Compositor and Shader capture, processed scope plots, and Appearance Distribution gestures in Blender. | passed | 03:28.22 | 1 |
| `//products/perceptual-grade-blender/tests:bake_installed` | Exercises native Bake routes, artifact publication, and bake state transitions in Blender. | passed | 01:41.92 | 1 |
| `//products/perceptual-grade-blender/tests:gesture_reload_gui` | Checks gesture callback recovery across file replacement. | passed | 01:31.77 | 1 |
| `//products/perceptual-grade-blender/tests:installed_animation` | Checks continuous Grade animation in background and GUI-driven Blender sessions. | passed | 00:59.67 | 1 |
| `//products/perceptual-grade-blender/tests:image_save_gui` | Checks that saving generated Grade images preserves Blender's unsaved user-image warnings. | passed | 00:26.42 | 1 |
| `//products/perceptual-grade-blender/tests:persistent` | Checks Shader and Compositor pixels against LUT-fit with and without Output, plus alpha, parameter updates and rollback. | passed | 00:25.85 | 1 |
| `//products/perceptual-grade-blender/tests:keyframe_gui` | Checks native gestures and Auto Key provenance. | passed | 00:25.75 | 1 |
| `//products/perceptual-grade-blender/tests:gesture_drag_gui` | Checks that Blender mouse events publish drag previews and finish gestures. | passed | 00:19.79 | 1 |
| `//products/perceptual-grade-blender/tests:node_templates` | Checks template manifests, working spaces, private bindings, and saved instances. | passed | 00:19.71 | 1 |
| `//products/perceptual-grade-blender/tests:compositor_validity_blender` | Checks invalid pixel and state handling in Blender's GPU compositor. | passed | 00:19.33 | 1 |
| `//products/perceptual-grade-blender/tests:stack_helper` | Checks that first-time Grade Stack preparation uses the real GPU helper. | passed | 00:14.45 | 1 |
| `//products/perceptual-grade-blender/tests:conversion_installed` | Checks native Grade ownership conversion, rollback, and animation remapping. | passed | 00:14.11 | 1 |
| `//products/perceptual-grade-blender/tests:compositor_validity` | Checks compositor graphs for magenta error output, alpha preservation, and invalid state rejection. | passed | 00:13.74 | 1 |
| `//products/perceptual-grade-blender/tests:template_receipts_blender` | Runs native template receipt checks in the Blender application. | passed | 00:13.46 | 1 |
| `//products/perceptual-grade-blender/tests:grade_render_preflight` | Checks that pending Grades are reconciled before Blender evaluates a render. | passed | 00:12.42 | 1 |
| `//products/perceptual-grade-blender/tests:installed` | Checks installed sidebar ownership, callback lifecycle, and recovery of saved Grade kernels. | passed | 00:10.74 | 1 |
| `//products/perceptual-grade-blender/tests:publish_extension` | Checks the upstream release version and downstream worktree guards for extension publication. | passed | 00:08.82 | 1 |
| `//products/perceptual-grade-blender/tests:template_receipts` | Checks native template validation receipts before and after runtime bindings through bpy. | passed | 00:07.67 | 1 |
| `//products/perceptual-grade-blender/tests:gesture_undo_gui` | Checks that distinct GUI drags produce independent undo steps. | passed | 00:06.85 | 1 |
| `//products/perceptual-grade-blender/tests:vectorscope` | Checks Gizmo geometry, scope capture and analysis, freshness, and white-point dragging. | passed | 00:06.80 | 1 |
| `//products/perceptual-grade-blender/tests:bake_workspace_installed` | Checks native Bake results in non-default working spaces. | passed | 00:04.56 | 1 |
| `//products/perceptual-grade-blender/tests:policy_verification` | Checks proof verification against unreachable branches, unsafe operations, and inconsistent assumptions. | passed | 00:04.42 | 1 |
| `//products/perceptual-grade-blender/tests:fallback_pool` | Checks fallback node group reuse, validation, and retention for undo through bpy. | passed | 00:04.39 | 1 |
| `//products/perceptual-grade-blender/tests:stack_gpu` | Checks GPU Stack LUTs against reference and native Blender graphs, including inverse grades. | passed | 00:04.26 | 1 |
| `//products/perceptual-grade-blender/tests:fallback_pool_lts` | Runs fallback node group checks in Blender LTS. | passed | 00:04.19 | 1 |
| `//products/perceptual-grade-blender/tests:preparation_runtime` | Exercises asynchronous Grade and Stack preparation, helper coordination, and publication recovery. | passed | 00:04.12 | 1 |
| `//products/perceptual-grade-blender/tests:handbook_audit` | Checks published handbook formats, source references, and browser rendering fixtures. | passed | 00:02.89 | 1 |
| `//products/perceptual-grade-blender/tests:warp_rna` | Checks independent midpoint edits, local hue clamping, Tone source ranges and rejection of invalid animated Warp settings in Blender. | passed | 00:02.72 | 1 |
| `//products/perceptual-grade-blender/tests:release_bundle` | Checks the version registry, reproducible Blender and bilingual DCTL release ZIPs, and rejection of changed graphs or incorrect hashes. | passed | 00:01.68 | 1 |
| `//products/perceptual-grade-blender/tests:package` | Checks extension contents, proof coverage and runtime imports. Bounds open Grade and Output costs separately in both native graphs. | passed | 00:01.36 | 1 |
| `//products/perceptual-grade-blender/tests:scheduler` | Checks shared work priorities, dependency promotion, coalescing, yielding, and startup and recovery admission. | passed | 00:01.30 | 1 |
| `//products/perceptual-grade-blender/tests:technical_report_audit` | Checks technical report chapters and links to implementation and test evidence. | passed | 00:00.84 | 1 |
| `//products/perceptual-grade-blender/tests:policy_coverage` | Checks shipped proof evidence and reviewed task, callback and graph mutation boundaries. | passed | 00:00.78 | 1 |
| `//products/perceptual-grade-blender/tests:stack_cpu` | Checks CPU Stack vertices against PG 0.1.4 forward and inverse fixtures, identity baking and inverse Grade recovery. | passed | 00:00.75 | 1 |
| `//products/perceptual-grade-blender/tests:lut` | Checks Stack LUT baking, atlas layout, interpolation, and boundary extrapolation. | passed | 00:00.70 | 1 |
| `//products/perceptual-grade-blender/tests:runtime_bake_routes` | Checks Bake source routing, dependency fingerprints, and UV geometry validation. | passed | 00:00.69 | 1 |
| `//products/perceptual-grade-blender/tests:stack_shader` | Checks compute shader assembly and compares generated Stack LUT shader source. | passed | 00:00.63 | 1 |
| `//products/perceptual-grade-blender/tests:output` | Checks scene gamut compression, relative chroma, bypass, clipping, inspection and alpha preservation. | passed | 00:00.61 | 1 |
| `//products/perceptual-grade-blender/tests:bake_manager_runtime` | Checks snapshot admission, helper retirement, queue progress and rollback. | passed | 00:00.59 | 1 |
| `//products/perceptual-grade-blender/tests:stack_worker` | Checks Stack LUT request validation, progressive results, and worker cancellation. | passed | 00:00.59 | 1 |
| `//products/perceptual-grade-blender/tests:preparation` | Checks prepared Grades against PG 0.1.4 in all three working spaces, including open inversion, Output, alpha and the physical slider contract. | passed | 00:00.53 | 1 |
| `//products/perceptual-grade-blender/tests:architecture` | Checks component dependencies and verifies portable preparation can run without Blender. | passed | 00:00.50 | 1 |
| `//products/perceptual-grade-blender/tests:bake_freshness` | Checks source revisions and dependency observations for Bake. | passed | 00:00.49 | 1 |
| `//products/perceptual-grade-blender/tests:dctl_pg01_parity` | Checks both DCTL editions, all five modes against the PG 0.1.4 LUT fit model, and both open round trips. | passed | 00:00.49 | 1 |
| `//products/perceptual-grade-blender/tests:bake_worker_runtime` | Checks Bake worker dispatch and capture helper cancellation and cleanup. | passed | 00:00.46 | 1 |
| `//products/perceptual-grade-blender/tests:warp6` | Checks ordered hue anchors, midpoint controls, constant J before exposure, final-hue exposure and signed HDR round trips. | passed | 00:00.44 | 1 |
| `//products/perceptual-grade-blender/tests:policy_gesture` | Checks drag activation, observer handoff, release, and undo ownership. | passed | 00:00.38 | 1 |
| `//products/perceptual-grade-blender/tests:hdr_metrics` | Checks HDR comparison metrics, display transforms, and reported worst-case samples. | passed | 00:00.36 | 1 |
| `//products/perceptual-grade-blender/tests:host_callbacks` | Checks per-owner callback and timer registration, release and retry. | passed | 00:00.33 | 1 |
| `//products/perceptual-grade-blender/tests:policy_conversion` | Checks verified conversion, migration and restoration permissions. | passed | 00:00.28 | 1 |
| `//products/perceptual-grade-blender/tests:install_workspace` | Checks installation into a workspace and safe replacement of the existing extension. | passed | 00:00.27 | 1 |
| `//products/perceptual-grade-blender/tests:policy_node` | Checks Grade node readiness, failure states, and Grade Stack transitions. | passed | 00:00.16 | 1 |
| `//products/perceptual-grade-blender/tests:scheduler_render` | Checks synchronous exact render preflight dispatch, capture preemption, and scheduler admission. | passed | 00:00.15 | 1 |
| `//products/perceptual-grade-blender/tests:policy_helper` | Checks helper process startup, job admission, cancellation, and shutdown deadlines. | passed | 00:00.12 | 1 |
| `//products/perceptual-grade-blender/tests:policy_bank_publication` | Checks parameter image staging, bank switching, and rollback. | passed | 00:00.12 | 1 |
| `//products/perceptual-grade-blender/tests:policy_resources` | Checks resource ownership, validation, and retention for undo. | passed | 00:00.12 | 1 |
| `//products/perceptual-grade-blender/tests:policy_render_preflight` | Checks render admission against the requested scene, frame, and published Grade signature. | passed | 00:00.11 | 1 |
| `//products/perceptual-grade-blender/tests:policy_preparation` | Checks preparation scheduling and replacement of outdated requests. | passed | 00:00.11 | 1 |
| `//products/perceptual-grade-blender/tests:policy_bake` | Checks bake request admission, artifact activation, and live output selection. | passed | 00:00.11 | 1 |
