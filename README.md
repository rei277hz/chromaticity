# Linux build and test results

- Commit: `b0272bd0e7c32ce8cbd34bbf3f31e2f7e3ec693c`
- Recorded at: 2026-12-10T19:37:43+00:00
- Run: https://github.com/rei277hz/chromaticity/actions/runs/48619436387

Each test row represents one selected Buck suite. A suite may contain several test cases.

## Linux build targets: 3/3 passed

Run outcome: **passed**. Command exit: `0`.

| Target | Result |
| --- | --- |
| `//products/perceptual-grade-next-blender:verify_policies` | passed |
| `//products/perceptual-grade-next-blender:warp6_proof` | passed |
| `//products/perceptual-grade-next-blender:extension` | passed |

## Linux test suites: 53/53 passed

Run outcome: **passed**. Command exit: `0`.

Duration sums Buck-reported execution time across attempts. 'n/a' means no complete timing is available.

| Test ID | Purpose | Result | Duration | Attempts |
| --- | --- | --- | ---: | ---: |
| `//products/perceptual-grade-next-blender/tests:vectorscope_native` | Checks live Compositor and Shader capture, processed scope plots, and Appearance Distribution gestures in Blender. | passed | 04:03.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent` | Checks native pixels, alpha, parameter updates, and rollback in the persistent Grade graph. | passed | 03:05.41 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity` | Checks compositor graphs for magenta error output, alpha preservation, and invalid state rejection. | passed | 03:02.71 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity_blender` | Checks invalid pixel and state handling in Blender's GPU compositor. | passed | 02:05.40 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_installed` | Exercises native Bake routes, artifact publication, and bake state transitions in Blender. | passed | 01:55.81 | 1 |
| `//products/perceptual-grade-next-blender/tests:installed_animation` | Checks continuous Grade animation in background and GUI-driven Blender sessions. | passed | 01:46.20 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts_blender` | Runs native template receipt checks in the Blender application. | passed | 01:01.91 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts` | Checks native template validation receipts before and after runtime bindings through bpy. | passed | 00:52.59 | 1 |
| `//products/perceptual-grade-next-blender/tests:node_templates` | Checks template manifests, working spaces, private bindings, and saved instances. | passed | 00:49.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:image_save_gui` | Checks that saving generated Grade images preserves Blender's unsaved user-image warnings. | passed | 00:43.41 | 1 |
| `//products/perceptual-grade-next-blender/tests:conversion_installed` | Checks native Grade ownership conversion, rollback, and animation remapping. | passed | 00:29.17 | 1 |
| `//products/perceptual-grade-next-blender/tests:boundary_resource` | Checks deterministic output boundary data and rejection of missing or invalid resources. | passed | 00:23.97 | 1 |
| `//products/perceptual-grade-next-blender/tests:grade_render_preflight` | Checks that pending Grades are reconciled before Blender evaluates a render. | passed | 00:21.20 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_drag_gui` | Checks that Blender mouse events publish drag previews and finish gestures. | passed | 00:19.06 | 1 |
| `//products/perceptual-grade-next-blender/tests:publish_extension` | Checks the upstream release version and downstream worktree guards for extension publication. | passed | 00:17.56 | 1 |
| `//products/perceptual-grade-next-blender/tests:installed` | Checks installed sidebar ownership, callback lifecycle, and recovery of saved Grade kernels. | passed | 00:14.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool_lts` | Runs fallback node group checks in Blender LTS. | passed | 00:08.64 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_workspace_installed` | Checks native Bake results in non-default working spaces. | passed | 00:08.47 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_undo_gui` | Checks that distinct GUI drags produce independent undo steps. | passed | 00:08.27 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_helper` | Checks that first-time Grade Stack preparation uses the real GPU helper. | passed | 00:08.07 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation` | Checks Linear and Tone preparation, parameter snapshots, and tone-anchor limits. | passed | 00:07.03 | 1 |
| `//products/perceptual-grade-next-blender/tests:vectorscope` | Checks Gizmo geometry, scope capture and analysis, freshness, and white-point dragging. | passed | 00:05.24 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation_runtime` | Exercises asynchronous Grade and Stack preparation, helper coordination, and publication recovery. | passed | 00:04.81 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_verification` | Checks proof verification against unreachable branches, unsafe operations, and inconsistent assumptions. | passed | 00:04.78 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool` | Checks fallback node group reuse, validation, and retention for undo through bpy. | passed | 00:04.27 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_cpu` | Checks CPU Stack baking for identity, forward Grades, and inverse Grade recovery. | passed | 00:04.07 | 1 |
| `//products/perceptual-grade-next-blender/tests:handbook_audit` | Checks published handbook formats, source references, and browser rendering fixtures. | passed | 00:03.56 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_node` | Checks Grade node readiness, failure states, and Grade Stack transitions. | passed | 00:03.18 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_gpu` | Checks GPU Stack LUTs against reference and native Blender graphs, including inverse grades. | passed | 00:03.13 | 1 |
| `//products/perceptual-grade-next-blender/tests:warp_rna` | Checks compensated Warp edits, property reset and evaluated animation frames in Blender. | passed | 00:02.86 | 1 |
| `//products/perceptual-grade-next-blender/tests:saturation` | Checks saturating arithmetic for overflow, sign handling, and division by zero. | passed | 00:02.73 | 1 |
| `//products/perceptual-grade-next-blender/tests:warp6` | Checks certified six-anchor Warp limits, neighbor rebalance, and forward/inverse round trips. | passed | 00:02.52 | 1 |
| `//products/perceptual-grade-next-blender/tests:install_workspace` | Checks installation into a workspace and safe replacement of the existing extension. | passed | 00:01.55 | 1 |
| `//products/perceptual-grade-next-blender/tests:architecture` | Checks component dependencies and verifies portable preparation can run without Blender. | passed | 00:01.51 | 1 |
| `//products/perceptual-grade-next-blender/tests:runtime_bake_routes` | Checks Bake source routing, dependency fingerprints, and UV geometry validation. | passed | 00:00.93 | 1 |
| `//products/perceptual-grade-next-blender/tests:package` | Checks extension ZIP contents, proof coverage, and runtime import boundaries. | passed | 00:00.91 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut` | Checks Stack LUT baking, atlas layout, interpolation, and boundary extrapolation. | passed | 00:00.81 | 1 |
| `//products/perceptual-grade-next-blender/tests:technical_report_audit` | Checks technical report chapters and links to implementation and test evidence. | passed | 00:00.80 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_worker` | Checks Stack LUT request validation, progressive results, and worker cancellation. | passed | 00:00.71 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_shader` | Checks compute shader assembly and compares generated Stack LUT shader source. | passed | 00:00.67 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_worker_runtime` | Checks Bake worker dispatch and capture helper cancellation and cleanup. | passed | 00:00.61 | 1 |
| `//products/perceptual-grade-next-blender/tests:release_bundle` | Checks the product version registry and version-tagged Blender and bilingual DCTL release attachments. | passed | 00:00.56 | 1 |
| `//products/perceptual-grade-next-blender/tests:hdr_metrics` | Checks HDR comparison metrics, display transforms, and reported worst-case samples. | passed | 00:00.56 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_coverage` | Checks that proof evidence covers every shipped policy module. | passed | 00:00.30 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_render_preflight` | Checks render admission against the requested scene, frame, and published Grade signature. | passed | 00:00.21 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_gesture` | Checks drag activation, observer handoff, release, and undo ownership. | passed | 00:00.20 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_helper` | Checks helper process startup, job admission, cancellation, and shutdown deadlines. | passed | 00:00.19 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler_render` | Checks synchronous exact render preflight dispatch, capture preemption, and scheduler admission. | passed | 00:00.18 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bake` | Checks bake request admission, artifact activation, and live output selection. | passed | 00:00.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bank_publication` | Checks parameter image staging, bank switching, and rollback. | passed | 00:00.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler` | Checks shared work priorities, dependency promotion, coalescing, yielding, and startup and recovery admission. | passed | 00:00.14 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_preparation` | Checks preparation scheduling and replacement of outdated requests. | passed | 00:00.10 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_resources` | Checks resource ownership, validation, and retention for undo. | passed | 00:00.09 | 1 |
