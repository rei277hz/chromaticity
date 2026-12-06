# Linux build and test results

- Commit: `18943d6ee21d8cb28faa84a902cf154f701b6614`
- Recorded at: 2026-12-06T20:48:48+00:00
- Run: https://github.com/rei277hz/chromaticity/actions/runs/47695556846

Each test row represents one selected Buck suite. A suite may contain several test cases.

## Linux build targets: 3/3 passed

Run outcome: **passed**. Command exit: `0`.

| Target | Result |
| --- | --- |
| `//products/perceptual-grade-next-blender:verify_policies` | passed |
| `//products/perceptual-grade-next-blender:warp6_proof` | passed |
| `//products/perceptual-grade-next-blender:extension` | passed |

## Linux test suites: 52/52 passed

Run outcome: **passed**. Command exit: `0`.

Duration sums Buck-reported execution time across attempts. 'n/a' means no complete timing is available.

| Test ID | Purpose | Result | Duration | Attempts |
| --- | --- | --- | ---: | ---: |
| `//products/perceptual-grade-next-blender/tests:vectorscope_native` | Checks live Compositor and Shader capture, processed scope plots, and Appearance Distribution gestures in Blender. | passed | 02:38.66 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent` | Checks native pixels, alpha, parameter updates, and rollback in the persistent Grade graph. | passed | 01:59.86 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_installed` | Exercises native Bake routes, artifact publication, and bake state transitions in Blender. | passed | 01:36.01 | 1 |
| `//products/perceptual-grade-next-blender/tests:installed_animation` | Checks continuous Grade animation in background and GUI-driven Blender sessions. | passed | 01:18.33 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity_blender` | Checks invalid pixel and state handling in Blender's GPU compositor. | passed | 00:55.73 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity` | Checks compositor graphs for magenta error output, alpha preservation, and invalid state rejection. | passed | 00:41.42 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts_blender` | Runs native template receipt checks in the Blender application. | passed | 00:33.91 | 1 |
| `//products/perceptual-grade-next-blender/tests:node_templates` | Checks template manifests, working spaces, private bindings, and saved instances. | passed | 00:30.95 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts` | Checks native template validation receipts before and after runtime bindings through bpy. | passed | 00:27.68 | 1 |
| `//products/perceptual-grade-next-blender/tests:boundary_resource` | Checks deterministic output boundary data and rejection of missing or invalid resources. | passed | 00:24.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:image_save_gui` | Checks that saving generated Grade images preserves Blender's unsaved user-image warnings. | passed | 00:23.47 | 1 |
| `//products/perceptual-grade-next-blender/tests:conversion_installed` | Checks native Grade ownership conversion, rollback, and animation remapping. | passed | 00:22.39 | 1 |
| `//products/perceptual-grade-next-blender/tests:grade_render_preflight` | Checks that pending Grades are reconciled before Blender evaluates a render. | passed | 00:16.06 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_drag_gui` | Checks that Blender mouse events publish drag previews and finish gestures. | passed | 00:14.91 | 1 |
| `//products/perceptual-grade-next-blender/tests:publish_extension` | Checks the upstream release version and downstream worktree guards for extension publication. | passed | 00:14.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_undo_gui` | Checks that distinct GUI drags produce independent undo steps. | passed | 00:11.87 | 1 |
| `//products/perceptual-grade-next-blender/tests:installed` | Checks installed sidebar ownership, callback lifecycle, and recovery of saved Grade kernels. | passed | 00:08.66 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool_lts` | Runs fallback node group checks in Blender LTS. | passed | 00:07.34 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_workspace_installed` | Checks native Bake results in non-default working spaces. | passed | 00:06.85 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_gpu` | Checks GPU Stack LUTs against reference and native Blender graphs, including inverse grades. | passed | 00:05.59 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_helper` | Checks that first-time Grade Stack preparation uses the real GPU helper. | passed | 00:05.03 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool` | Checks fallback node group reuse, validation, and retention for undo through bpy. | passed | 00:03.85 | 1 |
| `//products/perceptual-grade-next-blender/tests:vectorscope` | Checks Gizmo geometry, scope capture and analysis, freshness, and white-point dragging. | passed | 00:03.31 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation_runtime` | Exercises asynchronous Grade and Stack preparation, helper coordination, and publication recovery. | passed | 00:03.03 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation` | Checks Linear and Tone preparation, parameter snapshots, and tone-anchor limits. | passed | 00:02.99 | 1 |
| `//products/perceptual-grade-next-blender/tests:handbook_audit` | Checks published handbook formats, source references, and browser rendering fixtures. | passed | 00:02.89 | 1 |
| `//products/perceptual-grade-next-blender/tests:warp_rna` | Checks compensated Warp edits, property reset and evaluated animation frames in Blender. | passed | 00:02.64 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_verification` | Checks proof verification against unreachable branches, unsafe operations, and inconsistent assumptions. | passed | 00:02.59 | 1 |
| `//products/perceptual-grade-next-blender/tests:saturation` | Checks saturating arithmetic for overflow, sign handling, and division by zero. | passed | 00:02.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:warp6` | Checks certified six-anchor Warp limits, neighbor rebalance, and forward/inverse round trips. | passed | 00:01.73 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut` | Checks Stack LUT baking, atlas layout, interpolation, and boundary extrapolation. | passed | 00:01.15 | 1 |
| `//products/perceptual-grade-next-blender/tests:install_workspace` | Checks installation into a workspace and safe replacement of the existing extension. | passed | 00:00.90 | 1 |
| `//products/perceptual-grade-next-blender/tests:runtime_bake_routes` | Checks Bake source routing, dependency fingerprints, and UV geometry validation. | passed | 00:00.79 | 1 |
| `//products/perceptual-grade-next-blender/tests:architecture` | Checks component dependencies and verifies portable preparation can run without Blender. | passed | 00:00.70 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_worker_runtime` | Checks Bake worker dispatch and capture helper cancellation and cleanup. | passed | 00:00.69 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_worker` | Checks Stack LUT request validation, progressive results, and worker cancellation. | passed | 00:00.60 | 1 |
| `//products/perceptual-grade-next-blender/tests:package` | Checks extension ZIP contents, proof coverage, and runtime import boundaries. | passed | 00:00.56 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_shader` | Checks compute shader assembly and compares generated Stack LUT shader source. | passed | 00:00.51 | 1 |
| `//products/perceptual-grade-next-blender/tests:technical_report_audit` | Checks technical report chapters and links to implementation and test evidence. | passed | 00:00.47 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_helper` | Checks helper process startup, job admission, cancellation, and shutdown deadlines. | passed | 00:00.43 | 1 |
| `//products/perceptual-grade-next-blender/tests:hdr_metrics` | Checks HDR comparison metrics, display transforms, and reported worst-case samples. | passed | 00:00.39 | 1 |
| `//products/perceptual-grade-next-blender/tests:release_bundle` | Checks the product version registry and version-tagged Blender and bilingual DCTL release attachments. | passed | 00:00.27 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_gesture` | Checks drag activation, observer handoff, release, and undo ownership. | passed | 00:00.15 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_resources` | Checks resource ownership, validation, and retention for undo. | passed | 00:00.14 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler` | Checks shared work priorities, dependency promotion, coalescing, yielding, and startup and recovery admission. | passed | 00:00.14 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler_render` | Checks synchronous exact render preflight dispatch, capture preemption, and scheduler admission. | passed | 00:00.13 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_coverage` | Checks that proof evidence covers every shipped policy module. | passed | 00:00.13 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_node` | Checks Grade node readiness, failure states, and Grade Stack transitions. | passed | 00:00.13 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_render_preflight` | Checks render admission against the requested scene, frame, and published Grade signature. | passed | 00:00.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_preparation` | Checks preparation scheduling and replacement of outdated requests. | passed | 00:00.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bank_publication` | Checks parameter image staging, bank switching, and rollback. | passed | 00:00.11 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bake` | Checks bake request admission, artifact activation, and live output selection. | passed | 00:00.11 | 1 |
