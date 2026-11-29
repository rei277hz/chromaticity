# Linux build and test results

- Commit: `a4022c3f6850169c3b6f35f93d5a344867231ffe`
- Recorded at: 2026-11-29T12:46:02+00:00
- Run: https://github.com/rei277hz/chromaticity/actions/runs/46260122209

Each test row represents one selected Buck suite. A suite may contain several test cases.

## Linux build targets: 2/2 passed

Run outcome: **passed**. Command exit: `0`.

| Target | Result |
| --- | --- |
| `//products/perceptual-grade-next-blender:verify_policies` | passed |
| `//products/perceptual-grade-next-blender:extension` | passed |

## Linux test suites: 80/80 passed

Run outcome: **passed**. Command exit: `0`.

Duration sums Buck-reported execution time across attempts. 'n/a' means no complete timing is available.

| Test ID | Purpose | Result | Duration | Attempts |
| --- | --- | --- | ---: | ---: |
| `//products/perceptual-grade-next-blender/tests:installed` | Exercises extension registration, Grade and Stack lifecycle, save/load, undo, and recovery in Blender. | passed | 05:47.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:stage2` | Checks the public interface of reset and active Grade node trees and rejects incomplete preparation. | passed | 05:41.64 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_preparation` | Checks preparation and reuse of Color parameters for Adaptance and Warp. | passed | 05:29.28 | 1 |
| `//products/perceptual-grade-next-blender/tests:stage2_updates` | Checks repeated parameter publication and verifies updated snapshots survive save and reload. | passed | 05:17.41 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_color_stages_color` | Checks persistent native Color-stage hue and control behavior against the reference. | passed | 05:14.77 | 1 |
| `//products/perceptual-grade-next-blender/tests:stage2_extreme` | Compares extreme compositor Tone settings across parameterized and generic Grade graphs. | passed | 04:56.31 | 1 |
| `//products/perceptual-grade-next-blender/tests:stage2_compositor` | Compares guarded Stage 2 compositor output against the independent reference. | passed | 04:42.51 | 1 |
| `//products/perceptual-grade-next-blender/tests:full_compositor` | Checks the full guarded Grade pipeline in compositor graphs across working spaces. | passed | 04:31.98 | 1 |
| `//products/perceptual-grade-next-blender/tests:vectorscope_native` | Checks live scope updates during compositor edits and playback and shader viewport capture. | passed | 04:29.78 | 1 |
| `//products/perceptual-grade-next-blender/tests:full` | Checks the full guarded Grade pipeline in shader graphs across working spaces. | passed | 04:24.92 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_invariants` | Checks persistent Grade graph invariants, resource reuse, rollback, and save/reopen safety. | passed | 03:05.24 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_carriers` | Checks live compositor intermediates and output with GPU Auto, GPU Full, and CPU Full precision. | passed | 02:53.54 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_gpu` | Checks GPU Stack LUTs against reference and native Blender graphs, including inverse grades. | passed | 02:50.82 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_color_stages_state` | Checks persistent native Color-stage state and lifecycle behavior. | passed | 02:28.80 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_installed` | Exercises native Bake routes, artifact publication, and bake state transitions in Blender. | passed | 02:11.86 | 1 |
| `//products/perceptual-grade-next-blender/tests:installed_animation` | Checks continuous Grade animation in background and GUI-driven Blender sessions. | passed | 02:03.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_stages_state` | Checks native Color-stage state transitions and constrained control behavior. | passed | 01:50.24 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_gui` | Checks live compositor edits, automatic precision, and recovery of saved Grade kernels. | passed | 01:28.34 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts_blender` | Runs native template receipt checks in the Blender application. | passed | 01:25.49 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_rec709_shader` | Checks persistent Rec.709 shader Grade updates and publication. | passed | 01:25.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:node_templates` | Checks template manifests, working spaces, private bindings, and saved instances. | passed | 01:23.83 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_rec2020_shader` | Checks persistent Rec.2020 shader Grade updates and publication. | passed | 01:20.05 | 1 |
| `//products/perceptual-grade-next-blender/tests:stage2_shader` | Compares guarded Stage 2 shader output against the independent reference. | passed | 01:13.27 | 1 |
| `//products/perceptual-grade-next-blender/tests:template_receipts` | Checks native template validation receipts before and after runtime bindings through bpy. | passed | 01:12.47 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_stages_color` | Checks native Color-stage hue seams, color controls, and sharp control boundaries against reference numerics. | passed | 01:07.37 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_rec2020_compositor` | Checks persistent Rec.2020 compositor Grade updates and publication. | passed | 00:52.20 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_rec709_compositor` | Checks persistent Rec.709 compositor Grade updates and publication. | passed | 00:52.05 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_acescg_compositor` | Checks persistent ACEScg compositor Grade updates and publication. | passed | 00:50.14 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_updates_acescg_shader` | Checks persistent ACEScg shader Grade updates and publication. | passed | 00:48.01 | 1 |
| `//products/perceptual-grade-next-blender/tests:image_save_gui` | Checks that saving generated Grade images preserves Blender's unsaved user-image warnings. | passed | 00:45.30 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_templates_compositor` | Checks compositor Color templates with active and extreme controls across working spaces. | passed | 00:35.02 | 1 |
| `//products/perceptual-grade-next-blender/tests:native` | Checks raw shader and compositor output against the reference, plus native resource ownership and save/reopen. | passed | 00:29.69 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_templates` | Checks shader Color templates with active and extreme controls across working spaces. | passed | 00:28.61 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_drag_gui` | Checks that Blender mouse events publish drag previews and finish gestures. | passed | 00:22.39 | 1 |
| `//products/perceptual-grade-next-blender/tests:boundary_resource` | Checks deterministic output boundary data and rejection of missing or invalid resources. | passed | 00:22.38 | 1 |
| `//products/perceptual-grade-next-blender/tests:gesture_undo_gui` | Checks that distinct GUI drags produce independent undo steps. | passed | 00:21.22 | 1 |
| `//products/perceptual-grade-next-blender/tests:guards` | Checks native H–K and gamut boundary guard accuracy and fallback behavior. | passed | 00:16.98 | 1 |
| `//products/perceptual-grade-next-blender/tests:grade_render_preflight` | Checks that pending Grades are reconciled before Blender evaluates a render. | passed | 00:14.13 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation` | Checks Linear and Tone preparation, parameter snapshots, and tone-anchor limits. | passed | 00:11.51 | 1 |
| `//products/perceptual-grade-next-blender/tests:stages` | Checks appearance stage handoffs, generic decoding, and native graph cleanup after build failure. | passed | 00:10.41 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_workspace_installed` | Checks native Bake results in non-default working spaces. | passed | 00:07.85 | 1 |
| `//products/perceptual-grade-next-blender/tests:stack_helper` | Checks that first-time Grade Stack preparation uses the real GPU helper. | passed | 00:07.80 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_transport` | Checks achromatic and chromatic coordinates carried between Tone and Color stages. | passed | 00:07.47 | 1 |
| `//products/perceptual-grade-next-blender/tests:reference` | Checks Linear and Tone numerics and full Grade oracle behavior against the reference model. | passed | 00:07.37 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool_lts` | Runs fallback node group checks in Blender LTS. | passed | 00:06.90 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_verification` | Checks proof verification against unreachable branches, unsafe operations, and inconsistent assumptions. | passed | 00:06.26 | 1 |
| `//products/perceptual-grade-next-blender/tests:fallback_pool` | Checks fallback node group reuse, validation, and retention for undo through bpy. | passed | 00:04.90 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity` | Checks compositor graphs for magenta error output, alpha preservation, and invalid state rejection. | passed | 00:04.87 | 1 |
| `//products/perceptual-grade-next-blender/tests:saturation` | Checks saturating arithmetic for overflow, sign handling, and division by zero. | passed | 00:04.69 | 1 |
| `//products/perceptual-grade-next-blender/tests:preparation_runtime` | Exercises asynchronous Grade and Stack preparation, helper coordination, and publication recovery. | passed | 00:04.51 | 1 |
| `//products/perceptual-grade-next-blender/tests:persistent_color_stages_precision` | Checks precision-sensitive Color-stage numerics through persistent native Grade graphs. | passed | 00:04.25 | 1 |
| `//products/perceptual-grade-next-blender/tests:handbook_audit` | Checks published handbook formats, source references, and browser rendering fixtures. | passed | 00:04.22 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_stages_precision` | Checks native Color-stage precision and reference numerical agreement. | passed | 00:03.95 | 1 |
| `//products/perceptual-grade-next-blender/tests:compositor_validity_blender` | Checks invalid pixel and state handling in Blender's GPU compositor. | passed | 00:03.30 | 1 |
| `//products/perceptual-grade-next-blender/tests:hdr_metrics` | Checks HDR comparison metrics, display transforms, and reported worst-case samples. | passed | 00:02.54 | 1 |
| `//products/perceptual-grade-next-blender/tests:vectorscope` | Checks Gizmo geometry, scope capture and analysis, freshness, and white-point dragging. | passed | 00:02.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_shader` | Checks compute shader assembly and compares generated Stack LUT shader source. | passed | 00:01.85 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut_worker` | Checks Stack LUT request validation, progressive results, and worker cancellation. | passed | 00:01.36 | 1 |
| `//products/perceptual-grade-next-blender/tests:runtime_bake_routes` | Checks Bake source routing, dependency fingerprints, and UV geometry validation. | passed | 00:01.19 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_resolution` | Checks resolution of Color settings into valid Adaptance and hue-warp geometry. | passed | 00:01.14 | 1 |
| `//products/perceptual-grade-next-blender/tests:color_authoring` | Checks Color control edits, including hue-handle constraints, restoration, and Adaptance limits. | passed | 00:01.12 | 1 |
| `//products/perceptual-grade-next-blender/tests:lut` | Checks Stack LUT baking, atlas layout, interpolation, and boundary extrapolation. | passed | 00:00.97 | 1 |
| `//products/perceptual-grade-next-blender/tests:bake_worker_runtime` | Checks Bake worker dispatch and capture helper cancellation and cleanup. | passed | 00:00.96 | 1 |
| `//products/perceptual-grade-next-blender/tests:package` | Checks extension ZIP contents, proof coverage, and runtime import boundaries. | passed | 00:00.83 | 1 |
| `//products/perceptual-grade-next-blender/tests:architecture` | Checks component dependencies and verifies portable preparation can run without Blender. | passed | 00:00.82 | 1 |
| `//products/perceptual-grade-next-blender/tests:technical_report_audit` | Checks technical report chapters and links to implementation and test evidence. | passed | 00:00.63 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_preparation` | Checks preparation scheduling and replacement of outdated requests. | passed | 00:00.59 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_resources` | Checks resource ownership, validation, and retention for undo. | passed | 00:00.57 | 1 |
| `//products/perceptual-grade-next-blender/tests:gate_policy` | Checks numerical admission limits and the conditions for HDR-based exceptions. | passed | 00:00.54 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_gesture` | Checks drag activation, observer handoff, release, and undo ownership. | passed | 00:00.37 | 1 |
| `//products/perceptual-grade-next-blender/tests:install_workspace` | Checks installation into a workspace and safe replacement of the existing extension. | passed | 00:00.29 | 1 |
| `//products/perceptual-grade-next-blender/tests:vectorscope_latency` | Checks timing evidence for cold and warm Vectorscope updates. | passed | 00:00.20 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler` | Checks shared work priorities, dependency promotion, coalescing, yielding, and startup and recovery admission. | passed | 00:00.19 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bank_publication` | Checks parameter image staging, bank switching, and rollback. | passed | 00:00.18 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_node` | Checks Grade node readiness, failure states, and Grade Stack transitions. | passed | 00:00.18 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_helper` | Checks helper process startup, job admission, cancellation, and shutdown deadlines. | passed | 00:00.17 | 1 |
| `//products/perceptual-grade-next-blender/tests:scheduler_render` | Checks synchronous exact render preflight dispatch, capture preemption, and scheduler admission. | passed | 00:00.17 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_coverage` | Checks that proof evidence covers every shipped policy module. | passed | 00:00.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_render_preflight` | Checks render admission against the requested scene, frame, and published Grade signature. | passed | 00:00.16 | 1 |
| `//products/perceptual-grade-next-blender/tests:policy_bake` | Checks bake request admission, artifact activation, and live output selection. | passed | 00:00.16 | 1 |
