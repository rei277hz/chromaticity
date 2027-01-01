"""Review scheduled handoffs and native writes even outside a policy directory."""

import ast
from collections import Counter
from importlib.resources import files
import unittest


# Each row identifies a production consumer and the precise operations it owns.
# Scheduler submissions include their callback. Rewiring an existing task is a
# reviewable change even when the number of submissions stays the same.
GRADE = "features/grade/host"
BAKE = "features/bake/controller"
PLOT = "features/vectorscope/runtime"
PROBE = "host/timing_recording"
PREP = "runtime/preparation"

BOUNDARIES = (
    ("application.shutdown_failure_retains_exact_owner", "runtime/test_lifecycle", {
        "application": "_apply:timer:_scheduler_timer _schedule_shutdown_retry:timer:_shutdown_retry",
        GRADE: "_register_handlers:register_handlers _register_host_timer:timer:callback",
        PROBE: "register:register_handlers _start_compositor_recording:register_handlers",
    }),
    ("lifecycle.superseded_timer_preserves_new_recovery", "runtime/test_lifecycle", {
        GRADE: "_set_lifecycle_phase:submit:_undo_redo_reconcile_tick "
               "_set_lifecycle_phase:timer:_undo_redo_reconcile_tick",
    }),
    ("lifecycle.startup_requires_both_verified_passes", "installed/animation_runner", {
        GRADE: "_register:submit:_startup_reconcile_tick _register:timer:_startup_reconcile_tick "
               "_register:ready:_startup_task_ready _startup_reconcile_tick:_finish_startup_reconciliation",
    }),
    ("render_preflight.entry_and_publication_require_exclusive_current_ticket", "runtime/test_scheduler_render", {
        GRADE: "_register:timer:_render_preflight_tick _render_pre:submit:_service_render_preflight "
               "observe_scheduled_work:submit:_advance_render_preflight",
    }),
    ("reconciliation.acknowledgement_requires_delivery", "installed/runner", {
        GRADE: "observe_scheduled_work:submit:_advance_reader_reconciliation",
    }),
    ("preparation.frame_release_requires_grade_and_bake", "installed/animation_runner", {
        GRADE: "_register:timer:_frame_reconcile_tick observe_scheduled_work:submit:_advance_frame_reconciliation "
               "_handle_preparation_completions:_reconcile_pending_frames_in_scope "
               "_reconcile_pending_frames:_reconcile_pending_frames_in_scope "
               "_reconcile_pending_frames_in_scope:_reconcile_evaluated_frame",
    }),
    ("preparation_failure.only_admitted_turn_protects", "runtime/test_preparation_runtime", {
        GRADE: "observe_scheduled_work:submit:_deliver_preparation_failure",
    }),
    ("preparation.successor_waits_for_frame_and_receipt", "runtime/test_preparation_runtime", {
        GRADE: "_ensure_timer:timer:_preparation_tick _ensure_consistency_task:submit:_advance_preparation "
               "_ensure_consistency_task:ready:_preparation_turn_ready _ensure_consistency_task:on_pause:request_yield "
               "_ensure_consistency_task:on_error:_retry_preparation "
               "_ensure_consistency_task:promotion_satisfied:_stack_preview_current "
               "_ensure_consistency_task:receipt_ready:has_receipt_for",
        PREP: "_schedule_locked:call_soon_threadsafe _consume_locked:create_task "
              "_prepare:create_task _finish_host_work:call_soon_threadsafe",
    }),
    ("preparation.only_the_live_recipient_can_apply", "installed/runner", {
        GRADE: "_consume_effects:_schedule_preparation _consume_effects:_submit_preparation "
               "_start_scheduled_preparation:_submit_preparation _submit_preparation:request "
               "_publish_pending_preparations:_handle_preparation_result",
    }),
    ("host_preparation.release_requires_confirmed_retirement", "runtime/test_preparation_runtime", {
        PREP: "_pump_host:create_job aclose:create_task close:call_soon_threadsafe",
        "features/grade/preparation_polling": "observe_orphaned_work:submit:_advance_orphaned_work",
    }),
    ("helper.successful_probe_admits_work_with_idle_slot", "runtime/test_helper_runtime", {
        "runtime/capture_helper": "advance:submit advance:submit",
        "features/grade/stack/lut_helper": "advance:submit",
    }),
    ("helper.completion_hands_off_only_to_selected_job", "runtime/test_helper_runtime", {
        "runtime/execution": "_apply:_dispatch _message:_next_queued _message:_next_queued",
    }),
    ("delivery.only_admitted_changed_owner_writes", "installed/runner", {
        GRADE: "observe_scheduled_work:submit:_advance_outputs _apply_output_binding:_write_output_sockets "
               "_apply_output_binding:_write_output_sockets _write_output_sockets:default_value",
    }),
    ("delivery.failed_delivery_restores_owned_binding", "runtime/test_grade_transactions", {
        GRADE: "_deliver_reader:_record_compositor_bindings notify:_tag_compositor_outputs "
               "_apply_output_binding:_deliver_reader _apply_inspection_effect:_deliver_reader "
               "_install_stack_reader:_deliver_reader",
    }),
    ("delivery.adoption_checks_the_existing_reader", "runtime/test_grade_transactions", {
        GRADE: "_publish_compositor_binding:_deliver_reader",
    }),
    ("delivery.rejected_or_superseded_stack_never_swaps", "installed/runner", {
        GRADE: "install:_replace_node_kernel",
    }),
    ("lifecycle.fallback_requires_current_admitted_demand", "installed/animation_runner", {
        GRADE: "observe_scheduled_work:submit:_advance_fallbacks _apply_output_kernel:_replace_node_kernel",
    }),
    ("bank_publication.selector_change_requires_clean_staging_receipt", "runtime/test_parameter_publication", {
        GRADE: "_set_parameter_selector:default_value _set_parameter_selector:default_value",
        "features/grade/publisher": "select:set_parameter_selector restore_selector:set_parameter_selector "
                                    "select:replace_node_kernel restore_selector:replace_node_kernel "
                                    "deliver:tag_compositor_outputs deliver:record_compositor_bindings",
    }),
    ("node.only_current_admitted_inspection_can_write", "installed/runner", {
        GRADE: "_schedule_inspections:submit:_retry_inspections _schedule_inspections:timer:_retry_inspections "
               "write:default_value",
    }),
    ("gesture.deferred_finish_supersedes_handoff", "installed/gesture_undo_runner", {
        GRADE: "_ensure_gesture_router_timer:timer:_gesture_router_tick "
               "_consume_gesture_effects:timer:_deferred_gesture_tick",
    }),
    ("gesture.evaluated_values_cannot_replace_authored_keys", "installed/animation_runner", {
        GRADE: "_keyframe_gesture:_insert_node_keyframes",
    }),
    ("gesture.keyframe_sequence_requires_verified_binding", "installed/animation_runner", {
        GRADE: "_insert_node_keyframes:keyframe_insert _insert_node_keyframes:insert_recorded",
    }),
    ("gesture.reset_needs_final_readback", "installed/animation_runner", {
        GRADE: "_reset_controls:_apply_reset _restore_gesture:_restore_reset",
    }),
    ("bake.start_requires_current_snapshot", "runtime/test_bake_manager", {
        "features/bake/manager": "_freeze:freeze_snapshot _start_next:create_job",
        BAKE: "ensure_timer:timer:timer_callback _update_jobs_schedule:submit:_scheduler_jobs_advance "
              "_update_jobs_schedule:on_pause:_scheduler_pause _update_jobs_schedule:on_error:_scheduler_jobs_error",
    }),
    ("bake.reader_write_requires_ownership", "installed/bake_runner", {
        BAKE: "_schedule_reconciliations:submit:_scheduler_reconcile_advance "
              "_schedule_reconciliations:on_error:_scheduler_reconcile_error",
        GRADE: "_ensure_bake_wrapper:_replace_node_kernel",
        "features/bake/graph": "select_branch:default_value install:node_tree",
    }),
    ("bake.rollback_preserves_each_reader_warning", "runtime/test_bake_manager", {
        BAKE: "_publish:_capture_tracking _rollback:_restore_tracking _rollback:_restore_tracking "
              "_restore_tracking:_persist_source_change _tag_readers:_persist_source_change",
    }),
    ("bake.source_warning_retains_nested_edits", "runtime/test_bake_manager", {
        BAKE: "_consume_source_changes:_persist_source_change invalidate_source:_consume_source_changes "
              "flush_source_invalidations:_consume_source_changes reconcile_in_scope:_consume_source_changes",
    }),
    ("bake.source_invalidation_requires_tracked_receipt", "runtime/test_bake_manager", {
        BAKE: "observed_signature:_persist_source_change",
    }),
    ("capture_ownership.failed_cancellation_retries", "runtime/test_bake_manager", {
        BAKE: "_scheduler_pause:submit:_retry_capture_cancellation",
        PLOT: "_ensure_retirement:submit:_retire_paused_capture",
    }),
    ("vectorscope_scope.handoff_requires_both_receipts", "runtime/test_vectorscope", {
        PLOT: "_start:snapshot_scope _start:create_job _submit_scheduler_task:submit:_advance_scheduled_with_resource "
              "_submit_scheduler_task:on_pause:_pause_scheduled _submit_scheduler_task:on_error:_scheduled_error "
              "_submit_scheduler_task:ready:_task_ready",
    }),
    ("vectorscope_scope.only_finished_cached_analysis_can_share_preview", "runtime/test_vectorscope", {
        PLOT: "_submit_scheduler_task:collect_plot:_collect_cached_analysis",
    }),
    ("vectorscope_scope.refresh_can_only_reserve_the_current_cached_drag", "runtime/test_vectorscope", {
        "features/vectorscope/ui": "_refresh_editors:dispatch_cached_drag",
        PLOT: "dispatch_cached_drag:dispatch_cached_plot:_start_cached_drag",
    }),
    ("vectorscope.drag_preview_requires_live_cached_worker", "runtime/test_vectorscope", {
        PLOT: "display_state:_drag_preview _drag_preview:preview_allowed",
    }),
    ("vectorscope_scope.publication_requires_live_epoch_or_matching_pin", "runtime/test_vectorscope", {
        PLOT: "_begin_analysis:submit",
        "features/vectorscope/ui": "_ensure_timer:timer:_tick",
    }),
    ("compositor_probe.lease_requires_verified_restoration", "installed/timing_recording_runner", {
        PROBE: "start:timer:timer _configure_phase:_release_wrapper_lease _restore:_release_wrapper_lease",
    }),
    ("compositor_probe.probe_links_survive_only_a_verified_same_branch", "installed/timing_recording_runner", {
        PROBE: "_configure_phase:_acquire_compositor_probe_wrapper_lease",
        GRADE: "_select_bake_branch:synchronize",
    }),
    ("compositor_probe.discard_requires_confirmed_displacement", "installed/timing_recording_runner", {
        PROBE: "_consume_effects:_release_wrapper_lease",
    }),
    ("resources.disposal_fences_before_detach", "runtime/test_grade_transactions", {
        GRADE: "detach:node_tree",
    }),
    # Native copying and connection restoration preserve the source graph.
    # Adapter tests cover Blender topology, which is outside the scalar proof.
    ("bank_publication.reader_writes_require_current_ownership", "installed/runner", {
        GRADE: "_restore_kernel_snapshot:node_tree _restore_node_connections:default_value "
               "copy:node_tree copy:node_tree copy:node_tree copy:node_tree",
    }),
)

CALLS = {
    "create_job", "freeze_snapshot", "snapshot_scope", "create_task", "call_soon_threadsafe",
    "_submit_preparation", "_schedule_preparation", "_handle_preparation_result", "_next_queued",
    "_finish_startup_reconciliation", "_reconcile_pending_frames_in_scope", "_reconcile_evaluated_frame",
    "_apply_reset", "_restore_reset", "_capture_tracking", "_restore_tracking",
    "_persist_source_change", "_consume_source_changes",
    "_deliver_reader", "_replace_node_kernel", "_write_output_sockets", "_record_compositor_bindings",
    "_acquire_compositor_probe_wrapper_lease", "_tag_compositor_outputs", "_release_wrapper_lease", "_insert_node_keyframes",
    "replace_node_kernel", "set_parameter_selector", "record_compositor_bindings",
    "tag_compositor_outputs", "keyframe_insert", "register_handlers", "dispatch_cached_drag",
    "_drag_preview", "preview_allowed",
}


def name(expr):
    if isinstance(expr, ast.IfExp):
        return name(expr.body)
    if isinstance(expr, ast.BoolOp):
        return name(expr.values[0])
    if isinstance(expr, ast.Lambda):
        return name(expr.body)
    if isinstance(expr, ast.Call):
        return name(expr.args[0]) if name(expr.func) == "partial" else name(expr.func)
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ast.unparse(expr)


def boundaries(module, source):
    edges = Counter()

    def visit(node, caller):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            caller = node.name
        if isinstance(node, ast.Call):
            operation = name(node.func)
            if operation == "submit":
                target = ast.unparse(node.func)
                if target.endswith(("scheduler.submit", "coordinator.submit")):
                    callbacks = {arg.arg: arg.value for arg in node.keywords}
                    advance = node.args[2] if len(node.args) > 2 else callbacks["advance"]
                    operation += ":" + name(advance)
                    for field in ("ready", "on_pause", "on_error", "promotion_satisfied", "receipt_ready",
                                  "collect_plot"):
                        if field in callbacks:
                            edges[(module, f"{caller}:{field}:{name(callbacks[field])}")] += 1
            elif operation == "dispatch_cached_plot":
                operation += ":" + name(node.args[2])
            elif operation == "insert" and ast.unparse(node.func).endswith(".keyframe_points.insert"):
                operation = "insert_recorded"
            elif operation == "_dispatch" and module == "runtime/execution":
                operation = "_dispatch"
            elif ast.unparse(node.func) == "bake_graph.synchronize":
                operation = "synchronize"
            elif ast.unparse(node.func) == "_preparation_runtime.request":
                operation = "request"
            elif operation in ("append", "remove") and ".handlers." in ast.unparse(node.func):
                operation = "direct_handler"
            elif operation == "ensure_timer" and ast.unparse(node.func) not in ("self.ensure_timer", "_bake.ensure_timer"):
                operation = "timer:" + name(node.args[1])
            elif operation == "_register_host_timer":
                operation = "timer:" + name(node.args[0])
            elif operation == "register" and ast.unparse(node.func).endswith("timers.register"):
                if module == "host/callbacks" and caller == "ensure_timer":
                    return
                operation = "direct_timer"
            elif operation not in CALLS:
                operation = None
            if operation:
                edges[(module, caller + ":" + operation)] += 1
        # Offline template generation and isolated helper scene copies do not
        # publish the user's live graph.
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                and node.attr in ("node_tree", "default_value") and not module.startswith("kernel/")
                and module not in ("features/bake/worker", "features/vectorscope/capture")):
            edges[(module, caller + ":" + node.attr)] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, caller)

    visit(ast.parse(source), "<module>")
    return edges


class PolicyBoundaryTests(unittest.TestCase):
    def test_reviewed_boundaries_match_the_product(self):
        root = files("tests.perceptual_grade_blender")
        sources = root / "boundary_sources"
        tree = ast.parse((sources / "proofs/inventory.bzl").read_text())
        inventory = ast.literal_eval(next(item.value for item in tree.body if isinstance(item, ast.Assign)))
        expected = Counter()
        for proof, evidence, entries in BOUNDARIES:
            target, claim = proof.split(".")
            self.assertIn(claim, inventory[target]["properties"])
            self.assertTrue((root / "boundary_tests" / (evidence + ".py")).is_file(), evidence)
            for module, operations in entries.items():
                expected.update((module, edge) for edge in operations.split())
        actual = Counter()
        src = sources / "src"
        for path in src.rglob("*.py"):
            module = path.relative_to(src).with_suffix("").as_posix()
            actual.update(boundaries(module, path.read_text()))
        self.assertFalse(actual - expected, f"Unreviewed boundaries: {actual - expected}")
        self.assertFalse(expected - actual, f"Retired boundaries: {expected - actual}")

    def test_new_callback_and_native_bypass_are_visible(self):
        sample = ("def edit():\n    scheduler.submit(key, 'plot', lambda: other())\n"
                  "    socket.default_value = 1\n    bpy.app.timers.register(edit)\n"
                  "    bpy.app.handlers.load_post.append(edit)\n")
        self.assertEqual(boundaries("example", sample), Counter({
            ("example", "edit:submit:other"): 1,
            ("example", "edit:default_value"): 1,
            ("example", "edit:direct_timer"): 1,
            ("example", "edit:direct_handler"): 1,
        }))
