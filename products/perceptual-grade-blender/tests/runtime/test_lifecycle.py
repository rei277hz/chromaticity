"""Exercise lifecycle admission and retries against the installed coordinator."""

from contextlib import contextmanager, nullcontext
import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="grade-lifecycle-")
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        package = root / "grade_lifecycle_test"
        package.mkdir()
        with zipfile.ZipFile(
                files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))

        def clear_imports():
            sys.path.remove(str(root))
            for name in tuple(sys.modules):
                if name == package.name or name.startswith(package.name + "."):
                    del sys.modules[name]

        cls.addClassCleanup(clear_imports)
        cls.lifecycle = importlib.import_module(package.name + ".runtime.lifecycle")
        cls.inventory = importlib.import_module(package.name + ".features.grade.inventory")

    def setUp(self):
        self.phases = []
        self.coordinator = self.lifecycle.LifecycleCoordinator(self.phases.append)

    def reconcile(self, release, inventory, fail_closed, **operations):
        callbacks = dict(
            invalidate=Mock(), commit=nullcontext,
            observe=Mock(return_value=(self.lifecycle.Changes(), True)),
            refresh=Mock(), publish=Mock(return_value=self.lifecycle.Changes()),
            pending=Mock(return_value=False), bake=Mock(),
        )
        callbacks.update(operations)
        return self.coordinator.reconcile(
            release=release, inventory=inventory, fail_closed=fail_closed, **callbacks)

    def replace_host_data(self):
        self.coordinator.begin(())
        self.coordinator.finish(Mock())

    def test_fence_precedes_cleanup_and_stays_through_repair(self):
        coordinator = self.coordinator

        def cleanup():
            self.assertTrue(coordinator.changing)
            self.assertTrue(coordinator.reset_pending)
            self.assertFalse(coordinator.admits(None))

        self.assertEqual(coordinator.begin((cleanup,)), ())
        release, repair, fail_closed = Mock(), Mock(), Mock()
        self.assertEqual(self.reconcile(release, repair, fail_closed), 0.02)
        release.assert_not_called()
        repair.assert_not_called()
        fail_closed.assert_not_called()

        invalidate = Mock(side_effect=cleanup)
        coordinator.finish(invalidate)
        invalidate.assert_called_once_with()
        permit = None

        def repair_outputs(recovery):
            nonlocal permit
            permit = recovery
            release.assert_called_once_with()
            self.assertFalse(coordinator.changing)
            self.assertTrue(coordinator.reset_pending)
            self.assertFalse(coordinator.admits(None))
            self.assertTrue(coordinator.admits(recovery, 41))
            return True

        self.assertIsNone(self.reconcile(release, repair_outputs, fail_closed))
        self.assertFalse(coordinator.reset_pending)
        self.assertTrue(coordinator.admits(None))
        self.assertFalse(coordinator.admits(permit))
        fail_closed.assert_not_called()

    def test_deferred_resource_release_preserves_the_fence(self):
        self.replace_host_data()
        coordinator = self.coordinator
        release = Mock(side_effect=self.lifecycle.PublicationDeferred("native reader"))
        repair, fail_closed = Mock(), Mock()

        self.assertEqual(self.reconcile(release, repair, fail_closed), 0.02)
        self.assertTrue(coordinator.reset_pending)
        repair.assert_not_called()
        fail_closed.assert_not_called()

    def test_failed_repair_authorizes_error_output_and_retries(self):
        self.replace_host_data()
        coordinator = self.coordinator
        error = RuntimeError("repair stopped before reconciling outputs")
        release = Mock()
        repair = Mock(side_effect=(error, True))
        observed = []

        def fail_closed(failure, recovery):
            self.assertTrue(coordinator.reset_pending)
            self.assertFalse(coordinator.admits(None))
            self.assertTrue(coordinator.admits(recovery))
            observed.append((failure, recovery))

        self.assertEqual(self.reconcile(release, repair, fail_closed), 0.2)
        self.assertTrue(coordinator.reset_pending)
        (actual, permit), = observed
        self.assertIs(actual, error)
        self.assertFalse(coordinator.admits(permit))
        self.assertIsNone(self.reconcile(release, repair, fail_closed))
        self.assertFalse(coordinator.reset_pending)

    def test_error_output_needs_a_fresh_admission_after_repair(self):
        self.replace_host_data()
        entries = []
        inside = []

        @contextmanager
        def commit():
            entries.append(True)
            if len(entries) == 2:
                raise self.lifecycle.PublicationDeferred("compositor started during failure")
            inside.append(True)
            try:
                yield
            finally:
                inside.pop()

        repair = Mock(side_effect=RuntimeError("repair failed"))
        protect = Mock(side_effect=lambda *_: self.assertTrue(inside))
        self.assertEqual(self.reconcile(Mock(), repair, protect, commit=commit), 0.02)
        protect.assert_not_called()
        self.assertTrue(self.coordinator.reset_pending)
        self.assertEqual(self.reconcile(Mock(), repair, protect, commit=commit), 0.2)
        protect.assert_called_once()
        self.assertEqual(len(entries), 4)
        self.assertFalse(inside)

    def test_failed_error_output_keeps_the_fence(self):
        self.replace_host_data()
        coordinator = self.coordinator
        release = Mock()
        repair = Mock(side_effect=RuntimeError("repair failed"))
        fail_closed = Mock(side_effect=RuntimeError("error output failed"))

        with self.assertRaisesRegex(RuntimeError, "error output failed"):
            self.reconcile(release, repair, fail_closed)
        self.assertTrue(coordinator.reset_pending)
        self.assertFalse(coordinator.admits(None))
        self.assertIsNone(self.reconcile(release, Mock(return_value=True), Mock()))

    def test_render_permit_is_scoped_to_its_nodes_and_expires(self):
        self.replace_host_data()
        coordinator = self.coordinator
        release, repair, fail_closed = Mock(), Mock(), Mock()

        with coordinator.render_recovery((41, 42)) as permit:
            self.assertTrue(coordinator.admits(permit, 41))
            self.assertTrue(coordinator.admits(permit, 42))
            self.assertFalse(coordinator.admits(permit, 43))
            self.assertFalse(coordinator.admits(None, 41))
            self.assertEqual(self.reconcile(release, repair, fail_closed), 0.02)
            release.assert_not_called()
            repair.assert_not_called()
            fail_closed.assert_not_called()

        self.assertFalse(coordinator.admits(permit, 41))
        self.assertTrue(coordinator.reset_pending)

    def test_new_lifecycle_rejects_completion_from_superseded_repair(self):
        self.replace_host_data()
        coordinator = self.coordinator

        def repair_outputs(recovery):
            self.assertTrue(coordinator.admits(recovery))
            self.replace_host_data()
            self.assertFalse(coordinator.admits(recovery))

        release, fail_closed = Mock(), Mock()
        self.assertEqual(self.reconcile(release, repair_outputs, fail_closed), 0.02)
        self.assertTrue(coordinator.reset_pending)
        fail_closed.assert_not_called()
        self.assertIsNone(self.reconcile(release, Mock(return_value=True), fail_closed))

    def test_reentrant_undo_cannot_authorize_old_render_pointers(self):
        self.replace_host_data()

        def pointers():
            yield 41
            self.replace_host_data()
            yield 42

        with self.assertRaises(self.lifecycle.PublicationDeferred):
            with self.coordinator.render_recovery(pointers()):
                self.fail("A superseded inventory received a new generation's permit")
        self.assertTrue(self.coordinator.reset_pending)

    def test_new_lifecycle_during_bake_skips_verification_and_reopening(self):
        self.replace_host_data()
        failure = Mock()
        observe = Mock(return_value=(self.lifecycle.Changes(), True))
        self.assertEqual(self.reconcile(
            Mock(), Mock(return_value=True), failure, observe=observe, bake=self.replace_host_data), 0.02)
        self.assertEqual(observe.call_count, 1)
        failure.assert_not_called()
        self.assertNotIn("ready", self.phases)
        self.assertIsNone(self.reconcile(Mock(), Mock(return_value=True), failure))

    def test_failed_invalidation_blocks_render_and_retries_from_scheduler(self):
        coordinator = self.coordinator
        coordinator.begin(())
        invalidate = Mock(side_effect=(RuntimeError("busy"), RuntimeError("busy"), None))
        coordinator.finish(invalidate)
        self.assertEqual(self.phases, ["changing", "recovering"])
        release = Mock()
        self.assertEqual(self.reconcile(release, Mock(return_value=True), Mock(), invalidate=invalidate), 0.2)
        self.assertTrue(coordinator.changing)
        release.assert_not_called()
        with self.assertRaises(self.lifecycle.PublicationDeferred):
            with coordinator.render_recovery((1,)):
                self.fail("Render used IDs before invalidation")
        self.assertIsNone(self.reconcile(release, Mock(return_value=True), Mock(), invalidate=invalidate))
        self.assertEqual(invalidate.call_count, 3)
        self.assertEqual(self.phases[-1], "ready")

    def test_reentrant_invalidation_does_not_advance_new_scheduler_generation(self):
        coordinator = self.coordinator
        coordinator.begin(())
        coordinator.finish(lambda: coordinator.begin(()))
        self.assertTrue(coordinator.changing)
        self.assertEqual(self.phases, ["changing", "changing"])
        coordinator.finish(Mock())
        self.assertEqual(self.phases[-1], "recovering")

    def test_inspect_and_verify_refresh_drift_without_reinventoring(self):
        self.replace_host_data()
        changes = self.lifecycle.Changes
        inventory, refresh, bake = Mock(return_value=True), Mock(), Mock()
        publish = Mock(return_value=changes())
        observe = Mock(side_effect=(
            (changes((1,)), False),
            (changes(), False), (changes((2,), (1,)), False),
            (changes(), False), (changes(), True),
        ))
        for expected in (0.02, 0.02, None):
            self.assertEqual(self.reconcile(
                Mock(), inventory, Mock(), observe=observe, refresh=refresh,
                publish=publish, bake=bake), expected)
        self.assertEqual(inventory.call_count, 1)
        self.assertEqual([call.args[0] for call in refresh.call_args_list],
                         [changes((1,)), changes((2,), (1,))])
        self.assertEqual(publish.call_count, 2)
        self.assertEqual(bake.call_count, 2)
        self.assertEqual(self.phases, ["changing", "recovering", "ready"])

    def test_partial_observations_preserve_owners_and_retry(self):
        self.replace_host_data()
        inventory = Mock(side_effect=(None, object(), False, True))
        changes = self.lifecycle.Changes
        refresh, failure, bake = Mock(), Mock(), Mock()
        publish = Mock(return_value=changes())
        observe = Mock(side_effect=(
            (None, False),
            (changes(), False), (None, True),
            (changes(), False), (changes(), True),
        ))
        for expected_calls in (0, 0, 0, 0, 1, 2):
            delay = self.reconcile(
                Mock(), inventory, failure, observe=observe, refresh=refresh,
                publish=publish, bake=bake)
            self.assertEqual(delay, None if expected_calls == 2 else 0.02)
            self.assertEqual(publish.call_count, expected_calls)
            self.assertEqual(bake.call_count, expected_calls)
            self.assertEqual(self.coordinator.reset_pending, expected_calls != 2)
        refresh.assert_not_called()
        failure.assert_not_called()
        self.assertEqual(inventory.call_count, 4)

    def test_empty_and_partial_inventories_are_distinct(self):
        inventory = self.inventory
        namespace = types.SimpleNamespace
        is_output = lambda node: getattr(node, "grade", False)
        self.assertEqual(inventory.global_inventory(namespace(node_groups=[]), is_output).require(), ())
        self.assertEqual(inventory.scene_inventory(namespace(), is_output).require(), ())

        class Unreadable:
            def as_pointer(self):
                return 3

            @property
            def nodes(self):
                raise ReferenceError("Tree being replaced")

        tree = Unreadable()
        a = namespace(grade=True, as_pointer=lambda: 1)
        b = namespace(grade=True, as_pointer=lambda: 2, id_data=tree)
        root = namespace(as_pointer=lambda: 4, nodes=[a, namespace(node_tree=tree)])
        data = namespace(node_groups=[root, tree])
        scene = namespace(compositing_node_group=root)
        for scan in (inventory.global_inventory(data, is_output),
                     inventory.scene_inventory(scene, is_output),
                     inventory.scene_inventory(scene, is_output)):
            self.assertEqual(scan.nodes, (a,))
            self.assertFalse(scan.complete)
            with self.assertRaises(self.lifecycle.PublicationDeferred):
                scan.require()
        failure = inventory.scene_inventory(scene, is_output, known=(b,))
        self.assertEqual(failure.nodes, (a, b))
        self.assertFalse(failure.complete)
        root.nodes[1].node_tree = types.SimpleNamespace(as_pointer=lambda: 5, nodes=[b])
        self.assertEqual(inventory.scene_inventory(scene, is_output).require(), (a, b))

    def test_inventory_requires_policy_authorization_even_on_an_empty_scan(self):
        scan = self.inventory.Inventory((), ())
        policy = self.lifecycle.policy
        with self.assertRaises(self.lifecycle.PublicationDeferred):
            scan.require(same_generation=False)
        with patch.object(policy, "inventory_effect", return_value=policy.Effects()):
            with self.assertRaises(self.lifecycle.PublicationDeferred):
                scan.require()

    def test_invalid_stack_entry_keeps_prior_shared_membership(self):
        registry = self.inventory.OutputRegistry()
        first = types.SimpleNamespace(as_pointer=lambda: 1)
        second = types.SimpleNamespace(as_pointer=lambda: 2)
        registry.index(first, (10, 10), (20, 21))
        registry.index(second, (10,), ())
        with self.assertRaises(ReferenceError):
            registry.index(first, (30,), (0,))
        self.assertEqual(registry.consumers[10], {1: first, 2: second})
        self.assertEqual(registry.entry_owners[21], (1, first))
        registry.discard(1)
        self.assertEqual(registry.consumers[10], {2: second})
        registry.discard(2)
        self.assertFalse(registry.consumers)

    def test_empty_queues_do_not_substitute_for_live_verification(self):
        self.replace_host_data()
        failure = Mock()
        observe = Mock(return_value=(self.lifecycle.Changes(), False))
        self.assertEqual(self.reconcile(Mock(), Mock(return_value=True), failure, observe=observe), 0.2)
        self.assertTrue(self.coordinator.reset_pending)
        self.assertEqual(failure.call_count, 1)
        self.assertNotIn("ready", self.phases)

    def test_lifecycle_effect_denial_prevents_host_operations(self):
        self.replace_host_data()
        policy = self.lifecycle.policy
        original = policy.step
        for deny in ("release", "inventory", "publish", "bake"):
            def suppress(state, event):
                updated, effects = original(state, event)
                if effects.action == deny:
                    return state, policy.Effects(retry_ms=20)
                return updated, effects

            with self.subTest(effect=deny), patch.object(policy, "step", suppress):
                release, inventory, bake = Mock(), Mock(return_value=True), Mock()
                publish = Mock(return_value=self.lifecycle.Changes())
                self.assertEqual(self.reconcile(
                    release, inventory, Mock(), publish=publish, bake=bake), 0.02)
                {"release": release, "inventory": inventory,
                 "publish": publish, "bake": bake}[deny].assert_not_called()
                self.assertTrue(self.coordinator.reset_pending)


class _Timers:
    def __init__(self):
        self.callbacks = set()

    def is_registered(self, callback):
        return callback in self.callbacks

    def register(self, callback, **_kwargs):
        self.callbacks.add(callback)

    def unregister(self, callback):
        self.callbacks.remove(callback)


class AddonShutdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="grade-addon-lifecycle-")
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        package = root / "grade_addon_lifecycle_test"
        package.mkdir()
        with zipfile.ZipFile(
                files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))

        def clear_imports():
            sys.path.remove(str(root))
            for name in tuple(sys.modules):
                if name == package.name or name.startswith(package.name + "."):
                    del sys.modules[name]

        cls.addClassCleanup(clear_imports)
        cls.application = importlib.import_module(package.name + ".application")
        cls.vectorscope_module_name = package.name + ".features.vectorscope"

    def make_runtime(self, events, scope):
        runtime = self.application.AddonRuntime(types.SimpleNamespace(
            app=types.SimpleNamespace(timers=_Timers()),
        ))
        runtime.grade = types.SimpleNamespace(
            close_admission=lambda: events.append("grade.close_admission"),
            unregister=lambda: events.append("grade.unregister"),
        )
        runtime.bake = types.SimpleNamespace(
            begin_shutdown=lambda: events.append("bake.begin_shutdown"),
            finish_shutdown=lambda: events.append("bake.finish_shutdown"),
            stop_timer=lambda: events.append("bake.stop_timer"),
        )
        runtime.capture_helper = types.SimpleNamespace(
            close=lambda: events.append("capture.close"),
        )
        module = types.ModuleType(self.vectorscope_module_name)
        module.ui = scope
        return runtime, module

    def test_startup_failure_owns_bake_before_registration_returns(self):
        events = []
        scope = types.SimpleNamespace(begin_shutdown=Mock(), finish_shutdown=Mock(), unregister=Mock())
        runtime, module = self.make_runtime(events, scope)
        bake = runtime.bake
        runtime.bake = None
        runtime.grade.registration_cleanup_needed = lambda: False
        runtime.grade.bake_controller_handle = lambda: bake
        runtime.grade.register_bake = Mock(side_effect=RuntimeError("partially registered"))
        runtime.capture_helper.create_job = Mock()
        apply = runtime._apply

        def start(action):
            if action != "grade":
                apply(action)

        with patch.dict(sys.modules, {self.vectorscope_module_name: module}), \
                patch.object(runtime, "_apply", side_effect=start):
            with self.assertRaisesRegex(RuntimeError, "partially registered"):
                runtime.register()
        self.assertEqual(events, [
            "grade.close_admission", "bake.begin_shutdown", "capture.close",
            "bake.finish_shutdown", "bake.stop_timer", "grade.unregister",
        ])
        self.assertIsNone(runtime.grade)
        runtime._shutdown_retry()
        self.assertEqual(events.count("capture.close"), 1)

    def test_failed_observation_does_not_starve_render_or_viewer_receipts(self):
        events = []
        runtime, _ = self.make_runtime(events, None)
        runtime.scheduler.set_phase("ready")
        runtime.scheduler.submit("render", "render", lambda: events.append("render"))
        runtime.grade.observe_scheduled_work = Mock(side_effect=RuntimeError("unreadable"))
        runtime.grade.collect_viewer_receipts = lambda: events.append("viewer")
        runtime._scheduler_tick()
        self.assertEqual(events, ["render", "viewer"])
        runtime.grade.collect_viewer_receipts = Mock(side_effect=RuntimeError("disposed"))
        self.assertGreater(runtime._scheduler_tick(), 0)

    def test_cleanup_failure_retries_all_feature_teardown(self):
        events = []
        scope = types.SimpleNamespace(
            begin_shutdown=lambda: events.append("scope.begin_shutdown"),
            finish_shutdown=lambda: events.append("scope.finish_shutdown"),
            unregister=Mock(side_effect=(RuntimeError("draw handler still active"), None)),
        )
        runtime, module = self.make_runtime(events, scope)

        with patch.dict(sys.modules, {self.vectorscope_module_name: module}):
            with self.assertRaisesRegex(RuntimeError, "draw handler still active"):
                runtime.unregister()
            self.assertEqual(runtime._shutdown_phase, "feature_teardown")
            self.assertIn(runtime._shutdown_retry, runtime.callbacks.bpy.app.timers.callbacks)
            self.assertIsNone(runtime._shutdown_retry())

        self.assertEqual(scope.unregister.call_count, 2)
        self.assertEqual(events[0:6], [
            "grade.close_admission",
            "bake.begin_shutdown",
            "scope.begin_shutdown",
            "capture.close",
            "bake.finish_shutdown",
            "scope.finish_shutdown",
        ])
        self.assertEqual(events.count("grade.close_admission"), 1)
        self.assertEqual(events.count("bake.begin_shutdown"), 1)
        self.assertEqual(events.count("scope.begin_shutdown"), 1)
        self.assertIsNone(runtime.grade)
        self.assertIsNone(runtime.bake)
        self.assertIsNone(runtime._shutdown_phase)

    def test_capture_retry_resumes_after_completed_admission(self):
        events = []
        scope = types.SimpleNamespace(
            begin_shutdown=lambda: events.append("scope.begin_shutdown"),
            finish_shutdown=lambda: events.append("scope.finish_shutdown"),
            unregister=lambda: events.append("scope.unregister"),
        )
        runtime, module = self.make_runtime(events, scope)
        capture_helper = runtime.capture_helper
        grade = runtime.grade
        grade.close_admission = Mock(
            side_effect=lambda: events.append("grade.close_admission")
        )
        runtime.capture_helper.close = Mock(
            side_effect=(RuntimeError("capture helper is still active"), None)
        )

        with patch.dict(sys.modules, {self.vectorscope_module_name: module}):
            with self.assertRaisesRegex(RuntimeError, "capture helper is still active"):
                runtime.unregister()
            self.assertEqual(runtime._shutdown_phase, "capture_retirement")
            self.assertIn(runtime._shutdown_retry, runtime.callbacks.bpy.app.timers.callbacks)
            self.assertIsNone(runtime._shutdown_retry())

        grade.close_admission.assert_called_once_with()
        capture_helper.close.assert_called_with()
        self.assertEqual(events.count("bake.begin_shutdown"), 1)
        self.assertEqual(events.count("scope.begin_shutdown"), 1)
        self.assertIsNone(runtime._shutdown_phase)
        self.assertIsNone(runtime.grade)

    def test_admission_failure_schedules_retry_before_other_features_start(self):
        events = []
        scope = types.SimpleNamespace(
            begin_shutdown=lambda: events.append("scope.begin_shutdown"),
            finish_shutdown=lambda: events.append("scope.finish_shutdown"),
            unregister=lambda: events.append("scope.unregister"),
        )
        runtime, module = self.make_runtime(events, scope)
        runtime.grade.close_admission = Mock(
            side_effect=(RuntimeError("publication gate is busy"), None)
        )
        grade = runtime.grade

        with patch.dict(sys.modules, {self.vectorscope_module_name: module}):
            with self.assertRaisesRegex(RuntimeError, "publication gate is busy"):
                runtime.unregister()
            self.assertEqual(runtime._shutdown_phase, "grade_admission")
            self.assertIn(runtime._shutdown_retry, runtime.callbacks.bpy.app.timers.callbacks)
            self.assertIsNone(runtime._shutdown_retry())

        self.assertEqual(grade.close_admission.call_count, 2)
        self.assertEqual(events.count("bake.begin_shutdown"), 1)
        self.assertEqual(events.count("scope.begin_shutdown"), 1)
        self.assertIsNone(runtime.grade)
        self.assertIsNone(runtime._shutdown_phase)
