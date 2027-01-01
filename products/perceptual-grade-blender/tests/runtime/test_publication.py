"""Host admission for image publication, isolated from Blender imports."""

import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import zipfile


class PublicationGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-publication-")
        root = Path(cls.directory.name)
        package = root / "grade_publication_test"
        package.mkdir()
        resource = files("tests.perceptual_grade_blender") / "extension.zip"
        with zipfile.ZipFile(resource) as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))
        cls.module = importlib.import_module("grade_publication_test.runtime.publication")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "grade_publication_test" or name.startswith("grade_publication_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def host(self, *, jobs=(), locked=False, modal=()):
        operators = [SimpleNamespace(bl_idname=name) for name in modal]
        window = SimpleNamespace(modal_operators=operators)
        manager = SimpleNamespace(is_interface_locked=locked, windows=[window])
        running = set(jobs)
        bpy = SimpleNamespace(
            data=SimpleNamespace(window_managers=[manager]),
            app=SimpleNamespace(is_job_running=lambda name: name in running),
        )
        return bpy, running, manager

    def gate(self, **kwargs):
        bpy, running, manager = self.host(**kwargs)
        return self.module.PublicationGate(bpy), running, manager

    def publish(self, gate, ticket, scene_identity, frame, subframe,
                signature="grade-frame"):
        effects = gate.publish_render_preflight(
            ticket, scene_identity=scene_identity, frame=frame,
            subframe=subframe, signature=signature,
            published_signature=signature, inventory_complete=True, bindings_verified=True,
        )
        self.assertEqual(effects.action, "release")

    def test_admits_one_nonreentrant_main_thread_commit(self):
        gate, _running, _manager = self.gate()
        self.assertFalse(gate.blocked())
        with gate.commit():
            self.assertTrue(gate.blocked())
            with self.assertRaisesRegex(self.module.PublicationDeferred, "already active"):
                with gate.commit():
                    self.fail("nested publication was admitted")
        self.assertFalse(gate.blocked())

    def test_reset_receipt_tracks_new_host_callbacks(self):
        gate, _running, _manager = self.gate()
        epoch = gate.reset()
        self.assertTrue(gate.quiescent_since(epoch))

        with gate.callback():
            self.assertFalse(gate.quiescent_since(epoch))

        self.assertFalse(gate.quiescent_since(epoch))
        epoch = gate.reset()
        gate.evaluation_started("render", 17)
        self.assertFalse(gate.quiescent_since(epoch))

    def test_reset_receipt_cannot_release_with_a_new_ticket_or_writer(self):
        gate, _, _ = self.gate()
        epoch = gate.reset()
        with gate.commit():
            self.assertFalse(gate.quiescent_since(epoch))
            with self.assertRaises(self.module.PublicationDeferred):
                gate.reset()
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertFalse(gate.quiescent_since(epoch))
        replacement = gate.reset()
        self.assertTrue(ticket._finished.is_set())
        self.assertFalse(gate.quiescent_since(epoch))
        with patch.object(gate, "_activity_reason", side_effect=AssertionError("unexpected probe")):
            self.assertTrue(gate.quiescent_since(replacement))

    def test_defers_for_jobs_interface_lock_and_modal_bake_readers(self):
        for job in self.module.JOBS:
            with self.subTest(job=job):
                gate, _running, _manager = self.gate(jobs=(job,))
                self.assertIn(job, gate.reason())

        gate, _running, _manager = self.gate(locked=True)
        self.assertIn("interface is locked", gate.reason())

        for operator in self.module.MODAL_READERS:
            with self.subTest(operator=operator):
                gate, _running, _manager = self.gate(modal=(operator,))
                self.assertIn("bake operation", gate.reason())

    def test_graph_reconciliation_joins_publication_but_defers_during_render(self):
        gate, _running, _manager = self.gate()
        with gate.commit():
            with gate.graph_commit():
                self.assertTrue(gate.blocked())
        gate.evaluation_started("render", 17)
        with self.assertRaises(self.module.PublicationDeferred):
            with gate.graph_commit():
                self.fail("Graph mutation raced an active render")
        ticket = gate.request_render_preflight(17, 1, "0x0.0p+0")
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket):
            with gate.graph_commit():
                self.publish(gate, ticket, 17, 1, float(0.0).hex())
        gate.evaluation_finished("render", 17)
        with gate.graph_commit():
            pass

    def test_graph_join_excludes_evaluation_that_outlives_its_callback(self):
        gate, _, _ = self.gate()
        with gate.commit():
            with gate.callback():
                gate.evaluation_started("compositor", 11)
            with self.assertRaisesRegex(self.module.PublicationDeferred, "evaluation is active"):
                with gate.graph_commit():
                    self.fail("a nested graph publication raced the compositor")
            self.assertFalse(gate.retirement_allowed())
            gate.evaluation_finished("compositor", 11)
            with gate.graph_commit():
                self.assertTrue(gate.blocked())
        self.assertFalse(gate.blocked())

    def test_graph_join_rechecks_native_readers_and_incomplete_observations(self):
        bpy, running, _ = self.host()
        gate = self.module.PublicationGate(bpy)
        with gate.commit():
            running.add("OBJECT_BAKE")
            with self.assertRaisesRegex(self.module.PublicationDeferred, "OBJECT_BAKE"):
                with gate.graph_commit():
                    self.fail("a nested graph publication ignored an image bake")
            running.clear()
            for probe in (Mock(return_value=None), Mock(side_effect=ReferenceError("stale RNA"))):
                with patch.object(bpy.app, "is_job_running", probe):
                    with self.assertRaisesRegex(self.module.PublicationDeferred, "Could not inspect"):
                        with gate.graph_commit():
                            self.fail("a nested publication treated unknown activity as idle")
                    self.assertFalse(gate.retirement_allowed())
                    self.assertFalse(gate.quiescent())
            with gate.graph_commit():
                self.assertTrue(gate.retirement_allowed())

    def test_transient_callback_invalidates_unlocked_inspection(self):
        gate, _, _ = self.gate()

        def callback_during_probe(**_kwargs):
            self.assertFalse(gate._lock.locked())
            with gate.callback():
                pass

        with gate.commit():
            with patch.object(gate, "_activity_reason", side_effect=callback_during_probe):
                with self.assertRaisesRegex(self.module.PublicationDeferred, "changed"):
                    with gate.graph_commit():
                        self.fail("the graph join reused an older inspection")
                self.assertFalse(gate.retirement_allowed())
        with patch.object(gate, "_activity_reason", side_effect=callback_during_probe):
            self.assertTrue(gate.blocked())
            with self.assertRaisesRegex(self.module.PublicationDeferred, "changed"):
                gate.reset()
        self.assertFalse(gate.blocked())

    def test_graph_join_requires_confirmed_writer(self):
        gate, _, _ = self.gate()
        inspections = []

        def probe(**_kwargs):
            inspections.append(gate._committing)
            if gate._committing:
                with self.assertRaises(self.module.PublicationDeferred):
                    with gate.graph_commit():
                        self.fail("joined an unconfirmed reservation")
                with gate.callback():
                    pass

        with patch.object(gate, "_activity_reason", side_effect=probe):
            with self.assertRaisesRegex(self.module.PublicationDeferred, "changed"):
                with gate.commit():
                    self.fail("a stale reservation admitted the writer")
        self.assertEqual(inspections, [False, True])
        self.assertFalse(gate.blocked())

    def test_gate_requires_matching_policy_effects(self):
        gate, _, _ = self.gate()
        epoch = gate.reset()
        policy = self.module.publication
        decide = policy.step

        def withhold(state, event):
            return decide(state, event)[0], policy.Effects()

        with patch.object(policy, "step", side_effect=withhold):
            self.assertTrue(gate.blocked())
            self.assertFalse(gate.quiescent_since(epoch))
            with self.assertRaises(self.module.PublicationDeferred):
                with gate.commit():
                    self.fail("opened a publication without an effect")
            with self.assertRaises(self.module.PublicationDeferred):
                gate.reset()
        self.assertTrue(gate.quiescent_since(epoch))
        with gate.commit():
            with patch.object(policy, "step", side_effect=withhold):
                self.assertFalse(gate.retirement_allowed())
                with self.assertRaises(self.module.PublicationDeferred):
                    with gate.graph_commit():
                        self.fail("joined a publication without an effect")
        self.assertFalse(gate.blocked())

    def test_callback_and_paired_evaluation_fence_image_writes(self):
        gate, _running, _manager = self.gate()
        gate.evaluation_started("render", 17)
        gate.evaluation_started("render", 17)
        gate.evaluation_finished("render", 17)
        self.assertIn("evaluation is active", gate.reason())
        with gate.callback():
            gate.evaluation_finished("render", 17)
            self.assertIn("native callback", gate.reason())
            with self.assertRaises(self.module.PublicationDeferred):
                with gate.commit():
                    self.fail("publication from a native callback was admitted")
        self.assertFalse(gate.blocked())

    def test_unmatched_finish_does_not_release_another_evaluation(self):
        gate, _running, _manager = self.gate()
        gate.evaluation_started("compositor", 11)
        self.assertTrue(gate.evaluation_active("compositor", 11))
        self.assertFalse(gate.evaluation_active("compositor", 12))
        self.assertFalse(gate.evaluation_active("render", 11))
        gate.evaluation_finished("compositor", 12)
        self.assertTrue(gate.blocked())
        self.assertTrue(gate.evaluation_active("compositor", 11))
        gate.evaluation_finished("compositor", 11)
        self.assertFalse(gate.evaluation_active("compositor", 11))
        self.assertFalse(gate.blocked())

    def test_evaluation_active_waits_for_every_matching_receipt(self):
        gate, _running, _manager = self.gate()
        gate.evaluation_started("render", 11)
        gate.evaluation_started("render", 11)
        self.assertTrue(gate.evaluation_active("render", 11))
        gate.evaluation_finished("render", 11)
        self.assertTrue(gate.evaluation_active("render", 11))
        gate.evaluation_finished("render", 11)
        self.assertFalse(gate.evaluation_active("render", 11))

    def test_commit_rechecks_jobs_after_initial_admission(self):
        observations = iter((False, True, False))
        bpy, _running, _manager = self.host()
        bpy.app.is_job_running = lambda name: next(observations, True) if name == "RENDER" else False
        gate = self.module.PublicationGate(bpy)
        with self.assertRaisesRegex(self.module.PublicationDeferred, "RENDER"):
            with gate.commit():
                self.fail("newly active render was not noticed")
        self.assertFalse(gate.blocked())

    def test_worker_thread_is_rejected_before_blender_is_inspected(self):
        class Unreadable:
            @property
            def data(self):
                raise AssertionError("worker thread inspected Blender data")

            @property
            def app(self):
                raise AssertionError("worker thread inspected Blender jobs")

        gate = self.module.PublicationGate(Unreadable())
        reasons = []
        worker = threading.Thread(target=lambda: reasons.append(gate.reason()))
        worker.start()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(reasons), 1)
        self.assertIn("main thread", reasons[0])

    def test_receipts_capture_plain_generations_and_monotonic_epochs(self):
        gate, _running, _manager = self.gate()
        snapshot = {27: 4, 28: 6}
        first = gate.evaluation_started("compositor", 11, snapshot=snapshot)
        snapshot[27] = 5
        self.assertEqual(gate.current_compositor(), (11, first))
        self.assertIsNone(gate.evaluation_finished("compositor", 12))
        receipt = gate.evaluation_finished("compositor", 11, successful=False)
        self.assertEqual((receipt.kind, receipt.identity, receipt.epoch),
                         ("compositor", 11, first))
        self.assertEqual(receipt.snapshot, ((27, 4), (28, 6)))
        self.assertFalse(receipt.successful)
        gate.reset()
        second = gate.evaluation_started("compositor", 11)
        self.assertGreater(second, first)
        with self.assertRaises(TypeError):
            gate.evaluation_started("compositor", 12, snapshot={27: object()})
        self.assertEqual(gate.current_compositor(), (11, second))

    def test_worker_render_waits_for_exact_main_thread_preflight(self):
        gate, running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        tickets = []
        submitted = threading.Event()
        results = []

        def callback():
            ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
            tickets.append(ticket)
            submitted.set()
            self._wait(ticket, results)

        worker = threading.Thread(target=callback)
        worker.start()
        self.assertTrue(submitted.wait(5))
        ticket, = tickets

        self.assertFalse(ticket._finished.is_set())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket):
            self.assertTrue(gate._committing)
            self.assertFalse(ticket._finished.is_set())
            self.assertFalse(gate.quiescent())
            self.assertTrue(gate.retirement_allowed())
            self.publish(gate, ticket, 17, 1, float(0.0).hex())
        worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [None])
        self.assertTrue(ticket._finished.is_set())
        self.assertFalse(gate._committing)
        gate.evaluation_finished("render", 17)
        running.clear()

    def test_retirement_needs_entered_preflight_and_retains_reader_exclusions(self):
        gate, running, manager = self.gate(jobs=("RENDER",), locked=True)
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertFalse(gate.retirement_allowed())
        self.assertIs(gate.take_render_preflight(), ticket)
        self.assertFalse(gate.retirement_allowed())
        with gate.render_preflight(ticket):
            self.assertTrue(gate.retirement_allowed())
            with gate.callback():
                self.assertFalse(gate.retirement_allowed())
            running.add("SHADER_COMPILATION")
            self.assertFalse(gate.retirement_allowed())
            running.remove("SHADER_COMPILATION")
            gate.evaluation_started("compositor", 11)
            self.assertFalse(gate.retirement_allowed())
            gate.evaluation_finished("compositor", 11)
            self.assertTrue(gate.retirement_allowed())
            self.publish(gate, ticket, 17, 1, float(0.0).hex())
        self.assertFalse(gate.retirement_allowed())
        gate.evaluation_finished("render", 17)
        running.clear()
        manager.is_interface_locked = False
        with gate.commit():
            self.assertTrue(gate.retirement_allowed())

    def test_preflight_graph_join_rechecks_native_jobs_and_exact_authority(self):
        gate, running, _ = self.gate(jobs=("RENDER",), locked=True)
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket):
            with gate.graph_commit():
                self.assertTrue(gate.retirement_allowed())
            running.add("RENDER_PREVIEW")
            with self.assertRaisesRegex(self.module.PublicationDeferred, "RENDER_PREVIEW"):
                with gate.graph_commit():
                    self.fail("preflight exempted a second job")
            with self.assertRaisesRegex(self.module.PublicationDeferred, "RENDER_PREVIEW"):
                gate.require_render_preflight(ticket)
            running.remove("RENDER_PREVIEW")
            with patch.object(gate, "_activity_reason",
                              side_effect=lambda **kw: gate.invalidate_render_preflights()):
                with self.assertRaises(self.module.PublicationDeferred):
                    with gate.graph_commit():
                        self.fail("joined after the ticket was invalidated during inspection")
            self.assertFalse(gate.retirement_allowed())
        self.assertTrue(ticket.failure_authorized)
        gate.evaluation_finished("render", 17)

    @staticmethod
    def _wait(ticket, results):
        try:
            ticket.wait()
        except BaseException as error:
            results.append(error)
        else:
            results.append(None)

    def test_wrong_ticket_cannot_complete_or_release_active_ticket(self):
        gate, running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        first = gate.request_render_preflight(17, 1, float(0.0).hex())
        second = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), first)

        with self.assertRaisesRegex(self.module.PublicationDeferred, "not active"):
            with gate.render_preflight(second):
                self.fail("a queued ticket was treated as the active ticket")

        self.assertFalse(first._finished.is_set())
        self.assertFalse(second._finished.is_set())
        self.assertIsNone(gate.take_render_preflight())
        with gate.render_preflight(first):
            with self.assertRaises(self.module.PublicationDeferred):
                self.publish(gate, second, 17, 1, float(0.0).hex())
            self.publish(gate, first, 17, 1, float(0.0).hex())
        self.assertTrue(first._finished.is_set())
        self.assertIs(gate.take_render_preflight(), second)
        with gate.render_preflight(second):
            self.publish(gate, second, 17, 1, float(0.0).hex())
        self.assertTrue(second._finished.is_set())
        gate.evaluation_finished("render", 17)
        running.clear()

    def test_inline_preflight_claims_its_exact_ticket(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        subframe = float(0.0).hex()
        earlier = gate.request_render_preflight(17, 1, subframe)
        inline = gate.request_render_preflight(17, 1, subframe)

        self.assertIs(gate.take_render_preflight(inline), inline)
        self.assertIsNone(gate.take_render_preflight(earlier))
        with gate.render_preflight(inline):
            self.publish(gate, inline, 17, 1, subframe)
        self.assertTrue(inline._finished.is_set())
        self.assertIs(gate.take_render_preflight(), earlier)
        with gate.render_preflight(earlier):
            self.publish(gate, earlier, 17, 1, subframe)
        gate.evaluation_finished("render", 17)
        self.assertFalse(gate.has_render_preflight)

    def test_preflight_rejects_another_render_job_or_identity(self):
        gate, running, _manager = self.gate(jobs=("RENDER", "RENDER_PREVIEW"))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaisesRegex(self.module.PublicationDeferred, "one expected"):
            with gate.render_preflight(ticket):
                self.fail("two active render jobs were treated as one expected job")
        self.assertTrue(ticket._finished.is_set())
        self.assertIn("one expected", str(ticket._error))
        gate.evaluation_finished("render", 17)
        running.clear()

        gate, running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(99, 1, float(0.0).hex())
        self.assertTrue(ticket.failure_authorized)
        self.assertIs(gate.take_render_preflight(), ticket)
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        self.assertIsInstance(ticket._error, self.module.PublicationDeferred)
        self.assertFalse(gate.has_render_preflight)
        gate.evaluation_finished("render", 17)
        running.clear()

    def test_preflight_failure_wakes_worker_and_lifecycle_reset_cancels_waiter(self):
        gate, running, manager = self.gate(jobs=("RENDER",))
        epoch = gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertEqual(ticket.lease_epoch, epoch)
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        self.assertIs(gate.take_render_preflight(), ticket)
        manager.windows[0].modal_operators.append(
            SimpleNamespace(bl_idname="OBJECT_OT_bake_image"))
        with self.assertRaisesRegex(self.module.PublicationDeferred, "bake operation") as raised:
            with gate.render_preflight(ticket):
                self.fail("preflight ignored an image bake reader")
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], self.module.PublicationDeferred)
        self.assertIs(results[0], raised.exception)
        self.assertEqual(str(results[0]), ticket.state.error)

        manager.windows[0].modal_operators.clear()
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        results.clear()
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        manager.is_interface_locked = True
        with self.assertRaisesRegex(self.module.PublicationDeferred, "interface is locked"):
            gate.reset()
        self.assertFalse(ticket._finished.is_set())
        running.clear()
        manager.is_interface_locked = False
        gate.evaluation_finished("render", 17)
        gate.reset()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], self.module.PublicationDeferred)
        self.assertFalse(gate.has_render_preflight)

    def test_direct_main_thread_render_uses_scope_without_waiting(self):
        gate, _running, _manager = self.gate()
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket):
            self.publish(gate, ticket, 17, 1, float(0.0).hex())
        self.assertTrue(ticket._finished.is_set())
        self.assertIsNone(ticket._error)
        with self.assertRaisesRegex(RuntimeError, "main thread cannot wait"):
            ticket.wait()
        gate.evaluation_finished("render", 17)

    def test_lifecycle_invalidation_fences_old_tickets_without_clearing_render_lease(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        subframe = float(0.0).hex()
        stale = gate.request_render_preflight(17, 1, subframe)
        gate.invalidate_render_preflights()
        self.assertTrue(stale.failure_authorized)
        self.assertFalse(stale._finished.is_set())

        recovered = gate.request_render_preflight(17, 1, subframe)
        self.assertIs(gate.take_render_preflight(), stale)
        self.assertTrue(gate.finish_render_preflight_failure(stale))
        self.assertIs(gate.take_render_preflight(), recovered)
        with gate.render_preflight(recovered):
            self.publish(gate, recovered, 17, 1, subframe)
        self.assertTrue(recovered._finished.is_set())
        self.assertIsNone(recovered._error)
        gate.evaluation_finished("render", 17)

    def test_terminal_failure_waits_for_host_fail_closed_before_worker_release(self):
        gate, _running, _manager = self.gate(jobs=("RENDER", "OBJECT_BAKE"))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaisesRegex(self.module.PublicationDeferred, "OBJECT_BAKE"):
            with gate.render_preflight(ticket, deliver_failure=False):
                self.fail("a conflicting bake job was admitted")
        self.assertTrue(ticket.failure_authorized)
        self.assertFalse(ticket._finished.is_set())
        self.assertIs(gate._preflight_active, ticket)
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], self.module.PublicationDeferred)
        self.assertFalse(gate.has_render_preflight)
        gate.evaluation_finished("render", 17)

    def test_incomplete_inventory_needs_revocation_before_delivery(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket, deliver_failure=False):
            effects = gate.publish_render_preflight(
                ticket, scene_identity=17, frame=1, subframe=float(0.0).hex(),
                signature="partial", published_signature="partial", inventory_complete=False,
                bindings_verified=True,
            )
            self.assertEqual(effects.action, "fail")
        self.assertFalse(ticket._finished.is_set())
        revoke = Mock()
        gate.reconcile_render_failure(ticket, revoke)
        revoke.assert_called_once_with(gate, ticket)
        self.assertTrue(ticket._finished.is_set())
        gate.evaluation_finished("render", 17)

    def test_observed_subframe_change_fails_before_delivery(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket, deliver_failure=False):
            effects = gate.publish_render_preflight(
                ticket, scene_identity=17, frame=1, subframe=float(0.5).hex(),
                signature="grade-frame", published_signature="grade-frame", inventory_complete=True,
                bindings_verified=True,
            )
            self.assertEqual(effects.action, "fail")

        self.assertTrue(ticket.failure_authorized)
        self.assertFalse(ticket._finished.is_set())
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        self.assertTrue(ticket._finished.is_set())
        self.assertIsInstance(ticket._error, RuntimeError)
        self.assertEqual(str(ticket._error), ticket.state.error)
        self.assertFalse(gate.has_render_preflight)
        gate.evaluation_finished("render", 17)

    def test_publication_rechecks_exclusive_render_lease(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)

        with self.assertRaisesRegex(self.module.PublicationDeferred, "Another native"):
            with gate.render_preflight(ticket):
                with gate.callback():
                    gate.evaluation_started("compositor", 88)
                self.publish(gate, ticket, 17, 1, float(0.0).hex())

        self.assertTrue(ticket.failure_authorized)
        self.assertTrue(ticket._finished.is_set())
        self.assertIsInstance(ticket._error, self.module.PublicationDeferred)
        self.assertTrue(gate.evaluation_active("compositor", 88))
        gate.evaluation_finished("compositor", 88)
        gate.evaluation_finished("render", 17)

    def test_render_termination_invalidates_and_wakes_active_ticket(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        gate.evaluation_finished("render", 17, successful=False)
        worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], self.module.PublicationDeferred)
        self.assertIn("cancelled", str(results[0]))
        self.assertTrue(ticket._finished.is_set())
        self.assertTrue(ticket.failure_authorized)
        self.assertFalse(gate.has_render_preflight)

    def test_cancelled_render_ticket_cannot_join_replacement_lease(self):
        gate, _running, _manager = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()

        gate.evaluation_started("render", 17)
        gate.evaluation_finished("render", 17, successful=False)
        worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], self.module.PublicationDeferred)
        self.assertIn("cancelled", str(results[0]))
        self.assertFalse(gate.has_render_preflight)
        self.assertTrue(gate.evaluation_active("render", 17))
        successor = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), successor)
        with gate.render_preflight(successor):
            self.publish(gate, successor, 17, 1, float(0.0).hex())
        self.assertIsNone(successor._error)
        gate.evaluation_finished("render", 17)

    def test_deferred_worker_preflight_keeps_waiter_blocked_until_reader_retires(self):
        gate, running, _manager = self.gate(jobs=("RENDER", "SHADER_COMPILATION"))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaisesRegex(self.module.PublicationDeferred, "SHADER_COMPILATION"):
            with gate.render_preflight(ticket, defer=True):
                self.fail("preflight ignored shader compilation")
        self.assertFalse(ticket._finished.is_set())
        self.assertTrue(gate.has_render_preflight)
        running.remove("SHADER_COMPILATION")
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket, defer=True):
            self.publish(gate, ticket, 17, 1, float(0.0).hex())
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [None])
        gate.evaluation_finished("render", 17)

    def test_failed_admission_after_entry_never_requeues_a_terminal_worker(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaises(self.module.PublicationDeferred):
            with gate.render_preflight(ticket, defer=True, deliver_failure=False):
                raise self.module.PublicationDeferred("after entry")
        self.assertTrue(gate.render_failure_current(ticket))
        self.assertFalse(ticket._finished.is_set())
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        self.assertFalse(gate.finish_render_preflight_failure(ticket))
        self.assertFalse(gate.has_render_preflight)

    def test_failed_ticket_rechecks_readers_and_still_wakes_worker_on_conflict(self):
        for conflict in ("tracked", "native"):
            with self.subTest(conflict=conflict):
                gate, running, _ = self.gate(jobs=("RENDER",))
                gate.evaluation_started("render", 17)
                ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
                self.assertIs(gate.take_render_preflight(), ticket)
                gate.fail_render_preflight(ticket, RuntimeError("preflight failed"))
                if conflict == "tracked":
                    gate.evaluation_started("compositor", 21)
                else:
                    running.add("OBJECT_BAKE")
                revoke = Mock()
                with self.assertRaises(self.module.PublicationDeferred):
                    gate.reconcile_render_failure(ticket, revoke)
                revoke.assert_not_called()
                self.assertTrue(ticket._finished.is_set())
                self.assertFalse(gate.has_render_preflight)
                self.assertEqual(ticket.state.error, "preflight failed")

    def test_revocation_scope_only_allows_graph_writes_for_the_parked_ticket(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        gate.fail_render_preflight(ticket, RuntimeError("inline dispatch failed"))
        writes = []

        def revoke(owner, failed):
            self.assertTrue(owner.render_failure_current(failed))
            with owner.graph_commit():
                writes.append(failed)
            with self.assertRaises(self.module.PublicationDeferred):
                owner.require_render_preflight(failed)
            owner.evaluation_started("compositor", 21)
            with self.assertRaises(self.module.PublicationDeferred):
                with owner.graph_commit():
                    self.fail("a second reader began during revocation")

        gate.reconcile_render_failure(ticket, revoke)
        self.assertEqual(writes, [ticket])
        self.assertTrue(ticket._finished.is_set())
        self.assertFalse(gate.has_render_preflight)

    def test_error_formatting_and_revocation_run_outside_gate_lock(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)

        class HostError(RuntimeError):
            def __str__(self):
                return "locked" if gate._lock.locked() else "host failure"

        def revoke(owner, failed):
            self.assertIs(owner, gate)
            self.assertIs(failed, ticket)
            self.assertFalse(gate._lock.locked())
            self.assertFalse(ticket._finished.is_set())
            raise RuntimeError("revocation failed")

        with self.assertRaises(HostError):
            with gate.render_preflight(ticket, deliver_failure=False):
                raise HostError()
        self.assertEqual(ticket.state.error, "host failure")
        with self.assertRaisesRegex(RuntimeError, "revocation failed"):
            gate.reconcile_render_failure(ticket, revoke)
        self.assertTrue(ticket._finished.is_set())
        self.assertFalse(gate.has_render_preflight)

    def test_an_overlapping_same_scene_render_can_only_defer_a_waiting_worker(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        gate.evaluation_started("render", 17)
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaises(self.module.PublicationDeferred):
            with gate.render_preflight(ticket, defer=True):
                self.fail("overlapping renders shared one preflight")
        self.assertEqual(ticket.state.phase, "waiting")
        self.assertFalse(ticket._finished.is_set())
        gate.evaluation_finished("render", 17, successful=False)
        self.assertTrue(ticket._finished.is_set())
        self.assertFalse(gate.render_failure_current(ticket))
        self.assertFalse(gate.has_render_preflight)
        self.assertTrue(gate.evaluation_active("render", 17))

    def test_gate_needs_effects_to_claim_publish_revoke_and_signal(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        policy = self.module.render_preflight
        with patch.object(policy, "ticket_effect", return_value=policy.Effects()):
            self.assertIsNone(gate.take_render_preflight())
            self.assertTrue(gate.has_render_preflight)
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket, deliver_failure=False):
            with patch.object(policy, "ticket_effect", return_value=policy.Effects()):
                with self.assertRaises(self.module.PublicationDeferred):
                    self.publish(gate, ticket, 17, 1, float(0.0).hex())
                self.assertEqual(ticket.state.phase, "waiting")
        self.assertTrue(gate.render_failure_current(ticket))
        with patch.object(policy, "ticket_effect", return_value=policy.Effects()):
            self.assertFalse(gate.render_failure_current(ticket))
            gate.reconcile_render_failure(ticket, lambda *_: self.fail("unauthorized revocation"))
            self.assertFalse(gate.finish_render_preflight_failure(ticket))
            self.assertFalse(ticket._finished.is_set())
            self.assertTrue(gate.has_render_preflight)
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        self.assertTrue(ticket._finished.is_set())

    def test_cancellation_during_preparation_blocks_writes_to_replacement(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with patch.object(ticket._finished, "set", wraps=ticket._finished.set) as notify:
            with gate.render_preflight(ticket, defer=True, deliver_failure=False):
                gate.evaluation_finished("render", 17, successful=False)
                gate.evaluation_started("render", 17)
                replacement = gate.request_render_preflight(17, 1, float(0.0).hex())
                self.assertIsNone(gate.take_render_preflight())
                self.assertFalse(gate.render_failure_current(ticket))
                with self.assertRaises(self.module.PublicationDeferred):
                    with gate.graph_commit():
                        self.fail("detached preflight authorized a graph write")
                with self.assertRaises(self.module.PublicationDeferred):
                    self.publish(gate, ticket, 17, 1, float(0.0).hex())
            self.assertFalse(gate.finish_render_preflight_failure(ticket))
            notify.assert_called_once_with()
        self.assertIs(gate.take_render_preflight(), replacement)
        with gate.render_preflight(replacement):
            self.publish(gate, replacement, 17, 1, float(0.0).hex())
        self.assertFalse(gate.has_render_preflight)

    def test_lifecycle_during_native_inspection_prevents_entry_and_revocation(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)

        def invalidate(**_kwargs):
            gate.invalidate_render_preflights()

        with patch.object(gate, "_activity_reason", side_effect=invalidate):
            with self.assertRaises(self.module.PublicationDeferred):
                with gate.render_preflight(ticket, defer=True, deliver_failure=False):
                    self.fail("entered a stale preflight after host inspection")
        self.assertFalse(gate.render_failure_current(ticket))
        self.assertTrue(gate.finish_render_preflight_failure(ticket))
        self.assertFalse(gate.has_render_preflight)

    def test_lifecycle_during_native_inspection_prevents_publication(self):
        gate, _, _ = self.gate(jobs=("RENDER",))
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket, deliver_failure=False):
            with patch.object(gate, "_activity_reason",
                              side_effect=lambda **kw: gate.invalidate_render_preflights()):
                with self.assertRaises(self.module.PublicationDeferred):
                    self.publish(gate, ticket, 17, 1, float(0.0).hex())
            self.assertFalse(gate.retirement_allowed())
        self.assertFalse(gate.render_failure_current(ticket))
        self.assertTrue(gate.finish_render_preflight_failure(ticket))

    def test_preflight_only_exempts_expected_render_not_compositor_or_failures(self):
        gate, running, manager = self.gate(jobs=("RENDER",), locked=True)
        gate.evaluation_started("render", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with gate.render_preflight(ticket):
            self.publish(gate, ticket, 17, 1, float(0.0).hex())
        self.assertIsNone(ticket._error)

        gate.evaluation_started("compositor", 17)
        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        with self.assertRaisesRegex(self.module.PublicationDeferred, "Another native"):
            with gate.render_preflight(ticket):
                self.fail("render preflight exempted an overlapping compositor")
        gate.evaluation_finished("compositor", 17)

        ticket = gate.request_render_preflight(17, 1, float(0.0).hex())
        self.assertIs(gate.take_render_preflight(), ticket)
        failure = ValueError("exact preparation failed")
        results = []
        worker = threading.Thread(target=lambda: self._wait(ticket, results))
        worker.start()
        with self.assertRaisesRegex(ValueError, "exact preparation failed"):
            with gate.render_preflight(ticket):
                raise failure
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [failure])
        self.assertIs(ticket._error, failure)
        self.assertFalse(gate._committing)
        self.assertFalse(gate.has_render_preflight)
        gate.evaluation_finished("render", 17)
        running.clear()
        manager.is_interface_locked = False


if __name__ == "__main__":
    unittest.main()
