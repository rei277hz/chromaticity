"""Bake admission, cancellation, and publication with controlled native owners."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import importlib
from importlib.resources import files
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np


class Job:
    def __init__(self, inputs):
        self.result = {"request_signature": inputs["route"]["request_signature"]}
        self.cancel_calls = 0
        self.finished = False

    def advance(self):
        return self.result if self.finished else None

    def retired(self):
        return self.finished

    def cancel(self):
        self.cancel_calls += 1


class PauseJob(Job):
    def __init__(self, inputs):
        super().__init__(inputs)
        self.cancelled = False

    def advance(self):
        if self.cancelled:
            return CancelledError("cooperative pause")
        return super().advance()

    def cancel(self):
        super().cancel()
        self.cancelled = True
        self.finished = True


class Backend:
    def __init__(self):
        self.jobs = []
        self.close_calls = 0

    def create_job(self, inputs):
        job = Job(inputs)
        self.jobs.append(job)
        return job

    def close(self):
        self.close_calls += 1
        for job in self.jobs:
            job.finished = True


class BakeManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-bake-manager-")
        package = Path(cls.directory.name) / "bake_manager_test"
        package.mkdir()
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, cls.directory.name)
        cls.module = importlib.import_module("bake_manager_test.features.bake.manager")
        cls.ownership = importlib.import_module("bake_manager_test.policy.capture_ownership")
        cls.scheduler = importlib.import_module("bake_manager_test.runtime.scheduler").WorkScheduler
        cls.controller = importlib.import_module("bake_manager_test.features.bake.controller")
        cls.worker = importlib.import_module("bake_manager_test.features.bake.worker")
        cls.capture_host = importlib.import_module("bake_manager_test.runtime.capture_host")
        cls.capture_snapshot = importlib.import_module("bake_manager_test.runtime.capture_snapshot")
        cls.capture_images = importlib.import_module("bake_manager_test.runtime.capture_images")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "bake_manager_test" or name.startswith("bake_manager_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def setUp(self):
        self.backend = Backend()
        self.signatures = {}
        self.events = []
        self.busy = False
        self.admitted = False
        self.admission_attempts = 0
        self.snapshots = tempfile.TemporaryDirectory(prefix="bake-manager-snapshots-")
        self.addCleanup(self.snapshots.cleanup)
        self.snapshot_serial = 0

        def snapshot(_route):
            self.snapshot_serial += 1
            root = Path(self.snapshots.name) / str(self.snapshot_serial)
            root.mkdir()
            path = root / "snapshot.blend"
            with open(path, "wb") as stream:
                stream.write(b"frozen scene")
            return root, path, []

        self.manager = self.module.BakeManager(
            freeze_snapshot=snapshot, create_job=self.backend.create_job,
        )

    def node(self, number):
        self.signatures[number] = "source-" + str(number)
        return SimpleNamespace(as_pointer=lambda: number)

    def current(self, node, _route):
        return self.signatures.get(node.as_pointer())

    def observe_snapshot(self, node, route):
        return self.current(node, route), True

    @contextmanager
    def admission(self):
        self.admission_attempts += 1
        if self.busy:
            raise self.module.PublicationDeferred("host is rendering")
        self.assertFalse(self.admitted)
        self.admitted = True
        try:
            yield
        finally:
            self.admitted = False

    def request(self, node, **callbacks):
        route = {"request_signature": self.current(node, None),
                 "scene": "Scene", "domain": "IMAGE", "source_revisions": ()}
        publish = callbacks.pop("publish_callback", lambda *_args: self.events.append("publish"))
        callbacks.setdefault("activate_callback", lambda *_args: self.events.append("activate"))
        callbacks.setdefault("rollback_callback", self.rollback)
        callbacks.setdefault("failure_callback", lambda *_args: self.events.append("failure"))
        callbacks.setdefault("publication_context", self.admission)
        callbacks.setdefault("snapshot_observation", self.observe_snapshot)
        self.manager.request(node, route, publish, self.current, **callbacks)
        return self.manager.jobs[node.as_pointer()]

    def rollback(self, *_args):
        self.events.append("rollback")
        return True

    def complete(self, job=None, result=None):
        job = self.backend.jobs[-1] if job is None else job
        job.finished = True
        if result is not None:
            job.result = result
        return self.manager.poll()

    def test_bounds_all_accepted_requests_and_reserves_each_node(self):
        first = self.node(1)
        self.request(first)
        with self.assertRaisesRegex(RuntimeError, "already has"):
            self.request(first)
        for number in range(2, 9):
            self.request(self.node(number))
        with self.assertRaisesRegex(RuntimeError, "queue is full"):
            self.request(self.node(9))
        self.assertEqual(self.snapshot_serial, 8)
        self.manager.cancel_all()
        self.assertFalse(self.manager.jobs)

    def test_request_does_not_scan_snapshot_or_emit_payload_checksum(self):
        node = self.node(1)
        with patch.object(Path, "open", side_effect=AssertionError("payload scan")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("payload scan")):
            entry = self.request(node)
        self.assertNotIn("snapshot_sha256", entry["inputs"])
        self.assertTrue(all("sha256" not in record for record in entry["inputs"]["images"]))

    def test_snapshot_copies_source_pixels_without_checksum_scan(self):
        class Pixels:
            @staticmethod
            def foreach_get(values):
                values.fill(0.25)

        scene = object()
        image = SimpleNamespace(
            name="Source", size=(2, 1), channels=4, pixels=Pixels(),
            source="GENERATED", type="IMAGE", is_float=True,
            colorspace_settings=SimpleNamespace(name="Non-Color"),
            alpha_mode="CHANNEL_PACKED",
        )

        class Libraries:
            @staticmethod
            def write(path, _ids, **_kwargs):
                with open(path, "wb") as stream:
                    stream.write(b"frozen scene")

        data = SimpleNamespace(
            scenes=SimpleNamespace(get=lambda _name: scene),
            materials=SimpleNamespace(get=lambda _name: None),
            worlds=SimpleNamespace(get=lambda _name: None),
            objects=SimpleNamespace(get=lambda _name: None),
            images=(image,),
            libraries=Libraries(),
        )
        with patch.object(Path, "open", side_effect=AssertionError("payload scan")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("payload scan")):
            root, snapshot, records = self.capture_snapshot.freeze_snapshot(SimpleNamespace(data=data), {
                "scene": "Scene", "images": ({"image_key": ("Source", None)},) * 2,
            })
        self.addCleanup(shutil.rmtree, root)
        self.assertTrue(snapshot.is_file())
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["image_key"], ("Source", None))
        self.assertNotIn("sha256", records[0])
        self.assertEqual(np.load(records[0]["pixels_path"], allow_pickle=False).shape,
                         (1, 2, 4))

    def test_worker_opens_snapshot_without_checksum_scan(self):
        root = Path(self.snapshots.name) / "worker-snapshot"
        root.mkdir()
        snapshot = root / "snapshot.blend"
        with open(snapshot, "wb") as stream:
            stream.write(b"frozen scene")

        class Wm:
            @staticmethod
            def open_mainfile(**_kwargs):
                return {"FINISHED"}

        bpy = SimpleNamespace(ops=SimpleNamespace(wm=Wm()))
        with patch.dict(sys.modules, {"bpy": bpy}), \
                patch.object(self.capture_host, "register_snapshot_node_types"), \
                patch.object(self.capture_host, "restore_images") as restore, \
                patch.object(Path, "read_bytes", side_effect=AssertionError("payload scan")):
            self.capture_host.open_snapshot({"snapshot_path": str(snapshot), "images": [],
                                             "route": {"images": []}})
        restore.assert_called_once_with([], [])

    def test_worker_restores_finite_sidecar_without_checksum_scan(self):
        root = Path(self.snapshots.name) / "worker-images"
        root.mkdir()
        payload = root / "pixels.npy"
        np.save(payload, np.full((1, 2, 3), 0.5, dtype=np.float32), allow_pickle=False)
        written = []
        image = SimpleNamespace(
            name="Source", size=(2, 1), channels=3, source="FILE", type="IMAGE",
            is_float=False, use_half_precision=False,
            pixels=SimpleNamespace(foreach_set=lambda values: written.append(values.copy())),
            update=lambda: None, colorspace_settings=SimpleNamespace(name="sRGB"),
            alpha_mode="STRAIGHT",
        )
        source = SimpleNamespace(node_tree=SimpleNamespace(nodes={
            "Texture": SimpleNamespace(bl_idname="ShaderNodeTexImage", image=image),
        }), name="Material")
        bpy = SimpleNamespace(data=SimpleNamespace(images=(image,), materials=(source,)))
        image_key = ("Source", None)
        occurrence = dict(image_key=image_key, owner=("material", ("Material", None)),
                          node_name="Texture", group_path=(), reader_path=())
        record = dict(image_key=image_key, pixels_path=str(payload), width=2, height=1,
                      **self.capture_images.image_format(image))
        with patch.dict(sys.modules, {"bpy": bpy}), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("payload scan")):
            self.capture_host.restore_images([record], (occurrence,))
        np.testing.assert_equal(written[0], np.full(6, 0.5, dtype=np.float32))

        np.save(payload, np.full((1, 2, 3), np.nan, dtype=np.float32), allow_pickle=False)
        with patch.dict(sys.modules, {"bpy": bpy}), \
                self.assertRaisesRegex(ValueError, "nonfinite"):
            self.capture_host.restore_images([record], (occurrence,))

        with patch.dict(sys.modules, {"bpy": bpy}), \
                self.assertRaisesRegex(ValueError, "different Image"):
            source.node_tree.nodes["Texture"].image = SimpleNamespace(name="Source")
            self.capture_host.restore_images([record], (occurrence,))
        self.assertEqual(len(written), 1)

    def test_worker_result_does_not_hash_output_artifact(self):
        root = Path(self.snapshots.name) / "worker-result"
        root.mkdir()

        class Image:
            def __init__(self):
                self.pixels = SimpleNamespace(foreach_set=lambda _values: None)

            def update(self):
                pass

            def save_render(self, path, **_kwargs):
                with open(path, "wb") as stream:
                    stream.write(b"EXR data")

        scene = object()
        bpy = SimpleNamespace(data=SimpleNamespace(
            scenes=SimpleNamespace(get=lambda _name: scene),
            images=SimpleNamespace(remove=lambda _image: None),
        ))
        image = Image()
        with patch.dict(sys.modules, {"bpy": bpy}), \
                patch.object(self.worker, "_new_image", return_value=image), \
                patch.object(self.worker, "configure_linear"), \
                patch.object(Path, "open", side_effect=AssertionError("payload scan")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("payload scan")):
            result = self.worker._result(
                np.ones((1, 2, 4), dtype=np.float32),
                {"artifact_dir": str(root),
                 "route": {"scene": "Scene", "request_signature": "sig"}},
                backend="SHADER",
            )
        self.assertEqual(Path(result["path"]), root / "bake.exr")
        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result, {
            "path": str(root / "bake.exr"),
            "width": 2,
            "height": 1,
            "request_signature": "sig",
            "backend": "SHADER",
            "device": None,
        })

    def test_mismatched_helper_signature_never_publishes(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        self.complete(result={"request_signature": "other"})
        self.assertEqual(self.events, ["failure"])
        self.assertFalse(self.manager.jobs)
        self.assertFalse(entry["root"].exists())

    def test_native_requests_are_serialized_until_the_previous_job_retires(self):
        first = self.request(self.node(1))
        second = self.request(self.node(2))
        self.assertNotEqual(first["inputs"]["artifact_dir"], second["inputs"]["artifact_dir"])
        self.assertNotIn("generation", first["inputs"])
        self.manager.poll()
        self.manager.poll()
        self.assertEqual(len(self.backend.jobs), 1)
        self.complete()
        self.manager.poll()
        self.assertEqual(len(self.backend.jobs), 2)
        self.complete()
        self.assertEqual(self.events, ["publish", "activate", "publish", "activate"])

    def test_deferred_snapshot_waits_for_grade_prerequisite_and_advances_by_phase(self):
        node = self.node(1)
        ready = False
        checks = []

        def prepare(_node, route):
            checks.append(route["request_signature"])
            return ready

        entry = self.manager.request(
            node,
            {"request_signature": "source-1"},
            lambda *_args: self.events.append("publish"),
            self.current, snapshot_observation=self.observe_snapshot,
            prepare_kernels=prepare,
            defer_snapshot=True,
        )
        self.assertIsNone(entry["root"])
        self.assertTrue(self.manager.poll(one_phase=True))
        self.assertIsNone(entry["root"])
        self.assertEqual(checks, ["source-1"])

        ready = True
        self.manager.poll(one_phase=True)
        self.assertIsNone(entry["root"])
        self.manager.poll(one_phase=True)
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.backend.jobs)
        self.manager.poll(one_phase=True)
        self.assertEqual(len(self.backend.jobs), 1)
        self.assertIs(self.manager.active, entry)

    def test_preparation_is_not_a_snapshot_receipt(self):
        node = self.node(1)
        checks = iter([False, True, False, True, True])

        def verify(owner, route):
            self.assertTrue(self.admitted)
            return self.current(owner, route), next(checks)

        entry = self.request(node, defer_snapshot=True, prepare_kernels=lambda *_: True,
                             snapshot_observation=verify)
        for expected_snapshots in (0, 1):
            self.manager.poll(one_phase=True)
            self.assertEqual(entry["state"].phase, "checking")
            self.manager.poll(one_phase=True)
            self.assertEqual(entry["state"].phase, "queued")
            self.assertEqual(self.snapshot_serial, expected_snapshots)
            self.assertIsNone(entry["inputs"])
            self.assertFalse(tuple(Path(self.snapshots.name).iterdir()))
            self.assertFalse(self.backend.jobs)
        self.manager.poll(one_phase=True)
        self.manager.poll(one_phase=True)
        self.assertEqual(entry["state"].phase, "frozen")
        self.assertEqual(self.snapshot_serial, 2)
        self.signatures[1] = "changed"
        self.assertFalse(self.manager.poll(one_phase=True))
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.backend.jobs)

    def test_superseded_freeze_cannot_take_ownership_of_replacement(self):
        node = self.node(1)
        old = self.request(node, defer_snapshot=True, prepare_kernels=lambda *_: True)
        self.manager.poll(one_phase=True)
        original = self.manager.freeze_snapshot

        def replace(route):
            artifact = original(route)
            self.manager.withdraw(1)
            self.request(node, defer_snapshot=True, prepare_kernels=lambda *_: True)
            return artifact

        with patch.object(self.manager, "freeze_snapshot", side_effect=replace):
            self.assertTrue(self.manager.poll(one_phase=True))
        current = self.manager.jobs[1]
        self.assertIsNot(old, current)
        self.assertIsNone(old["inputs"])
        self.assertFalse(tuple(Path(self.snapshots.name).iterdir()))
        self.assertEqual(tuple(self.manager.queue), (current,))
        self.assertFalse(self.backend.jobs)

    def test_unready_request_preserves_image_order_and_allows_independent_work(self):
        first = self.request(self.node(1), defer_snapshot=True, destination_key="shared",
                             prepare_kernels=lambda *_: False)
        conflicting = self.request(self.node(2), destination_key="shared")
        independent = self.request(self.node(3), destination_key="other")
        self.manager.poll(one_phase=True)
        self.manager.poll(one_phase=True)
        self.assertIs(self.manager.active, independent)
        self.assertEqual(tuple(self.manager.queue), (first, conflicting))
        self.assertTrue(self.complete())
        self.manager.withdraw(1)
        self.manager.poll(one_phase=True)
        self.assertIs(self.manager.active, conflicting)

    def test_recovery_does_not_monopolize_scheduler_turns(self):
        first = self.fail_restore(lambda *_: (False, False, False))
        other = self.request(self.node(2))
        self.manager.poll(one_phase=True)
        self.manager.poll(one_phase=True)
        self.assertIs(self.manager.active, other)
        self.assertEqual(self.manager.recoveries(), (first,))
        other["job"].finished = True
        for _ in range(6):
            self.manager.poll(one_phase=True)
        self.assertNotIn(2, self.manager.jobs)
        self.assertEqual(self.manager.recoveries(), (first,))

    def test_plot_preemption_restarts_only_after_helper_retires(self):
        backend = Backend()
        backend.create_job = lambda inputs: self._pause_job(inputs, backend)
        manager = self.module.BakeManager(
            freeze_snapshot=self.manager.freeze_snapshot,
            create_job=backend.create_job,
        )
        node = self.node(1)
        entry = manager.request(
            node,
            {"request_signature": "source-1"},
            lambda *_args: self.events.append("publish"),
            self.current, snapshot_observation=self.observe_snapshot,
        )
        manager.poll()
        original_root = entry["root"]
        original_job = manager.active["job"]
        self.assertTrue(manager.pause())
        self.assertEqual(entry["state"].phase, "pausing")
        self.assertTrue(manager.poll(one_phase=True))
        self.assertIsNone(manager.active)
        self.assertEqual(entry["state"].phase, "frozen")
        self.assertTrue(original_root.is_dir())
        self.assertFalse((original_root / "bake.exr").exists())

        manager.poll(one_phase=True)
        self.assertIs(manager.active, entry)
        self.assertIsNot(manager.active["job"], original_job)
        self.assertEqual(len(backend.jobs), 2)

    def _pause_job(self, inputs, backend):
        job = PauseJob(inputs)
        backend.jobs.append(job)
        return job

    def test_cancel_receipt_cannot_restart_or_remove_artifact_before_retirement(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        owner = entry["capture"]
        job = entry["job"]
        artifact = entry["root"] / "bake.exr"
        artifact.write_bytes(b"partial")
        job.advance = Mock(side_effect=CancelledError("cooperative pause"))
        self.assertTrue(self.manager.pause())
        for _ in range(2):
            self.assertTrue(self.manager.poll(one_phase=True))
            self.assertIs(self.manager.active, entry)
            self.assertEqual(entry["state"].phase, "pausing")
            self.assertTrue(artifact.exists())
            self.assertEqual(len(self.backend.jobs), 1)
        job.finished = True
        self.assertTrue(self.manager.poll(one_phase=True))
        job.advance.assert_called_once_with()
        self.assertIsNone(self.manager.active)
        self.assertFalse(artifact.exists())
        self.assertTrue(entry["root"].is_dir())
        self.manager.poll(one_phase=True)
        self.assertIs(self.manager.active, entry)
        self.assertIsNot(entry["capture"], owner)
        self.assertFalse(owner.poll(shutdown=True))
        self.assertFalse(owner.pause())
        self.assertEqual(entry["job"].cancel_calls, 0)
        self.assertFalse(self.complete())
        self.assertEqual(self.events, ["publish", "activate"])

    def test_failed_advance_and_unreadable_retirement_hold_the_worker_and_snapshot(self):
        entry = self.request(self.node(1))
        self.request(self.node(2))
        self.manager.poll()
        job = entry["job"]
        job.advance = Mock(side_effect=RuntimeError("helper polling failed"))
        job.retired = Mock(side_effect=[RuntimeError("probe failed"), False, True])
        for _ in range(2):
            self.assertTrue(self.manager.poll())
            self.assertTrue(entry["root"].is_dir())
            self.assertIs(self.manager.active, entry)
            self.assertEqual(len(self.backend.jobs), 1)
            self.assertFalse(self.events)
        self.assertTrue(self.manager.poll())
        job.advance.assert_called_once_with()
        self.assertEqual(job.cancel_calls, 1)
        self.assertEqual(self.events, ["failure"])
        self.assertFalse(entry["root"].exists())
        self.assertIsNone(self.manager.active)
        self.manager.poll()
        self.assertEqual(len(self.backend.jobs), 2)

    def test_full_bake_racing_pause_waits_for_physical_retirement_to_publish(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        job = entry["job"]
        job.advance = Mock(return_value=job.result)
        self.assertTrue(self.manager.pause())
        self.assertTrue(self.manager.poll())
        self.assertFalse(self.events)
        self.assertIs(self.manager.active, entry)
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.complete())
        self.assertEqual(self.events, ["publish", "activate"])
        self.assertFalse(entry["root"].exists())
        job.advance.assert_called_once_with()

    def test_withheld_release_cannot_publish_or_unlink_a_finished_bake(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        job = entry["job"]
        step = self.ownership.step

        def deny_release(state, event):
            after, effects = step(state, event)
            return (after, self.ownership.Effects()) if effects.action == "release" else (after, effects)

        with patch.object(self.ownership, "step", side_effect=deny_release):
            self.assertTrue(self.complete())
        self.assertIs(self.manager.active, entry)
        self.assertIs(entry["job"], job)
        self.assertTrue(entry["root"].exists())
        self.assertFalse(self.events)

    def test_failed_cancellation_is_retried_without_advancing_withdrawn_work(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        job = entry["job"]
        job.advance = Mock(side_effect=AssertionError("unexpected advance"))
        job.cancel = Mock(side_effect=[RuntimeError("first cancel failed"), None])
        self.manager.cancel_all()
        self.assertTrue(self.manager.poll())
        self.assertEqual(job.cancel.call_count, 2)
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.complete())
        job.advance.assert_not_called()
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.events)

    def test_withdrawal_during_submission_cancels_and_holds_returned_handle(self):
        entry = self.request(self.node(1))

        def submit(inputs):
            self.manager.withdraw(1)
            return self.backend.create_job(inputs)

        self.manager.create_job = submit
        self.assertTrue(self.manager.poll(one_phase=True))
        self.assertEqual(entry["job"].cancel_calls, 1)
        self.assertEqual(entry["state"].phase, "cancelling")
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.complete())
        self.assertFalse(entry["root"].exists())

    def test_cancel_retry_cannot_service_an_unrelated_publication(self):
        recovery = self.fail_restore(lambda *_: (False, False, False))
        active = self.request(self.node(2))
        self.manager.poll()
        active["job"].cancel = Mock(side_effect=[RuntimeError("cancel failed"), None])
        self.manager.pause()
        owner = self.manager.cancellation_retry()
        self.assertIs(owner, active["capture"])
        with patch.object(self.manager, "_retry_publications") as publish:
            self.manager.retry_cancellation(owner)
            publish.assert_not_called()
        self.assertIsNone(self.manager.cancellation_retry())
        self.assertEqual(active["job"].cancel.call_count, 2)
        self.assertEqual(tuple(self.manager.publication_queue), (recovery,))

    def test_preempted_bake_retries_failed_cancel_while_a_plot_waits_on_it(self):
        entry = self.request(self.node(1))
        # Submission from on_pause occurs just after the current turn's
        # selection time. The competing plot acquires the group first.
        ticks = iter(range(100))
        scheduler = self.scheduler(clock=lambda: next(ticks) * .00001)
        controller = self.controller_for(None, None)
        controller.set_scheduler(scheduler)
        scheduler.advance()
        owner = entry["capture"]
        job = entry["job"]
        job.cancel = Mock(side_effect=[RuntimeError("cancel failed"), None])
        job.advance = Mock()
        plot = Mock(return_value=.1)
        scheduler.submit("plot", "plot", plot, pause_group="capture")
        scheduler.advance()
        self.assertEqual(job.cancel.call_count, 1)
        plot.assert_called_once_with()
        scheduler.advance()
        self.assertEqual(job.cancel.call_count, 2)
        job.advance.assert_not_called()
        self.assertIs(self.manager.active, entry)
        self.assertTrue(entry["root"].exists())
        plot.assert_called_once_with()
        self.assertIsNone(controller._retry_capture_cancellation(owner))
        job.advance.assert_not_called()

    def test_grade_change_during_pause_discards_instead_of_resuming(self):
        backend = Backend()
        backend.create_job = lambda inputs: self._pause_job(inputs, backend)
        manager = self.module.BakeManager(
            freeze_snapshot=self.manager.freeze_snapshot,
            create_job=backend.create_job,
        )
        node = self.node(1)
        entry = manager.request(
            node,
            {"request_signature": "source-1"},
            lambda *_args: self.events.append("publish"),
            self.current, snapshot_observation=self.observe_snapshot,
        )
        manager.poll()
        manager.pause()
        self.signatures[1] = "source-2"
        manager.invalidate(node, "source-2")
        self.assertEqual(entry["state"].phase, "cancelling")
        manager.poll(one_phase=True)
        self.assertNotIn(1, manager.jobs)
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.events)

    def test_stale_active_keeps_artifacts_until_receipt_and_stale_queue_is_removed(self):
        first = self.node(1)
        active = self.request(first)
        second = self.node(2)
        queued = self.request(second)
        self.manager.poll()
        self.signatures[1] = "changed"
        self.assertTrue(self.manager.invalidate(first, "changed"))
        self.assertFalse(self.manager.invalidate(first, "changed"))
        self.assertEqual(self.backend.jobs[0].cancel_calls, 1)
        self.assertTrue(active["root"].is_dir())
        self.assertIs(self.manager.active, active)
        self.assertTrue(self.manager.invalidate(second, None))
        self.assertFalse(queued["root"].exists())
        self.assertNotIn(2, self.manager.jobs)
        self.complete()  # A late successful receipt cannot publish cancelled work.
        self.assertFalse(active["root"].exists())
        self.assertFalse(self.manager.jobs)
        self.assertFalse(self.events)

    def test_cancelled_helper_completion_retires_without_resolving_node_signature(self):
        class InvalidatedNode:
            def __repr__(self):
                raise AssertionError("Retirement accessed a node from the previous file")

        completions = (
            (1, {"request_signature": "source-1"}),
            (2, RuntimeError("helper failed")),
        )
        for node_key, result in completions:
            with self.subTest(result_type=type(result).__name__):
                entry = self.request(self.node(node_key))
                self.manager.poll()
                job = entry["job"]
                root = entry["root"]

                self.assertTrue(self.manager.withdraw(entry["node_key"]))
                self.assertEqual(entry["state"].phase, "cancelling")
                entry["node"] = InvalidatedNode()
                entry["current_signature"] = lambda *_args: self.fail(
                    "cancelled completion must not resolve the node signature")

                self.complete(job=job, result=result)

                self.assertFalse(root.exists())
                self.assertNotIn(node_key, self.manager.jobs)
                self.assertFalse(self.events)

    def test_queued_signature_change_is_discarded_without_helper_submission(self):
        entry = self.request(self.node(1))
        self.signatures[1] = "changed"
        self.assertFalse(self.manager.poll())
        self.assertFalse(self.backend.jobs)
        self.assertFalse(entry["root"].exists())

    def test_busy_gate_retains_one_ready_artifact_and_retries_without_rebaking(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        self.busy = True
        self.assertTrue(self.complete())
        self.assertEqual(entry["state"].phase, "ready")
        self.assertEqual(tuple(self.manager.publication_queue), (entry,))
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.events)
        self.manager.poll()
        self.assertEqual(len(self.backend.jobs), 1)
        self.assertEqual(self.admission_attempts, 2)
        self.busy = False
        self.assertFalse(self.manager.poll())
        self.assertEqual(self.events, ["publish", "activate"])
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.manager.jobs)

    def test_withdraw_ready_entry_by_key_retires_artifact_without_rna(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        self.busy = True
        self.complete()
        self.assertEqual(entry["state"].phase, "ready")
        self.assertTrue(entry["root"].exists())

        self.assertTrue(self.manager.withdraw(entry["node_key"]))

        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.manager.jobs)
        self.assertFalse(self.manager.publication_queue)
        self.assertFalse(self.manager.poll())

    def test_withdraw_active_entry_by_key_cancels_until_helper_retires(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        self.assertIs(self.manager.active, entry)

        self.assertTrue(self.manager.withdraw(entry["node_key"]))

        self.assertEqual(self.backend.jobs[0].cancel_calls, 1)
        self.assertIs(self.manager.active, entry)
        self.assertTrue(entry["root"].exists())

        self.complete(result=CancelledError("disposed"))

        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.manager.jobs)

    def test_deferred_result_retires_when_node_pointer_is_invalid(self):
        node = self.node(1)
        entry = self.request(node)
        self.manager.poll()
        self.busy = True
        self.complete()
        self.assertEqual(entry["state"].phase, "ready")

        def invalid_pointer():
            raise ReferenceError("Node was removed")

        node.as_pointer = invalid_pointer

        self.assertFalse(self.manager.poll())
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.manager.jobs)
        self.assertFalse(self.events)

    def test_edit_discards_deferred_result_before_retrying_host_admission(self):
        entry = self.request(self.node(1))
        self.manager.poll()
        self.busy = True
        self.complete()
        self.signatures[1] = "changed"
        self.assertFalse(self.manager.poll())
        self.assertEqual(self.admission_attempts, 1)
        self.assertFalse(entry["root"].exists())
        self.assertFalse(self.events)

    def test_publish_activation_and_rollback_share_one_admission(self):
        def publish(*_args):
            self.assertTrue(self.admitted)
            self.events.append("publish")

        def activate(*_args):
            self.assertTrue(self.admitted)
            self.events.append("activate")
            raise RuntimeError("selector failed")

        def rollback(*_args):
            self.assertTrue(self.admitted)
            self.events.append("rollback")
            return True

        self.request(self.node(1), publish_callback=publish,
                     activate_callback=activate, rollback_callback=rollback)
        self.manager.poll()
        self.complete()
        self.assertEqual(self.events, ["publish", "activate", "rollback", "failure"])
        self.assertEqual(self.admission_attempts, 1)
        self.assertFalse(self.manager.jobs)

    def test_publish_failure_rolls_back_before_leaving_admission(self):
        def publish(*_args):
            self.assertTrue(self.admitted)
            self.events.append("publish")
            raise RuntimeError("upload failed")

        def rollback(*_args):
            self.assertTrue(self.admitted)
            self.events.append("rollback")
            return True

        self.request(self.node(1), publish_callback=publish, rollback_callback=rollback)
        self.manager.poll()
        self.complete()
        self.assertEqual(self.events, ["publish", "rollback", "failure"])

    def test_nested_withdrawal_cannot_be_undone_by_an_equal_signature(self):
        node = self.node(1)

        def activate(entry, _result):
            self.manager.withdraw(entry["node_key"])
            self.events.append("withdrawn")

        self.request(node, activate_callback=activate)
        self.manager.poll()
        self.complete()
        self.assertFalse(self.manager.jobs)
        self.assertEqual(self.events, ["publish", "withdrawn", "rollback", "failure"])

    def test_signature_change_during_activation_rolls_back(self):
        def activate(*_args):
            self.signatures[1] = "changed"
            self.events.append("activate")

        self.request(self.node(1), activate_callback=activate)
        self.manager.poll()
        self.complete()
        self.assertEqual(self.events, ["publish", "activate", "rollback", "failure"])

    def test_unexpected_signature_exceptions_do_not_strand_or_skip_rollback(self):
        for index, phase in enumerate(("frozen", "publishing", "activating"), 1):
            with self.subTest(phase=phase):
                self.events.clear()
                entry = self.request(self.node(index))

                def observe(*args):
                    if entry["state"].phase == phase:
                        raise KeyError("missing route")
                    return self.current(*args)

                entry["current_signature"] = observe
                self.manager.poll()
                if phase != "frozen":
                    self.complete()
                    self.assertEqual(self.events[-2:], ["rollback", "failure"])
                    self.assertEqual("activate" in self.events, phase == "activating")
                else:
                    self.assertFalse(self.events)
                self.assertFalse(entry["root"].exists())
                self.assertFalse(self.manager.jobs)

    def fail_restore(self, contain):
        def rollback(*_args):
            self.events.append("rollback")
            raise RuntimeError("restore failed")

        entry = self.request(self.node(1), activate_callback=lambda *_args: False,
                             rollback_callback=rollback, contain_callback=contain)
        entry["bake_snapshot"] = object()
        self.manager.poll()
        self.complete()
        self.assertNotIn("bake_snapshot", entry)
        self.assertEqual(entry["state"].phase, "containment_pending")
        return entry

    def test_containment_retry_uses_fresh_admission_and_never_replays_pixels(self):
        receipts = iter(((False, True, True), (True, True, False),
                         (True, False, True), (True, True, True)))

        def contain(*_args):
            self.assertTrue(self.admitted)
            self.events.append("contain")
            return next(receipts)

        entry = self.fail_restore(contain)
        self.assertFalse(self.manager.withdraw(1))
        self.assertTrue(entry["root"].exists())
        entry["current_signature"] = lambda *_args: self.events.append("obsolete")
        self.busy = True
        self.assertTrue(self.manager.poll(one_phase=True))
        self.busy = False
        self.assertTrue(self.manager.poll(one_phase=True))
        self.assertTrue(self.manager.poll(one_phase=True))
        self.assertFalse(self.manager.poll(one_phase=True))
        self.assertEqual(self.admission_attempts, 5)
        self.assertEqual(self.events, ["publish", "rollback", "failure"] + ["contain"] * 4)
        self.assertFalse(entry["root"].exists())

    def test_reset_drops_only_obsolete_containment_without_reading_old_ids(self):
        entry = self.fail_restore(lambda *_args: (False, False, False))
        entry["node"] = object()
        self.manager.cancel_all()
        self.assertEqual(self.manager.recoveries(), (entry,))
        self.manager.reset_recoveries()
        self.assertFalse(self.manager.poll())
        self.assertFalse(self.manager.jobs)
        self.assertFalse(entry["root"].exists())

    def test_reset_during_native_recovery_fences_delayed_receipt(self):
        def contain(*_args):
            self.manager.reset_recoveries()
            return False, False, False

        entry = self.request(self.node(1), activate_callback=lambda *_: False,
                             rollback_callback=lambda *_: False, contain_callback=contain)
        self.manager.poll()
        self.assertFalse(self.complete())
        self.assertEqual(entry["state"].phase, "terminal")
        self.assertFalse(self.manager.publication_queue)
        self.assertFalse(entry["root"].exists())

    def test_shutdown_waits_for_containment_before_closing_scheduler(self):
        receipts = iter(((True, True, False), (True, True, True)))
        entry = self.fail_restore(lambda *_args: next(receipts))
        self.busy = True
        with self.assertRaisesRegex(RuntimeError, "containment"):
            self.manager.begin_shutdown()
        with self.assertRaisesRegex(RuntimeError, "containment"):
            self.manager.finish_shutdown()
        self.assertTrue(entry["root"].exists())
        self.busy = False
        self.manager.begin_shutdown()
        self.manager.finish_shutdown()
        self.assertFalse(self.manager.jobs)
        self.assertFalse(entry["root"].exists())

    def test_withheld_containment_effect_cannot_block_or_retire(self):
        policy = self.module.bake_policy
        step = policy.step

        def suppress(state, event):
            state, effects = step(state, event)
            return state, policy.Effects() if effects.action == "contain" else effects

        entry = self.request(self.node(1), activate_callback=lambda *_args: False,
                             rollback_callback=lambda *_args: False,
                             contain_callback=lambda *_args: self.events.append("contain"))
        self.manager.poll()
        with patch.object(policy, "step", side_effect=suppress):
            self.complete()
        self.assertEqual(self.events, ["publish"])
        self.assertEqual(self.manager.recoveries(), (entry,))
        self.assertTrue(entry["root"].exists())

    def controller_for(self, inventory, block):
        controller = self.controller.BakeController(
            None, gate=None, nodes=None, prepare_kernels=None, wrapper=lambda _node: None,
            ensure_wrapper=None, synchronize_output=None, live_error=None,
            fail_output=None, block_nodes=block, timer_callback=None,
            reader_inventory=inventory, verify_reader=lambda _node: True,
            verify_blocked=lambda _node: True,
        )
        controller.manager = self.manager
        return controller

    def test_progress_tracks_request_through_queue_cancel_and_retirement(self):
        controller = self.controller_for(None, None)
        controller.redraw = Mock()
        node = self.node(1)
        self.assertIsNone(controller.progress(node))
        with (patch.object(self.module, "monotonic", return_value=100.),
              patch.object(self.controller, "monotonic", return_value=100.) as clock):
            controller.sources.bind(("request", 1), (SimpleNamespace(session_uid=17),))
            self.request(node, defer_snapshot=True, prepare_kernels=lambda *_: True,
                         retire_callback=controller._retire_sources)
            first = controller.progress(node)
            self.assertEqual((first.state.phase, first.seconds), ("queued", 0))
            self.assertTrue(first.cancellable)
            self.assertTrue(controller.cancel(node, first.request_id))
            self.assertNotIn(("request", 1), controller.sources.bindings)
            self.assertIsNone(controller.progress(node))
            self.request(node)
            second = controller.progress(node)
            self.assertNotEqual(second.request_id, first.request_id)
            self.assertFalse(controller.cancel(node, first.request_id))
            self.assertEqual(second.state.phase, "frozen")
            controller._scheduler_jobs_advance()
            self.assertEqual(controller.progress(node).state.phase, "running")
            controller.redraw.reset_mock()
            clock.return_value = 100.9
            controller._scheduler_jobs_advance()
            controller.redraw.assert_not_called()
            clock.return_value = 177.3
            controller._scheduler_jobs_advance()
            controller.redraw.assert_called_once_with()
            self.assertEqual(controller.progress(node).seconds, 77)
            self.assertTrue(controller.cancel(node, second.request_id))
            self.assertEqual(controller.progress(node).state.phase, "cancelling")
            self.assertFalse(controller.progress(node).cancellable)
            self.assertFalse(controller.cancel(node, second.request_id))
            self.assertEqual(self.backend.jobs[0].cancel_calls, 1)
            self.backend.jobs[0].finished = True
            controller._scheduler_jobs_advance()
            self.assertIsNone(controller.progress(node))
            self.assertFalse(controller.cancel(node, second.request_id))
            self.assertNotIn("publish", self.events)

    def test_unchanged_bake_mode_reconciles_without_writing_rna_again(self):
        controller = self.controller_for(None, None)
        controller.image_valid = Mock(return_value=True)
        controller.live_error = Mock(return_value=None)
        controller.gate = lambda: SimpleNamespace(graph_commit=self.admission)
        controller.synchronize_output = Mock()
        writes = []

        class Reader:
            selected = False

            def as_pointer(self):
                return 1

            @property
            def pg_use_bake(self):
                return self.selected

            @pg_use_bake.setter
            def pg_use_bake(self, value):
                writes.append((value, self.as_pointer() in controller.mode_updates))
                self.selected = value

        reader = Reader()
        for _ in range(3):
            self.assertFalse(controller.set_mode(reader, False, reconcile=False))
        self.assertEqual(writes, [])
        self.assertTrue(controller.set_mode(reader, True, admitted=True))
        controller.synchronize_output.reset_mock()
        self.assertTrue(controller.set_mode(reader, True, admitted=True))
        controller.synchronize_output.assert_called_once_with(reader, use_bake=True)
        controller.live_error.return_value = "kernel failed"
        self.assertFalse(controller.set_mode(reader, True, admitted=True))
        self.assertEqual(writes, [(True, True), (False, True)])
        self.assertFalse(controller.mode_updates)

    def test_missing_reader_requires_a_complete_inventory(self):
        controller = self.controller_for(None, None)
        controller.pending_invalidations.add(1)
        controller.pending_reconciliations.add(1)
        controller.nodes = Mock(side_effect=(self.controller.PublicationDeferred("partial"), ()))
        self.assertEqual(controller._scheduler_reconcile_advance(1), 0.02)
        self.assertIn(1, controller.pending_invalidations)
        self.assertIn(1, controller.pending_reconciliations)
        self.assertIsNone(controller._scheduler_reconcile_advance(1))
        self.assertNotIn(1, controller.pending_invalidations)
        self.assertNotIn(1, controller.pending_reconciliations)

    def test_replacement_during_input_observation_retains_new_job_and_binding(self):
        controller = self.controller_for(None, None)
        reader = self.node(1)
        reader.bl_idname = "PGShaderGrade"
        reader.pg_use_bake = False
        reader.get = lambda _key: None
        controller.nodes = lambda: (reader,)
        controller.gate = lambda: SimpleNamespace(graph_commit=self.admission)
        controller.synchronize_output = Mock()
        controller.image_valid = Mock(return_value=False)
        controller.live_error = Mock(return_value=None)
        controller.pending_reconciliations.add(1)
        previous = self.request(reader)

        def replace(entry):
            self.assertIs(entry, previous)
            self.manager.withdraw(1)
            self.request(reader)
            return None

        with patch.object(self.manager, "_resolve_signature", side_effect=replace):
            self.assertEqual(controller._scheduler_reconcile_advance(1), 0.02)
        controller.synchronize_output.assert_not_called()
        self.assertIsNot(self.manager.jobs[1], previous)
        self.assertIsNone(controller._scheduler_reconcile_advance(1))
        self.assertIn(1, self.manager.jobs)
        controller.synchronize_output.assert_called_once_with(reader, use_bake=False)

    def test_full_reader_inventory_releases_missing_startup_work(self):
        controller = self.controller_for(None, None)
        controller.gate = lambda: SimpleNamespace(graph_commit=self.admission)
        controller.pending_reconciliations.add(1)
        controller.nodes = Mock(side_effect=(self.controller.PublicationDeferred("partial"), ()))
        with self.assertRaises(self.controller.PublicationDeferred):
            controller.reconcile()
        self.assertIn(1, controller.pending_reconciliations)
        controller.reconcile()
        self.assertFalse(controller.pending_reconciliations)

    def test_reentrant_reader_edit_survives_older_reconciliation(self):
        controller = self.controller_for(None, None)
        reader = self.node(1)
        reader.bl_idname = "PGShaderGrade"
        reader.pg_use_bake = False
        reader.get = lambda _key: None
        controller.nodes = lambda: (reader,)
        controller.gate = lambda: SimpleNamespace(graph_commit=self.admission)
        controller.pending_reconciliations.add(1)
        controller.synchronize_output = lambda *_args, **_kwargs: controller.pending_reconciliations.add(1)
        self.assertEqual(controller._scheduler_reconcile_advance(1), 0.02)
        self.assertIn(1, controller.pending_reconciliations)
        controller.synchronize_output = Mock()
        self.assertIsNone(controller._scheduler_reconcile_advance(1))
        self.assertNotIn(1, controller.pending_reconciliations)

    def test_frame_defers_when_later_reader_requeues_an_earlier_reader(self):
        controller = self.controller_for(None, None)
        first, last = self.node(1), self.node(2)
        for reader in (first, last):
            reader.bl_idname = "PGShaderGrade"
            reader.pg_use_bake = False
            reader.get = lambda _key: None

        def requeue(reader, **kwargs):
            if reader is last:
                controller.pending_reconciliations.add(1)

        controller.synchronize_output = requeue
        with self.assertRaises(self.controller.PublicationDeferred):
            controller.reconcile_in_scope((first, last), retry_errors=True)
        self.assertEqual(controller.pending_reconciliations, {1})
        controller.synchronize_output = Mock()
        controller.reconcile_in_scope((first, last), retry_errors=True)
        self.assertFalse(controller.pending_reconciliations)

    def receipt_reader(self):
        class Reader(dict):
            bl_idname = "PGShaderGrade"

            def as_pointer(self):
                return 1

        reader = Reader()
        controller = self.controller_for(None, None)
        controller.nodes = lambda: (reader,)
        controller.write_receipt(reader, "route", "backend")
        controller.sources.bind(1, (SimpleNamespace(session_uid=23),))
        return controller, reader

    def test_explicit_image_change_cannot_claim_or_cancel_a_nested_selection(self):
        controller, reader = self.receipt_reader()
        self.signatures[1] = "original"
        self.request(reader)
        reader.pg_bake_image = {"name": "first"}
        controller.set_mode = Mock()
        controller.image_valid = Mock(return_value=True)
        new_source = SimpleNamespace(session_uid=52)

        def select_again(*args, **kwargs):
            self.assertNotIn(1, self.manager.jobs)
            reader.pg_bake_image = {"name": "second"}
            controller.write_receipt(reader, "second")
            controller.sources.bind(1, (new_source,))
            self.signatures[1] = "second"
            self.request(reader)
            return {"route": {"receipt_signature": "first", "render_engine": "CPU"}}

        with patch.object(self.controller.bake_routes, "observe", side_effect=select_again):
            controller.image_changed(reader, None)
        self.assertIn(1, self.manager.jobs)
        self.assertEqual(controller.receipt_signature(reader), "second")
        self.assertEqual(controller.sources.bindings[1], controller.sources.snapshot((new_source,)))

    def test_old_observation_cannot_warn_a_new_binding_with_the_same_signature(self):
        controller, reader = self.receipt_reader()
        new_source = SimpleNamespace(session_uid=52)

        def rebind(_reader, _context, *, dependencies, call_site):
            controller.sources.bind(1, (new_source,))
            dependencies.append(SimpleNamespace(session_uid=23))
            return {"route": {"receipt_signature": "route"}}

        with patch.object(self.controller.bake_routes, "observe", side_effect=rebind):
            controller.observed_signature(reader, None, track_sources=True)
        receipt = self.controller.BakeReceipt.decode(reader[self.controller.BAKE_NODE_SIGNATURE])
        self.assertFalse(receipt.source_invalidated)
        self.assertEqual(controller.sources.bindings[1], controller.sources.snapshot((new_source,)))

    def test_same_name_source_replacement_disqualifies_pending_and_bound_bakes(self):
        controller, reader = self.receipt_reader()
        request = ("request", 1)
        baseline = controller.sources.bind_snapshot(request, controller.sources.bindings[1])
        route = {"source_revisions": baseline, "request_signature": "pending",
                 "receipt_signature": "route"}
        image = SimpleNamespace(session_uid=23)

        def observe(_reader, _context, *, dependencies, call_site, upstream_grades=None):
            dependencies.append(image)
            return {"route": route}

        with patch.object(self.controller.bake_routes, "observe", side_effect=observe):
            self.assertEqual(controller.current_signature(reader, route), "pending")
            image.session_uid += 1
            self.assertIsNone(controller.current_signature(reader, route))
            controller.observed_signature(reader, None, track_sources=True)
            self.assertEqual(
                self.controller.BakeReceipt.decode(reader[self.controller.BAKE_NODE_SIGNATURE]),
                self.controller.BakeReceipt("route", "backend", True),
            )
            controller.sources.forget(request)
            image.session_uid -= 1
            self.assertIsNone(controller.current_signature(reader, route))

    def test_snapshot_inspects_current_upstream_grades_each_time(self):
        controller, reader = self.receipt_reader()
        request = ("request", 1)
        baseline = controller.sources.bind_snapshot(request, controller.sources.bindings[1])
        route = {"source_revisions": baseline, "request_signature": "same"}
        first, second = object(), object()
        live = iter((first, second))

        def observe(_reader, _context, *, dependencies, call_site, upstream_grades):
            dependencies.append(SimpleNamespace(session_uid=23))
            upstream_grades.append(next(live))
            return {"route": route}

        controller.prepare_kernels = Mock(return_value=True)
        controller.verify_kernels = Mock(return_value=False)
        with patch.object(self.controller.bake_routes, "observe", side_effect=observe):
            self.assertEqual(controller._observe_snapshot(reader, route, prepare=True), ("same", True))
            self.assertEqual(controller._observe_snapshot(reader, route), ("same", False))
        controller.prepare_kernels.assert_called_once_with(reader, [first])
        controller.verify_kernels.assert_called_once_with(reader, [second])

    def test_unverified_source_marker_remains_pending_until_retry(self):
        controller, reader = self.receipt_reader()
        controller.mark_sources((), complete=False)
        with patch.object(self.controller, "write_metadata", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "verify Bake source receipt"):
                controller.flush_source_invalidations()
        self.assertIn(1, controller.pending_invalidations)
        self.assertIn(1, controller.sources.bindings)
        controller.flush_source_invalidations()
        self.assertNotIn(1, controller.pending_invalidations)
        self.assertNotIn(1, controller.sources.bindings)
        self.assertEqual(
            self.controller.BakeReceipt.decode(reader[self.controller.BAKE_NODE_SIGNATURE]),
            self.controller.BakeReceipt("route", "backend", True),
        )

    def test_partial_inventory_and_schema_failure_still_block_all_known_readers(self):
        image = {self.controller.BAKE_IMAGE_SCHEMA: self.controller.BAKE_SCHEMA}
        first, second, third = (self.node(key) for key in range(1, 4))
        for reader in (first, second, third):
            reader.bl_idname = "PGShaderGrade"
            reader.pg_bake_image = image
        entry = {"node": first, "bake_image": image,
                 "bake_generation": 0, "bake_operations": (None,),
                 "bake_reader_snapshots": ((first, True, None), (third, True, None))}

        def block(nodes, _error):
            pointer = nodes[0].as_pointer()
            self.events.append(pointer)
            if pointer == 2:
                raise RuntimeError("block raised")
            return (RuntimeError("block failed"),) if pointer == 1 else ()

        controller = self.controller_for(lambda: ((second,), (RuntimeError("unreadable"),)), block)
        with self.assertRaisesRegex(RuntimeError, "inventory"):
            controller._require_readers(image, first)
        with patch.object(self.controller, "write_metadata", side_effect=RuntimeError("read only")):
            result = controller._contain(entry, RuntimeError("rollback"))
        self.assertEqual(result, (False, False, False))
        self.assertEqual(self.events, [2, 1, 3])
        self.events.clear()
        controller.reader_inventory = lambda: ((first, second, third), ())
        result = controller._contain(entry, RuntimeError("rollback"))
        self.assertEqual(result, (True, True, False))
        self.assertEqual(self.events, [1, 2, 3])

    def test_containment_rechecks_readers_schema_and_generation_after_native_writes(self):
        schema = self.controller.BAKE_IMAGE_SCHEMA
        image = {schema: self.controller.BAKE_SCHEMA}
        first, newly_bound = self.node(1), self.node(2)
        for reader in first, newly_bound:
            reader.bl_idname = "PGShaderGrade"
            reader.pg_bake_image = image
        entry = {"node": first, "bake_image": image,
                 "bake_generation": 0, "bake_operations": (None,)}
        readers = [first]
        protected = set()

        def block(nodes, _error):
            protected.add(nodes[0].as_pointer())
            if len(readers) == 1:
                readers.append(newly_bound)
                image[schema] = self.controller.BAKE_SCHEMA
            return ()

        controller = self.controller_for(lambda: (tuple(readers), ()), block)
        controller.verify_blocked = lambda reader: reader.as_pointer() in protected
        self.assertEqual(controller._contain(entry, RuntimeError()), (False, True, False))
        self.assertEqual(controller._contain(entry, RuntimeError()), (True, True, True))
        controller.lifecycle_generation = lambda: 1
        image[schema] = self.controller.BAKE_SCHEMA
        self.assertEqual(controller._contain(entry, RuntimeError()), (False, False, False))
        self.assertIn(schema, image)

    def test_rollback_refuses_rebound_readers_and_operation_replacement(self):
        image = {self.controller.BAKE_OPERATION: "current"}
        node, reader = self.node(1), self.node(2)
        for owner in node, reader:
            owner.bl_idname = "PGShaderGrade"
            owner.pg_bake_image = image
        controller = self.controller_for(lambda: ((node, reader), ()), None)
        entry = {"node": node, "node_key": 1, "bake_image": image,
                 "bake_generation": 0, "bake_operations": ("current",),
                 "bake_created_image": False,
                 "bake_reader_snapshots": ((node, True, None), (reader, True, None))}
        reader.pg_bake_image = object()
        with patch.object(controller, "set_mode") as set_mode:
            with self.assertRaisesRegex(RuntimeError, "inventory changed"):
                controller._rollback(entry, None, RuntimeError())
            set_mode.assert_not_called()
        reader.pg_bake_image = image
        image[self.controller.BAKE_OPERATION] = "superseding"
        with self.assertRaisesRegex(RuntimeError, "superseded"):
            controller._rollback(entry, None, RuntimeError())

    def test_rollback_checks_metadata_and_final_reader_output(self):
        controller, reader = self.receipt_reader()
        image = object()
        reader.pg_bake_image = image
        reader.pg_use_bake = True
        entry = {"bake_image": image}
        with patch.object(self.controller, "write_metadata", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "restored Bake metadata"):
                controller._write_verified(((reader, self.controller.BAKE_CONTEXT, "expected"),))
        with patch.object(controller, "_require_original_readers", return_value=(reader,)), \
                patch.object(controller, "_require_owner"):
            receipt = reader.get(self.controller.BAKE_NODE_SIGNATURE)
            for selected, observed, verified in ((False, receipt, True), (True, None, True),
                                                  (True, receipt, False)):
                controller.verify_reader = lambda _node: verified
                with self.assertRaisesRegex(RuntimeError, "reader receipt or output"):
                    controller._verify_readers(entry, {1: (selected, observed)})

    def test_pending_recovery_prevents_publication_selection_and_preflight(self):
        controller = self.controller_for(None, None)
        entry = self.fail_restore(lambda *_args: (False, True, True))
        node = entry["node"]
        node.bl_idname = "PGShaderGrade"
        node.pg_bake_image = entry["bake_image"] = object()
        with patch.object(self.controller.bake_graph, "image_valid", return_value=True):
            self.assertFalse(controller.image_valid(node))
            self.assertFalse(controller.image_poll(node, node.pg_bake_image))
            with self.assertRaisesRegex(RuntimeError, "recovery"):
                controller.request(node, None)
            with self.assertRaisesRegex(RuntimeError, "recovery"):
                controller.require_contained()
            with self.assertRaisesRegex(RuntimeError, "recovery"):
                controller.require_contained((node,))
            other = SimpleNamespace(bl_idname="PGShaderGrade", pg_bake_image=object())
            controller.require_contained((other,))
            native = SimpleNamespace(image=node.pg_bake_image, get=lambda _name: True)
            controller.wrapper = lambda _node: SimpleNamespace(nodes=(native,))
            with self.assertRaisesRegex(RuntimeError, "recovery"):
                controller.require_contained((other,))
            controller.clear()
            controller.require_contained()
            self.assertTrue(controller.image_valid(node))

    def test_metadata_must_be_verified_before_schema_is_restored(self):
        class Image(dict):
            packed_file = object()
            is_dirty = False

            def update(self):
                pass

        controller = self.controller_for(None, None)
        image = Image()
        schema = self.controller.BAKE_IMAGE_SCHEMA
        entries = ((image, schema, self.controller.BAKE_SCHEMA), (image, "width", 2))
        with patch.object(self.controller, "write_metadata", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "verification"):
                controller._publish_metadata(image, entries)
        self.assertNotIn(schema, image)
        image.is_dirty = True
        with self.assertRaisesRegex(RuntimeError, "verification"):
            controller._publish_metadata(image, entries)
        self.assertNotIn(schema, image)
        image.is_dirty = False
        with patch.object(self.module.bake_policy, "publish_image_validity", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "verification"):
                controller._publish_metadata(image, entries)
        self.assertNotIn(schema, image)
        controller._publish_metadata(image, entries)
        self.assertIn(schema, image)
        controller._invalidate_image(image)
        self.assertNotIn(schema, image)

    def test_failed_first_bake_revokes_new_image_before_detaching_even_if_shared(self):
        class Image(dict):
            users = 1

        schema = self.controller.BAKE_IMAGE_SCHEMA
        image = Image({schema: self.controller.BAKE_SCHEMA})
        node, other = self.node(1), self.node(2)
        for reader in node, other:
            reader.bl_idname = "PGShaderGrade"
            reader.pg_bake_image = image
        controller = self.controller_for(lambda: ((node, other), ()), None)
        entry = {"bake_created_image": True, "bake_image": image,
                 "bake_generation": 0, "bake_operations": (None,),
                 "node": node, "node_key": 1, "bake_receipt_snapshot": ()}

        def detach(reader, _value):
            self.assertNotIn(schema, image)
            reader.pg_bake_image = None

        with patch.object(controller, "_set_image", side_effect=detach), \
                patch.object(controller, "set_mode"), patch.object(controller, "_restore_tracking"), \
                self.assertRaisesRegex(RuntimeError, "release all readers"):
            controller._rollback(entry, None, RuntimeError("failed"))
        self.assertIsNone(node.pg_bake_image)
        self.assertIs(other.pg_bake_image, image)
        self.assertNotIn(schema, image)

    def test_pending_route_only_edit_never_invalidates_old_receipt(self):
        controller, node = self.receipt_reader()
        controller.bpy = SimpleNamespace(types=SimpleNamespace(Image=SimpleNamespace))
        original = controller.sources.bindings[1]
        other = SimpleNamespace(session_uid=52)
        pending = controller.sources.bind(("request", 1), (other,))
        with patch.object(controller, "reconcile") as reconcile:
            self.assertEqual(controller.invalidate_source(other), 1)
            reconcile.assert_called_once_with((node,))
        self.assertFalse(controller.sources.matches(pending))
        self.assertEqual(controller.sources.bindings[1], original)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertFalse(receipt.source_invalidated)
        self.assertFalse(controller.pending_invalidations)

    def test_save_cannot_retire_newer_warning_or_lose_rejected_write(self):
        controller, node = self.receipt_reader()
        controller.mark_sources((SimpleNamespace(session_uid=23),))
        replacement = SimpleNamespace(session_uid=52)
        original = controller._persist_source_change

        def replace(reader):
            original(reader)
            controller.write_receipt(reader, "new")
            controller.sources.bind(1, (replacement,))
            controller.mark_sources((replacement,))

        with patch.object(controller, "_persist_source_change", side_effect=replace):
            controller.flush_source_invalidations()
        self.assertIn(1, controller.pending_invalidations)
        self.assertIn(1, controller.sources.bindings)
        with patch.object(controller, "write_receipt", side_effect=RuntimeError("rejected")):
            with self.assertRaisesRegex(RuntimeError, "rejected"):
                controller.flush_source_invalidations()
        self.assertIn(1, controller.pending_invalidations)
        controller.flush_source_invalidations()
        self.assertNotIn(1, controller.pending_invalidations)
        self.assertNotIn(1, controller.sources.bindings)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertEqual(receipt.signature, "new")
        self.assertTrue(receipt.source_invalidated)

    def test_rollback_watches_each_prior_source_through_activation_and_save(self):
        controller, node = self.receipt_reader()
        sibling = type(node)()
        sibling.as_pointer = lambda: 2
        controller.nodes = lambda: (node, sibling)
        controller.write_receipt(sibling, "sibling")
        other = SimpleNamespace(session_uid=52)
        controller.sources.bind(2, (other,))
        entry = {"request_id": "rebake", "node_key": 1}
        controller._capture_tracking(entry, (node, sibling))
        # The new source is unrelated to the original reader's baked image.
        replacement = SimpleNamespace(session_uid=53)
        controller.sources.bind(1, (replacement,))
        controller.mark_sources((other, replacement))
        controller.flush_source_invalidations()
        self.assertFalse(controller.pending_invalidations)
        for reader in (node, sibling):
            controller.write_receipt(reader, "restored")
            controller._restore_tracking(entry, reader)
            receipt = self.controller.BakeReceipt.decode(reader[self.controller.BAKE_NODE_SIGNATURE])
            self.assertEqual(receipt.source_invalidated, reader is sibling)
        controller._retire_sources(entry)
        self.assertEqual(set(controller.sources.bindings), {1, 2})

    def test_restore_tracking_retains_pending_invalidation_or_warns_without_baseline(self):
        controller, node = self.receipt_reader()
        original = SimpleNamespace(session_uid=52)
        previous = controller.sources.bind(1, (original,))
        entry = {"request_id": "rollback", "node_key": 1}
        controller.pending_invalidations.add(1)
        controller._capture_tracking(entry, (node,))
        controller.sources.bind(1, ())
        controller._restore_tracking(entry, node)
        self.assertIn(1, controller.pending_invalidations)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertTrue(receipt.source_invalidated)
        self.assertEqual(controller.sources.bindings[1], previous)
        controller.write_receipt(node, "old")
        entry["bake_tracking"][1] = False
        controller.pending_invalidations.clear()
        controller._restore_tracking(entry, node)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertFalse(receipt.source_invalidated)
        controller.sources.forget(1)
        self.assertEqual(controller.sources.invalidate((original,)), {("rollback", "rollback", 1)})
        controller._restore_tracking(entry, node)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertTrue(receipt.source_invalidated)
        controller.write_receipt(node, "old")
        controller.sources.forget(("rollback", "rollback", 1))
        controller._restore_tracking(entry, node)
        receipt = self.controller.BakeReceipt.decode(node[self.controller.BAKE_NODE_SIGNATURE])
        self.assertTrue(receipt.source_invalidated)

    def test_cancel_all_discards_ready_and_queued_and_waits_for_active_retirement(self):
        ready = self.request(self.node(1))
        self.manager.poll()
        self.busy = True
        self.complete()
        active = self.request(self.node(2))
        self.manager.poll()
        queued = self.request(self.node(3))
        self.manager.cancel_all()
        self.assertFalse(ready["root"].exists())
        self.assertFalse(queued["root"].exists())
        self.assertTrue(active["root"].exists())
        self.assertEqual(self.backend.jobs[-1].cancel_calls, 1)
        self.assertEqual(tuple(self.manager.jobs), (2,))
        self.complete(result=CancelledError("cancelled"))
        self.assertFalse(self.manager.jobs)
        self.assertFalse(self.events)

    def test_shutdown_preserves_active_ownership_until_borrowed_job_retires(self):
        active = self.request(self.node(1))
        self.manager.poll()
        queued = self.request(self.node(2))
        self.manager.begin_shutdown()
        with self.assertRaisesRegex(RuntimeError, "has not retired"):
            self.manager.finish_shutdown()
        self.assertTrue(self.manager.closed)
        self.assertIs(self.manager.active, active)
        self.assertEqual(tuple(self.manager.jobs), (1,))
        self.assertTrue(active["root"].exists())
        self.assertFalse(queued["root"].exists())
        self.assertEqual(self.backend.jobs[-1].cancel_calls, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.request(self.node(3))
        self.backend.close()
        self.manager.finish_shutdown()
        self.assertFalse(active["root"].exists())
        self.assertFalse(self.manager.jobs)
        self.assertIsNone(self.manager.active)
        self.manager.finish_shutdown()
        self.assertEqual(self.backend.close_calls, 1)


if __name__ == "__main__":
    unittest.main()
