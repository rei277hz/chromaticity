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
from unittest.mock import patch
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
                 "scene": "Scene", "domain": "IMAGE"}
        publish = callbacks.pop("publish_callback", lambda *_args: self.events.append("publish"))
        callbacks.setdefault("activate_callback", lambda *_args: self.events.append("activate"))
        callbacks.setdefault("rollback_callback", lambda *_args: self.events.append("rollback"))
        callbacks.setdefault("failure_callback", lambda *_args: self.events.append("failure"))
        callbacks.setdefault("publication_context", self.admission)
        self.manager.request(node, route, publish, self.current, **callbacks)
        return self.manager.jobs[node.as_pointer()]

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

        def prepare(_node, upstream):
            checks.append(tuple(upstream))
            return ready

        entry = self.manager.request(
            node,
            {"request_signature": "source-1"},
            lambda *_args: self.events.append("publish"),
            self.current,
            prepare_kernels=prepare,
            defer_snapshot=True,
            upstream_grades=("grade",),
        )
        self.assertIsNone(entry["root"])
        self.assertTrue(self.manager.poll(one_phase=True))
        self.assertIsNone(entry["root"])
        self.assertEqual(checks, [("grade",)])

        ready = True
        self.manager.poll(one_phase=True)
        self.assertIsNone(entry["root"])
        self.manager.poll(one_phase=True)
        self.assertTrue(entry["root"].is_dir())
        self.assertFalse(self.backend.jobs)
        self.manager.poll(one_phase=True)
        self.assertEqual(len(self.backend.jobs), 1)
        self.assertIs(self.manager.active, entry)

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
            self.current,
        )
        manager.poll()
        original_root = entry["root"]
        original_job = manager.active["job"]
        self.assertTrue(manager.pause())
        self.assertEqual(entry["state"].phase, "pausing")
        self.assertTrue(manager.poll(one_phase=True))
        self.assertIsNone(manager.active)
        self.assertEqual(entry["state"].phase, "queued")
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
            self.current,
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

        self.request(self.node(1), publish_callback=publish, rollback_callback=rollback)
        self.manager.poll()
        self.complete()
        self.assertEqual(self.events, ["publish", "rollback", "failure"])

    def test_signature_change_during_activation_rolls_back(self):
        def activate(*_args):
            self.signatures[1] = "changed"
            self.events.append("activate")

        self.request(self.node(1), activate_callback=activate)
        self.manager.poll()
        self.complete()
        self.assertEqual(self.events, ["publish", "activate", "rollback", "failure"])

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
