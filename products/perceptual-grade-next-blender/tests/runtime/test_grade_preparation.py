"""Preparation joins against the packaged extension, without Blender imports."""

import asyncio
from dataclasses import replace
import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile


class GradePreparationTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-components-")
        root = Path(cls.directory.name)
        package = root / "grade_components_test"
        package.mkdir()
        resource = files("tests.perceptual_grade_blender") / "extension.zip"
        with zipfile.ZipFile(resource) as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))
        cls.module = importlib.import_module("grade_components_test.features.grade.preparation")
        cls.settings = importlib.import_module("grade_components_test.kernel.settings")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "grade_components_test" or name.startswith("grade_components_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def preparer(self, **kwargs):
        preparer = self.module.GradePreparer(**kwargs)
        self.addCleanup(preparer.close)
        return preparer

    async def wait_started(self, *events):
        started = await asyncio.gather(*(asyncio.to_thread(event.wait, 10) for event in events))
        self.assertTrue(all(started), "Required preparation component did not start")

    def blocked(self, prepare, started, release):
        def run(*args, **kwargs):
            started.set()
            if not release.wait(10):
                raise RuntimeError("Test did not release a preparation component")
            return prepare(*args, **kwargs)
        return run

    async def test_grade_preparation_and_parameter_assembly_finish_before_join(self):
        traces = []
        coordinator_thread = threading.get_ident()
        preparer = self.preparer(on_timing=lambda *event: traces.append(
            (*event, threading.get_ident())
        ))
        release = threading.Event()
        self.addCleanup(release.set)
        grade_started, parameters_started = threading.Event(), threading.Event()
        parameters_release = threading.Event()
        self.addCleanup(parameters_release.set)
        with (
            patch.object(self.module, "prepare", self.blocked(
                self.module.prepare, grade_started, release)),
            patch.object(self.module, "prepare_parameters", self.blocked(
                self.module.prepare_parameters, parameters_started, parameters_release)),
        ):
            task = asyncio.create_task(preparer.prepare(self.settings.Settings()))
            await self.wait_started(grade_started)
            self.assertFalse(task.done())
            release.set()
            await self.wait_started(parameters_started)
            self.assertFalse(task.done())
            parameters_release.set()
            prepared = await task

        self.assertIsNotNone(prepared.tone.table)
        self.assertFalse(prepared.tone.active)
        self.assertTrue(prepared.full_fields)
        self.assertIsNotNone(prepared.parameters)
        self.assertEqual(set(event[1] for event in traces), {"grade", "join"})
        self.assertTrue(all(event[4] == coordinator_thread for event in traces))

    async def test_tone_revision_builds_a_new_complete_parameter_snapshot(self):
        preparer = self.preparer()
        settings = self.settings.Settings()
        original = await preparer.prepare(settings)
        changed_settings = replace(settings, tone=replace(settings.tone, fit=1))
        changed = await preparer.prepare(changed_settings)
        self.assertIs(changed.tone.settings, changed_settings.tone)
        self.assertIsNotNone(changed.tone.table)
        self.assertFalse(original.parameters.pixels.flags.writeable)
        self.assertFalse(changed.parameters.pixels.flags.writeable)
        self.assertFalse((original.parameters.pixels == changed.parameters.pixels).all())
        self.assertNotEqual(self.module.preparation_signature(settings),
                            self.module.preparation_signature(changed_settings))

    async def test_grade_worker_failure_is_reported_after_retirement(self):
        timings = []

        def record_timing(_signature, name, _started, _finished):
            timings.append(name)
        preparer = self.preparer(on_timing=record_timing)
        grade_error = ValueError("grade preparation failed")
        with patch.object(self.module, "prepare", side_effect=grade_error):
            with self.assertRaises(ValueError) as failure:
                await preparer.prepare(self.settings.Settings())
        self.assertIs(failure.exception, grade_error)
        self.assertEqual(timings[-1], "join")
        self.assertEqual(timings[0], "grade")

    async def test_cancellation_waits_for_physical_retirement(self):
        preparer = self.preparer()
        release = threading.Event()
        self.addCleanup(release.set)
        started = threading.Event()
        with patch.object(self.module, "prepare", self.blocked(
                self.module.prepare, started, release)):
            task = asyncio.create_task(preparer.prepare(self.settings.Settings()))
            await self.wait_started(started)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_async_lane_awaits_aggregate_and_rejects_previews(self):
        runtime_module = importlib.import_module("grade_components_test.runtime.preparation")
        preparer = self.preparer()
        runtime = runtime_module.PreparationRuntime(default_lane="grade")
        self.addCleanup(runtime.close)
        runtime.register_async_lane("grade", preparer.prepare)
        source = object()
        settings = self.settings.Settings()
        with self.assertRaisesRegex(ValueError, "does not support previews"):
            runtime.request(source, "bad-preview", settings, progressive=True)
        runtime.request(source, "grade", settings)
        publications = await asyncio.to_thread(runtime.wait)
        self.assertEqual(len(publications), 1)
        self.assertEqual(publications[0].signature, "grade")
        self.assertIsNone(publications[0].error)
        self.assertIsNotNone(publications[0].prepared.tone.table)
        self.assertIsNotNone(publications[0].prepared.parameters)

    async def test_close_rejects_new_preparation(self):
        preparer = self.preparer()
        preparer.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await preparer.prepare(self.settings.Settings())


if __name__ == "__main__":
    unittest.main()
