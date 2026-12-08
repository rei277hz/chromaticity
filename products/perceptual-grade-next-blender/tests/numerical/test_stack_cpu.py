import unittest

import numpy as np

from color_tools.kernel.settings import (
    AdaptanceSettings,
    AppearanceSettings,
    LinearSettings,
    OutputSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
)
from color_tools.kernel.prepare import prepare
from color_tools.kernel.lut import axis
from color_tools.features.grade.stack.lut_cpu import StackCPUBackend


def bake_until_receipt(job, expected_quality):
    for _ in range(2000):
        receipt = job.advance()
        if receipt is not None:
            quality, prepared = receipt
            if quality == expected_quality:
                return prepared
    raise AssertionError("CPU Stack baker did not produce its requested receipt")


class CPUStackLUTTests(unittest.TestCase):
    def test_empty_stack_builds_the_full_identity_cube(self):
        backend = StackCPUBackend()
        job = backend.create_prepared((), "ACEScg", False, settings=(), directions=())
        try:
            prepared = bake_until_receipt(job, "full")
        finally:
            job.close()

        self.assertEqual(prepared.backend, "CPU")
        self.assertEqual(prepared.cube.size, 65)
        self.assertTrue(np.isfinite(prepared.cube.values).all())
        coordinates = np.asarray(axis(), dtype=np.float32)
        for index in ((0, 0, 0), (16, 32, 48), (64, 64, 64)):
            expected = coordinates[list(index)]
            np.testing.assert_allclose(prepared.cube.values[index], expected,
                                       atol=2e-4, rtol=2e-6)
        np.testing.assert_allclose(
            prepared.cube.edge_values[0, -1],
            0., atol=0., rtol=0.,
        )
        np.testing.assert_allclose(
            prepared.cube.edge_values[1, :, -1],
            0., atol=0., rtol=0.,
        )
        np.testing.assert_allclose(
            prepared.cube.edge_values[2, :, :, -1],
            0., atol=0., rtol=0.,
        )
        self.assertTrue(np.isfinite(prepared.cube.edge_values).all())

    def test_default_forward_grade_bakes_full_finite_lut(self):
        settings = Settings(space="ACEScg")
        grade = prepare(settings, full_fields=True)
        backend = StackCPUBackend()
        job = backend.create_prepared(
            (grade,), "ACEScg", False, settings=(settings,), directions=("FORWARD",),
        )
        try:
            prepared = bake_until_receipt(job, "full")
        finally:
            job.close()

        cube = prepared.cube
        self.assertEqual(prepared.backend, "CPU")
        self.assertEqual(cube.size, 65)
        self.assertTrue(np.isfinite(cube.values).all())
        self.assertTrue(np.isfinite(cube.edge_values).all())
        for index in ((0, 0, 0), (32, 32, 32), (64, 64, 64)):
            with self.subTest(index=index):
                source = np.asarray(axis(), dtype=np.float32)[list(index)]
                working = source @ cube.from_lut.T
                rgba = np.append(working, 1.)[None, :]
                expected = grade.forward_rgb(rgba)[0, :3] @ cube.to_lut.T
                np.testing.assert_allclose(cube.values[index], expected,
                                           atol=5e-4, rtol=1e-5)

    def test_forward_then_inverse_recovers_bright_chromatic_vertices(self):
        settings = Settings(
            space="Linear Rec.2020",
            linear=LinearSettings(exposure=0.25),
            warp=Warp6Settings(radial_hue_offset=(4., -3., 1., 0., -2., 3.)),
            tone=ToneSettings(fit=1, black_compression_nits=0.15),
            adaptance=AdaptanceSettings(
                targets=((.25, .6), (.3, -.5), (1., -.4), (.5, .15)),
                half_saturation=.5,
            ),
            appearance=AppearanceSettings(chroma_gain=1.1, chroma_contrast=0.9),
            output=OutputSettings(
                density=0.06, saturation_compression=True,
                saturation_knee=.45, saturation_ceiling=1.1,
            ),
        )
        grade = prepare(settings, full_fields=True)
        backend = StackCPUBackend()
        job = backend.create_prepared(
            (grade, grade), "Linear Rec.2020", True,
            settings=(settings, settings),
            directions=("FORWARD", "INVERSE"),
        )
        try:
            prepared = bake_until_receipt(job, "preview")
        finally:
            job.close()

        self.assertEqual(prepared.cube.size, 33)
        self.assertEqual(prepared.backend, "CPU")
        self.assertTrue(np.isfinite(prepared.cube.values).all())
        residual = prepared.diagnostics["inverse_max_residual"]
        approximate = prepared.diagnostics["inverse_approximate_vertices"]
        self.assertTrue(np.isfinite(residual))
        self.assertGreaterEqual(approximate, 0)
        self.assertLessEqual(approximate, prepared.cube.size ** 3)
        self.assertEqual(approximate > 0, residual > 1.)
        coordinates = np.asarray(axis()[::2], dtype=np.float32)
        for index in ((8, 12, 10), (16, 16, 18), (31, 27, 30)):
            with self.subTest(index=index):
                expected = coordinates[list(index)]
                error = np.max(np.abs(prepared.cube.values[index] - expected))
                scale = 1. + np.max(np.abs(expected))
                self.assertLess(float(error / scale), 3e-4,
                                str(prepared.diagnostics))


if __name__ == "__main__":
    unittest.main()
