from dataclasses import asdict, replace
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
from color_tools.perceptual_grade_reference import Settings as ReferenceSettings, Stack


def bake_until_receipt(job, expected_quality):
    for _ in range(2000):
        receipt = job.advance()
        if receipt is not None:
            quality, prepared = receipt
            if quality == expected_quality:
                return prepared
    raise AssertionError("CPU Stack baker did not produce its requested receipt")


class CPUStackLUTTests(unittest.TestCase):
    def test_mixed_warp_pivots_match_reference_stack(self):
        first = Settings(space="ACEScg", warp=Warp6Settings(
            exposure_stops=(.5, -.25, .375, -.5, .125, .25),
            radial_hue_offset=(4., -3., 1., 0., -2., 3.),
            neutral_protection=.125,
        ))
        second = replace(first, warp=replace(first.warp, neutral_protection=.75))
        settings = (first, second)
        directions = ("FORWARD", "INVERSE")
        grades = tuple(prepare(item, full_fields=True) for item in settings)
        job = StackCPUBackend().create_prepared(
            grades, "ACEScg", True, settings=settings, directions=directions,
        )
        try:
            cube = bake_until_receipt(job, "preview").cube
        finally:
            job.close()

        ids = np.array(((0, 0, 0), (18, 18, 18), (12, 13, 12), (13, 10, 15), (26, 25, 24)))
        source = axis()[::2][ids]
        reference = Stack([ReferenceSettings(warp=asdict(item.warp))
                           for item in settings],
                          directions)
        expected = reference.apply_native(source)
        self.assertGreater(np.max(np.abs(source - expected) / (1. + np.abs(source))), .01)
        np.testing.assert_allclose(cube.values[tuple(ids.T)], expected, rtol=3e-4, atol=3e-4)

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

    def test_unreachable_chroma_is_reported_as_approximate(self):
        settings = Settings(space="ACEScg", appearance=AppearanceSettings(
            chroma_compression_strength=4., saturation_knee=0., compression_slope=.2))
        grade = prepare(settings, full_fields=True)
        job = StackCPUBackend().create_prepared(
            (grade,), "ACEScg", True, settings=(settings,), directions=("INVERSE",),
        )
        try:
            prepared = bake_until_receipt(job, "preview")
        finally:
            job.close()
        self.assertTrue(np.isfinite(prepared.cube.values).all())
        self.assertGreater(prepared.diagnostics["inverse_approximate_vertices"], 0)
        self.assertGreater(prepared.diagnostics["inverse_max_residual"], 1.)

    def test_inverse_opens_hdr_targets_without_reapplying_linear(self):
        settings = Settings(space="ACEScg", linear=LinearSettings(exposure=4.),
                            adaptance=AdaptanceSettings(targets=((20., -10.),) * 4))
        grade = prepare(settings, full_fields=True)
        source = np.array(((.18, .18, .18), (1024., 870., 700.), (820., 1024., 640.)))
        targets = grade.forward_rgb(np.column_stack((source, np.ones(len(source)))))[:, :3]
        job = StackCPUBackend().create_prepared(
            (grade,), "ACEScg", True, settings=(settings,), directions=("INVERSE",),
        )
        try:
            recovered, residual = job._inverse(targets, 0)
        finally:
            job.close()
        self.assertTrue(np.all(residual <= 1.))
        np.testing.assert_allclose(recovered, source, rtol=3.e-6, atol=1.e-8)

    def test_forward_then_inverse_recovers_bright_chromatic_vertices(self):
        settings = Settings(
            space="Linear Rec.2020",
            linear=LinearSettings(exposure=0.25),
            warp=Warp6Settings(radial_hue_offset=(4., -3., 1., 0., -2., 3.),
                               exposure_stops=(.5, -.25, .1, .3, -.5, .2),
                               neutral_protection=.6),
            tone=ToneSettings(fit=1, black_compression_nits=0.15),
            adaptance=AdaptanceSettings(
                targets=((.25, .6), (.3, -.5), (1., -.4), (.5, .15)),
            ),
            appearance=AppearanceSettings(saturation_contrast=.9, shadow_chroma=.2,
                                          chroma_compression_strength=.35, saturation_knee=.35,
                                          compression_slope=.3),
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
