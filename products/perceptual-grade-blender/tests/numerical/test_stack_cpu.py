from dataclasses import replace
from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel.settings import (
    ToningSettings,
    AppearanceSettings,
    LinearSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    from_pg011,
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
    def test_stack_vertices_use_the_live_pg011_forward_and_inverse(self):
        report = json.loads((files("tests.perceptual_grade_blender") / "pg011-fixtures.json").read_text())
        mixed = {case["name"]: case for case in report["cases"]}
        for name in ("mixed", "inverse"):
            case = mixed[name]
            settings, _ = from_pg011(case["controls"])
            grade = prepare(settings)
            direction = "INVERSE" if case["inverse"] else "FORWARD"
            job = StackCPUBackend().create_prepared(
                (grade,), "ACEScg", True, settings=(settings,), directions=(direction,),
            )
            try:
                source = np.asarray(case["xyz"]) @ grade.linear.xyz_to_rgb.T
                if case["inverse"]:
                    rgb, residual = job._inverse(source, 0)
                    np.testing.assert_array_less(residual, 1.)
                else:
                    rgb = job._forward(source, grade)
                expected = np.asarray(case["expected_xyz"])
                error = np.max(np.abs(rgb @ grade.linear.rgb_to_xyz.T - expected), axis=-1)
                limit = np.maximum(report["xyz_absolute_floor"],
                                   report["xyz_relative_limit"] * np.max(np.abs(expected), axis=-1))
                np.testing.assert_array_less(error, limit)
            finally:
                job.close()

    def test_mixed_warp_pivots_match_prepared_grade(self):
        first = Settings(space="ACEScg", warp=Warp6Settings(
            exposure_stops=(.5, -.25, .375, -.5, .125, .25),
            radial_hue_offset=(4., -3., 1., 0., -2., 3.),
            neutral_protection=.125,
        ))
        second = replace(first, warp=replace(first.warp, neutral_protection=.75))
        settings = (first, second)
        directions = ("FORWARD", "INVERSE")
        grades = tuple(prepare(item) for item in settings)
        job = StackCPUBackend().create_prepared(
            grades, "ACEScg", True, settings=settings, directions=directions,
        )
        try:
            cube = bake_until_receipt(job, "preview").cube
        finally:
            job.close()

        ids = np.array(((0, 0, 0), (18, 18, 18), (12, 13, 12), (13, 10, 15), (26, 25, 24)))
        source = axis()[::2][ids]
        rgba = np.column_stack((source, np.ones(len(source))))
        expected = grades[1].inverse_rgb(grades[0].forward_rgb(rgba))[:, :3]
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
        grade = prepare(settings)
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

    def test_inverse_of_saturated_colors_has_no_capacity_cutoff(self):
        settings = Settings(space="ACEScg", appearance=AppearanceSettings(
            saturation_contrast=1.4, shadow_saturation=-.75, highlight_saturation=.75))
        grade = prepare(settings)
        job = StackCPUBackend().create_prepared(
            (grade,), "ACEScg", True, settings=(settings,), directions=("INVERSE",),
        )
        try:
            prepared = bake_until_receipt(job, "preview")
        finally:
            job.close()
        self.assertTrue(np.isfinite(prepared.cube.values).all())
        self.assertEqual(prepared.diagnostics["inverse_approximate_vertices"], 0)
        self.assertLess(prepared.diagnostics["inverse_max_residual"], 1.)

    def test_inverse_diagnostics_measure_stored_float32_vertices(self):
        # Strong desaturation makes the inverse generate large signed colors.
        # Forwarding the unrounded solution misses errors in the published LUT.
        settings = Settings(space="ACEScg", appearance=AppearanceSettings(
            saturation_contrast=.1, saturation_stops=-3.,
            shadow_saturation=-2., highlight_saturation=-2.))
        grade = prepare(settings)
        job = StackCPUBackend().create_prepared(
            (grade,), "ACEScg", True, settings=(settings,), directions=("INVERSE",),
        )
        try:
            prepared = bake_until_receipt(job, "preview")
        finally:
            job.close()

        cube = prepared.cube
        self.assertEqual(cube.values.dtype, np.float32)
        vertices = cube.values.reshape(-1, 3) @ cube.from_lut.T
        rgba = np.column_stack((vertices, np.ones(len(vertices))))
        recovered = grade.forward_rgb(rgba)[:, :3] @ cube.to_lut.T
        coordinates = axis()[::2].astype(np.float32).astype(np.float64)
        targets = np.stack(np.meshgrid(coordinates, coordinates, coordinates, indexing="ij"), axis=-1)
        targets = targets.reshape(-1, 3)
        tolerance = np.maximum(3.e-5, 1.e-4 * np.max(np.abs(targets), axis=1))
        residual = np.max(np.abs(recovered - targets), axis=1) / tolerance
        self.assertGreater(np.max(residual), 1.)
        self.assertEqual(prepared.diagnostics["inverse_approximate_vertices"],
                         np.count_nonzero(residual > 1.))
        np.testing.assert_allclose(prepared.diagnostics["inverse_max_residual"], np.max(residual),
                                   rtol=1.e-8)

    def test_inverse_opens_hdr_targets_without_reapplying_linear(self):
        settings = Settings(space="ACEScg", linear=LinearSettings(exposure=4.),
                            toning=ToningSettings(targets=((20., -10.),) * 5))
        grade = prepare(settings)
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
            tone=ToneSettings(input_ev=(.8, .1, -.25), merged_black_level=.15,
                              midtone_contrast=.2, white_contrast=-.4),
            toning=ToningSettings(
                targets=((.25, .6), (.3, -.5), (1., -.4), (.5, .15), (-.2, .3)),
            ),
            appearance=AppearanceSettings(saturation_contrast=.9, saturation_stops=.2,
                                          shadow_saturation=-.35, highlight_saturation=.3),
        )
        grade = prepare(settings)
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
