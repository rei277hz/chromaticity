"""Numerical contracts for the direct Output experiment."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b22_spec, b27_audit, b27_capacity as model


LOW, HIGH = b22_spec.DENSITY_MIN, b22_spec.DENSITY_MAX


class DirectDensityTests(unittest.TestCase):
    def test_signed_and_strength_sweeps(self):
        report = json.loads(Path(os.environ["B27_AUDIT"]).read_text())
        self.assertEqual(set(report["gamuts"]), {"ap1", "rec2020", "rec709"})
        for gamut, laws in report["gamuts"].items():
            self.assertEqual(set(laws), {"relative", "absolute"})
            for law, results in laws.items():
                with self.subTest(gamut=gamut, law=law):
                    signed = results["signed"]
                    self.assertEqual(signed["samples"], 18 * (round((HIGH - LOW) * 1000) + 1))
                    for field in ("sign_errors", "direction_errors", "reset_errors"):
                        self.assertEqual(signed[field], 0)
                    self.assertLess(signed["max_hue_vector_error"], 1.e-12)
                    primaries = results["full_strength_primaries"]
                    self.assertEqual(primaries["samples"], 31 * 3 * 3 * 7 * 3 * 4)
                    self.assertEqual(primaries["outside_capacity_fraction"], 0., primaries)
                    self.assertEqual(primaries["negative_rgb_fraction"], 0., primaries)
                    sweeps = results["strength_sweeps"]
                    self.assertEqual(tuple(s["density"] for s in sweeps), b27_audit.DENSITIES)
                    for row in sweeps:
                        self.assertEqual(row["chroma_reversals"], 0, row)
                        self.assertEqual(row["lightness_reversals"], 0, row)
                        self.assertEqual(row["relative_chroma_reversals"], 0, row)
                        full = row["gamut"]["1.0"]
                        self.assertLessEqual(full["max_capacity_ratio"], 1. + 1.e-10)
                        self.assertEqual(full["negative_rgb_fraction"], 0., row)
                        # The stress grid includes deliberately out-of-gamut inputs.
                        self.assertGreater(row["gamut"]["0.72"]["negative_rgb_fraction"], 0.)

    def test_table_knots_and_hue_wrap(self):
        table = model.tables()
        self.assertEqual(table.shape, (3, 33, 99))
        self.assertEqual(table.dtype, np.float32)
        self.assertFalse(table.flags.writeable)
        self.assertLess(table.nbytes, 48 * 1024)
        # Skip the limiting rows at zero and infinity.
        x = np.arange(-15., 16.)[:, None]
        a = np.abs(x)
        u = .5 + np.sign(x) * np.maximum.reduce((a / 96., (a - 4.) / 32., (a - 8.) / 16.))
        response = 200. * u / (1. - u)
        ja = 100. * (response * 3.05 / model.AW) ** model.GAMMA
        for gamut, rows in zip(model.GAMUTS, table.astype(float), strict=True):
            primaries = rows[1:-1, :3]
            ends = np.column_stack((primaries[:, 1:], primaries[:, 0] + 360.))
            hue = (primaries[..., None] + (ends - primaries)[..., None] * np.arange(32) / 32.).reshape(31, 96)
            expected = response / rows[1:-1, 3:]
            for shift in (-360., 0., 360.):
                np.testing.assert_allclose(model.capacity(hue + shift, ja, gamut), expected, rtol=2.e-12)
            for offset in (-1.e-7, 1.e-7):
                np.testing.assert_allclose(model.capacity(hue + offset, -ja, gamut), expected, rtol=1.e-6)

    def test_two_direct_lookups_per_pixel(self):
        samples = np.array([[10., 50., 5.], [-1., -40., 10.], [3., 10., -4.]])
        for law in model.LAWS:
            with patch.object(model, "capacity", wraps=model.capacity) as lookup:
                model.compress(samples, .55, .4, .72, law)
                self.assertEqual(lookup.call_count, 2)
                for call in lookup.call_args_list:
                    self.assertEqual(np.broadcast(*call.args[:2]).size, len(samples))

    def test_zero_density_shoulder(self):
        ratios = np.array([.1, .55, .8, 1., 1.1, 2., 1.e6])
        x = np.maximum(0., ratios - .55) / .45
        target = np.minimum(.55, ratios) + .45 * x / (1. + np.sqrt(x))**2
        for gamut in model.GAMUTS:
            boundary = model.capacity(0., 40., gamut)
            points = np.column_stack((np.full_like(ratios, 40.), ratios * boundary, np.zeros_like(ratios)))
            for s in (.72, 1.):
                left, right = (model.compress(points, .55, 0., s, law, gamut) for law in model.LAWS)
                np.testing.assert_array_equal(left, right)
                np.testing.assert_array_equal(left[:, 0], points[:, 0])
                np.testing.assert_allclose(left[:, 1] / boundary, (1. - s) * ratios + s * target, rtol=1.e-12)

    def test_relative_rescales_the_incoming_shoulder(self):
        for gamut in model.GAMUTS:
            b = model.capacity(0., 100., gamut)
            # At C=B0 the half-power shoulder retains a quarter of the excess.
            ratio = .28 + .72 * (.55 + .45 * .25)
            for d in (LOW, -.4, .2, HIGH):
                ja = -100. * np.exp2(4. * d * (ratio / (1. + ratio) - .5))
                c = ratio * model.capacity(0., ja, gamut)
                point = model.compress([-100., b, 0.], .55, d, .72, "relative", gamut)
                np.testing.assert_allclose(point, [ja, c, 0.], rtol=1.e-12)

    def test_neutral_black_and_knee(self):
        samples = np.array([[0., 0., 0.], [0., 12., -4.], [1.e-9, 0., 0.], [-100., 0., 0.], [1.e6, 0., 0.]])
        for law in model.LAWS:
            for gamut in model.GAMUTS:
                for d in (LOW, 0., HIGH):
                    q = model.compress(samples, .55, d, .75, law, gamut)
                    np.testing.assert_array_equal(q, [samples[0], [0., 3., -1.], *samples[2:]])
                    # Set the knee directly from a known input and its boundary.
                    b = model.capacity(0., 100., gamut)
                    jb = 100. * np.exp2(4. * d * (.5 - .2))
                    k = .25 * b / (b if law == "relative" else model.capacity(0., jb, gamut))
                    p = np.array([[100., .25 * b, 0.]])
                    np.testing.assert_array_equal(model.compress(p, k + 1.e-10, d, 1., law, gamut), p)
                    np.testing.assert_allclose(model.compress(p, k - 1.e-10, d, 1., law, gamut), p, rtol=1.e-12)

    def test_absolute_boundary_crossing(self):
        for gamut in model.GAMUTS:
            b = model.capacity(0., 100., gamut)
            for d in (LOW, -.2, .4, HIGH):
                # Choose a Strength whose chroma blend lands exactly on the boundary.
                c = 4. * b
                jb = 100. * np.exp2(4. * d * (.5 - .8))
                cb = model.capacity(0., jb, gamut)
                x = (c / cb - .55) / .45
                target = cb * (.55 + .45 * x / (1. + np.sqrt(x))**2)
                s = (c - cb) / (c - target)
                self.assertTrue(0. < s < 1.)
                for delta in (-1.e-9, 0., 1.e-9):
                    q = model.compress([[100., c, 0.]], .55, d, s + delta, "absolute", gamut)
                    np.testing.assert_allclose(q[0], [jb, cb, 0.], rtol=1.e-7)
                # Input near the boundary exercises the coincident anchors.
                p = np.array([[100., b * f, 0.] for f in (1. - 1.e-9, 1., 1. + 1.e-9)])
                q = model.compress(p, .55, d, .72, "absolute", gamut)
                np.testing.assert_allclose(q[[0, 2]], q[[1, 1]], rtol=1.e-7)

    def test_signed_xyz_and_batched_rendering(self):
        # First pixel is from SRIC_hdm-vmlab-hdr.01018.exr at (679, 843).
        xyz = np.array([[[2.29702234, -.165475994, 17.48924255], [0., 0., 0.]],
                        [[1.e4, 5.e4, 3.e5], [-1.e-6, -1.e-7, 1.e-5]]], dtype=np.float32)
        q = model.enter_xyz(xyz)
        self.assertAlmostEqual(q[0, 0, 0], -13.28, delta=.02)
        np.testing.assert_allclose(model.exit_xyz(q), xyz, rtol=1.e-9, atol=1.e-12)
        settings = {law: dict(knee=.55, density=-.4, strength=.72, law=law) for law in model.LAWS}
        for gamut in model.GAMUTS:
            batched = model.apply_variants(xyz, gamut, settings)
            for law, controls in settings.items():
                np.testing.assert_array_equal(model.apply_xyz(xyz, .55, .4, 0., law, gamut), xyz)
                output = model.apply_xyz(xyz, gamut=gamut, **controls)
                self.assertEqual(output.dtype, np.float32)
                self.assertTrue(np.isfinite(output).all())
                np.testing.assert_array_equal(batched[law], output)
                expected = model.exit_xyz(model.compress(q, gamut=gamut, **controls))
                np.testing.assert_allclose(output, expected, rtol=1.e-6, atol=1.e-10)
