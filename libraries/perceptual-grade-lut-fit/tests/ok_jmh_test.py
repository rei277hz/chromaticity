"""Independent ACES 2 JMh oracle and grading extension checks."""
import json
import unittest

import jax
import numpy as np
import PyOpenColorIO as ocio

from color_tools.color_core.aces2 import ACESCG_TO_AP0, AP0_TO_ACESCG
from color_tools.perceptual_grade_lut_fit import ap1_guard, linear, ok_jmh as jmh, ok_jmh_audit, pg01_spec as spec


def _ocio(values, *, inverse=False):
    transform = ocio.FixedFunctionTransform(
        style=ocio.FIXED_FUNCTION_ACES_RGB_TO_JMH_20,
        params=[.7347, .2653, 0., 1., .0001, -.077, .32168, .33767],
        direction=ocio.TRANSFORM_DIR_INVERSE if inverse else ocio.TRANSFORM_DIR_FORWARD)
    processor = ocio.Config.CreateRaw().getProcessor(transform).getDefaultCPUProcessor()
    result = np.array(values, dtype=np.float32, order="C", copy=True)
    processor.applyRGB(result)
    return result.astype(float)


class JMhTests(unittest.TestCase):
    def test_ocio_reference_domain(self):
        # Same AP1 × 4 corners and ACES2065-1 ColorChecker inputs as the
        # OpenColorIO 2.5 aces_rgb_to_jmh_20 reference test.
        corners = 4. * np.vstack((np.eye(3), 1. - np.eye(3))) @ ACESCG_TO_AP0.T
        patches = np.array([
            [.11877, .08709, .05895], [.40002, .31916, .23736], [.18476, .20398, .31311],
            [.10901, .13511, .06493], [.26684, .24604, .40932], [.32283, .46208, .40606],
            [.38605, .22743, .05777], [.13822, .13037, .33703], [.30202, .13752, .12758],
            [.09310, .06347, .13525], [.34876, .43654, .10613], [.48655, .36685, .08061],
            [.08732, .07443, .27274], [.15366, .25692, .09071], [.21742, .07070, .05130],
            [.58919, .53943, .09157], [.30904, .14818, .27426], [.14901, .23378, .35939],
        ])
        ap0 = np.vstack((corners, patches, [[.11, .02, .04], [.71, .51, .81], [.43, .82, .71]]))
        polar = _ocio(ap0)
        j, m, h = polar.T
        h = np.deg2rad(h)
        expected = np.column_stack((j, m * np.cos(h), m * np.sin(h)))
        actual = np.asarray(jmh.enter(ap0 @ AP0_TO_ACESCG.T))
        np.testing.assert_allclose(actual, expected, atol=.0003, rtol=1.e-5)
        np.testing.assert_allclose(jmh.leave(expected) @ ACESCG_TO_AP0.T, _ocio(polar, inverse=True),
                                   atol=2.e-5, rtol=1.e-5)

    def test_capacity_audit(self):
        report = ok_jmh_audit.audit()
        json.dumps(report, allow_nan=False)
        self.assertGreater(report["opened_samples"], 0)
        self.assertGreater(report["min_log_slope"], 0.)
        self.assertEqual(jmh.tables().shape, (3, 33, 99))
        for gamut, row in report["gamuts"].items():
            self.assertEqual(row["knots"], 33 * 96)
            self.assertLessEqual(row["max_overestimate"], 1.e-10)
            self.assertGreaterEqual(row["minimum_rgb_fraction"], -1.e-10)
            point = row["lowest_cell"]
            self.assertGreaterEqual(point["table_log_slope"] + 1.e-7, row["elasticity"][0])
            lo, hi = point["nits_range"]
            self.assertGreater(point["nits"], lo)
            if hi is not None:
                self.assertLess(point["nits"], hi)
            light = jmh.neutral(point["nits"])
            derivative = jax.grad(lambda x: jmh.capacity(point["hue"], x, gamut))(light)
            measured = derivative * light / jmh.capacity(point["hue"], light, gamut)
            self.assertAlmostEqual(float(measured), point["table_log_slope"], places=7)
            # Cross-check the implicit RGB derivative against two fresh
            # direct crossings around the same interior probe.
            step = 5.e-5
            radii = np.asarray(jmh._radius(light * np.exp([-step, step])))
            direct = radii * jmh._direct(jmh._matrix(gamut), point["hue"], radii / (radii + .5))
            slope = np.log(direct[1] / direct[0]) / (2. * step)
            self.assertAlmostEqual(slope, point["direct_log_slope"], delta=.001)

    def test_signed_and_zero_j_retain_the_opponent_axes(self):
        # The standard display function intentionally collapses these colors.
        points = np.array([[0., 0., 0.], [0., 12., -4.], [-100., 20., 10.],
                           [-.25, -500., 300.], [5000., 3.e4, -1.e4]])
        scene = jmh.leave(points)
        np.testing.assert_allclose(jmh.enter(scene), points, rtol=1.e-11, atol=2.e-11)
        np.testing.assert_allclose(jmh.enter(-scene), -points, rtol=1.e-11, atol=2.e-11)
        np.testing.assert_array_equal(_ocio(np.asarray(scene[2:3]) @ ACESCG_TO_AP0.T), 0.)
        self.assertTrue(np.isfinite(jax.grad(lambda x: jmh.leave(x).sum())(points)).all())
        self.assertTrue(np.isfinite(jax.grad(lambda x: jmh.enter(x).sum())(scene)).all())

    def test_neutral_mapping_and_open_join(self):
        cal = jmh.calibration()
        self.assertEqual(cal["chroma_scale"], 1.)
        self.assertEqual(cal["opponent_gain"], 15480.)
        join = 27.13**(1. / .42) / cal["fl"] * spec.REFERENCE
        levels = np.array([-1.e8, -join, -203., -.01, 0., .01, 203., join, 1.e8])
        gray = np.repeat((levels / spec.REFERENCE)[:, None], 3, axis=1)
        axis = jmh.enter(gray)
        height = jmh.neutral(levels)
        self.assertAlmostEqual(float(height[-3]), 100., places=12)
        self.assertTrue(np.all(np.diff(height) > 0.))
        np.testing.assert_array_equal(axis[:, 1:], 0.)
        np.testing.assert_allclose(axis[:, 0], height, rtol=1.e-13)
        np.testing.assert_allclose(jmh.nits(height), levels, rtol=1.e-13)
        np.testing.assert_allclose(jmh.leave(axis), gray, rtol=1.e-13)
        slope = jax.grad(jmh.neutral)
        for sign in (-1., 1.):
            expected = slope(sign * join)
            for delta in (-1.e-8, 1.e-8):
                np.testing.assert_allclose(slope(sign * join * (1. + delta)), expected, rtol=1.e-7)

    def test_capacity_continuity_and_signed_symmetry(self):
        light = np.geomspace(1.e-6, 1.e5, 65)[:, None]
        hue = np.linspace(-180., 180., 361)
        for gamut in ap1_guard.GAMUTS:
            boundary = jmh.capacity(hue, light, gamut)
            np.testing.assert_array_equal(boundary, jmh.capacity(hue, -light, gamut))
            np.testing.assert_array_equal(jmh.capacity(hue, 0., gamut), 0.)
            np.testing.assert_allclose(boundary, jmh.capacity(hue + 360., light, gamut), rtol=1.e-13)
            self.assertTrue(np.all(np.diff(boundary, axis=0) > 0.))
            # Sweep either side of all 96 moving sector boundaries per row.
            table = jmh.tables()[jmh.grid.GAMUTS.index(gamut)].astype(float)
            u = jmh.grid._response_grid(1)[1:-1, None]
            j = 100. * (.5 * u / ((1. - u) * jmh.calibration()["white_response"]))**jmh.calibration()["gamma"]
            knots = jmh.grid._angles(table[1:-1, :3], 1)
            left = jmh.capacity(knots - 1.e-8, j, gamut)
            right = jmh.capacity(knots + 1.e-8, j, gamut)
            np.testing.assert_allclose(left, right, rtol=1.e-7)
            angle = np.deg2rad(hue)
            points = np.stack((np.broadcast_to(light, boundary.shape),
                               boundary * np.cos(angle), boundary * np.sin(angle)), axis=-1)
            rgb = np.asarray(jmh.leave(points)) @ (ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65).T
            self.assertGreaterEqual((rgb.min(axis=-1) / rgb.max(axis=-1)).min(), -1.e-10)
