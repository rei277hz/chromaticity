"""Audit the exact capacity table used by all three PG 0.1.1 implementations."""
import json
import os
from pathlib import Path
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ok_jmh, ok_model, pg011_model as model, pg011_reference as ref, pg011_spec as spec,
)


compress = jax.jit(model.compress, static_argnames=("gamut",))


def polar(j, c, hue):
    j, c, angle = np.broadcast_arrays(j, c, np.deg2rad(hue))
    return np.stack((j, c * np.cos(angle), c * np.sin(angle)), axis=-1)


class OutputTests(unittest.TestCase):
    def test_calibration_reproduces_public_spec(self):
        report = json.loads(Path(os.environ["AUDIT"]).read_text())
        self.assertEqual(report["model"], spec.MODEL)
        self.assertEqual(report["sha256"], model.calibration_sha256())
        self.assertEqual(report["order"], ["ap1", "rec2020", "rec709"])
        self.assertGreater(report["min_log_slope"], 0.)
        for name in ("to_cones", "to_ap1", "xyz_d65_to_cones", "cones_to_xyz_d65"):
            np.testing.assert_allclose(report[name], getattr(spec, name.upper()), rtol=1.e-13)
        for key in ("fl", "gamma", "opponent_gain", "white_response"):
            self.assertAlmostEqual(report["calibration"][key], getattr(spec, key.upper()))
        np.testing.assert_allclose(spec.AB_TO_RESPONSE, ok_jmh._AB_TO_RESPONSE, atol=1.e-15)
        for row in report["gamuts"].values():
            self.assertEqual(row["samples"], 96256)
            self.assertEqual(row["max_overestimate"], 0.)
        np.testing.assert_array_equal(model.tables(), ok_jmh.tables())
        nits = np.array([-1.e7, -203., -1.e-8, 0., 1.e-8, 203., 1000., 1.e7])
        neutral = np.array([spec.neutral(x) for x in nits])
        np.testing.assert_allclose(neutral, ok_jmh.neutral(nits), rtol=1.e-13)
        np.testing.assert_allclose([spec.nits(j) for j in neutral], nits, rtol=1.e-13)

    def test_density_units_and_forward_only_contract(self):
        self.assertEqual(spec.LIMITS["compression_density"], (-.6, 1.))
        self.assertEqual(spec.DEFAULTS["compression_density"], 0.)
        self.assertNotIn("compression_density", spec.GRADE_NAMES)
        d = ref.DESIGN
        self.assertFalse(d.mask("xyz")[model.DENSITY])
        self.assertTrue(d.mask("aces")[model.DENSITY])
        for unit, density in ((0., -.6), (.125, -.4), (.375, 0.), (1., 1.)):
            z = d.origin.copy()
            z[model.DENSITY] = unit
            theta = model.decode(z, d.mask("aces"), d)
            self.assertAlmostEqual(float(theta[model.DENSITY]), density)
            self.assertAlmostEqual(ref.slider_values(theta)["compression_density"], density)
        for bad in (-.601, 1.001):
            with self.assertRaises(ValueError):
                ref.Settings(compression_density=bad)
        with self.assertRaises(ValueError):
            ref.evaluate_stage("output", [[1., .2, .3]], inverse=True, gamut="ap1")

    def test_capacity_and_signed_shoulder_match_frozen_relative(self):
        j, hue, ratio = np.meshgrid(
            [-1.e5, -30., -1.e-6, 1.e-8, 1., 50., 100., 1.e6],
            [-360., -180., -.00001, 0., 31., 121., 277., 360., 720.],
            [0., .25, .55, .5500001, 1., 3., 1.e5],
        )
        for gamut in ("ap1", "rec2020", "rec709"):
            b = ok_jmh.capacity(hue, j, gamut)
            np.testing.assert_allclose(model.capacity(hue, j, gamut), b, rtol=2.e-12)
            points = polar(j, ratio * b, hue)
            for knee, density, strength in ((.55, -.4, .72), (.55, .4, .72), (.55, 0., 1.),
                                            (.55, -.6, 1.), (0., -.6, .5), (spec.KNEE_MAX, 1., 1.)):
                with self.subTest(gamut=gamut, knee=knee, density=density, strength=strength):
                    expected = ok_model.compress(points, knee, density, strength, gamut, "jmh")
                    actual = compress(points, knee, density, strength, gamut)
                    self.assertEqual(actual.dtype, np.float64)
                    np.testing.assert_allclose(actual, expected, rtol=5.e-11, atol=1.e-12)

    def test_direct_geometry_at_different_capacities(self):
        # Work entirely in fractions of B. The compressed fraction depends
        # on the shoulder alone, even when Density moves absolute chroma.
        ratios = np.array([.25, .55, .8, 1., 2., 10., 1.e5])
        excess = np.maximum(ratios - .55, 0.) / .45
        target = np.minimum(ratios, .55) + .45 * excess / (1. + np.sqrt(excess))**2
        for gamut in ("ap1", "rec2020", "rec709"):
            for density in (-.6, 0., 1.):
                b = model.capacity(0., -100., gamut)
                points = polar(-100., ratios * b, 0.)
                previous = ratios
                previous_absolute = points[:, 1]
                for s in (0., .25, .72, 1.):
                    u = (1. - s) * ratios + s * target
                    delta = u / (u + 1.) - ratios / (ratios + 1.)
                    expected = -100. * np.exp2(4. * density * delta)
                    result = np.asarray(compress(points, .55, density, s, gamut))
                    normalized = result[:, 1] / model.capacity(0., result[:, 0], gamut)
                    np.testing.assert_allclose(result[:, 0], expected, rtol=1.e-12)
                    np.testing.assert_allclose(normalized, u, rtol=1.e-12)
                    self.assertTrue(np.all(normalized <= previous * (1. + 1.e-12)))
                    self.assertTrue(np.all(result[:, 1] <= previous_absolute * (1. + 1.e-12)))
                    previous_absolute = result[:, 1]
                    previous = normalized
                self.assertTrue(np.all(normalized <= 1.))

    def test_exact_bypass_neutrals_and_zero_capacity(self):
        points = np.array([[0., 0., 0.], [0., 12., -4.], [-1.e-9, 0., 0.], [50., 0., 0.],
                           [-100., -150., 80.], [1.e5, -1.e6, 1.e6]])
        expected = points[:4].copy()
        expected[1] *= .25
        for gamut in ("ap1", "rec2020", "rec709"):
            for d in (-.6, 0., 1.):
                np.testing.assert_array_equal(compress(points, .55, d, 0., gamut), points)
                np.testing.assert_array_equal(compress(points, .55, d, .75, gamut)[:4], expected)
                c = .25 * model.capacity(0., 100., gamut)
                low = np.array([[100., c, 0.]])
                np.testing.assert_array_equal(compress(low, .25 + 1.e-8, d, 1., gamut), low)
                np.testing.assert_allclose(compress(low, .25 - 1.e-8, d, 1., gamut), low, rtol=1.e-10)

