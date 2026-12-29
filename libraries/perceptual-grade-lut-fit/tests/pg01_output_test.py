"""PG 0.1 relative chroma, the scored NumPy reference and trainable JAX controls."""
import json
import os
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b27_capacity as study, pg01_model as model, pg01_reference as ref, pg01_spec as spec,
)


compress = jax.jit(model.compress, static_argnames=("gamut",))


def polar(j, c, hue):
    j, c, angle = np.broadcast_arrays(j, c, np.deg2rad(hue))
    return np.stack((j, c * np.cos(angle), c * np.sin(angle)), axis=-1)


class OutputTests(unittest.TestCase):
    def test_density_range_bounds_every_cell_and_exercises_every_step(self):
        report = json.loads(Path(os.environ["PG01_AUDIT"]).read_text())
        self.assertEqual(report["calibration_sha256"], model.calibration_sha256())
        self.assertEqual(set(report["gamuts"]), set(study.GAMUTS))
        for gamut, laws in report["gamuts"].items():
            with self.subTest(gamut=gamut):
                row = laws[model.OUTPUT_LAW]
                bound = row["absolute_chroma_bounds"]
                self.assertEqual(bound["cells"], 32 * 96)
                self.assertGreater(bound["min_log_slope"], 0.)
                self.assertEqual(row["signed"]["samples"], 1601 * 18)
                densities = [s["density"] for s in row["strength_sweeps"]]
                self.assertEqual((min(densities), max(densities)), spec.LIMITS["compression_density"])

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
        for gamut in study.GAMUTS:
            b = study.capacity(hue, j, gamut)
            np.testing.assert_allclose(model.capacity(hue, j, gamut), b, rtol=2.e-12)
            points = polar(j, ratio * b, hue)
            for knee, density, strength in ((.55, -.4, .72), (.55, .4, .72), (.55, 0., 1.),
                                            (.55, -.6, 1.), (0., -.6, .5), (spec.KNEE_MAX, 1., 1.)):
                with self.subTest(gamut=gamut, knee=knee, density=density, strength=strength):
                    expected = study.compress(points, knee, density, strength, "relative", gamut)
                    actual = compress(points, knee, density, strength, gamut)
                    self.assertEqual(actual.dtype, np.float64)
                    np.testing.assert_allclose(actual, expected, rtol=5.e-11, atol=1.e-12)

    def test_direct_geometry_at_different_capacities(self):
        # Work entirely in fractions of B. The compressed fraction depends
        # on the shoulder alone, even when Density moves absolute chroma.
        ratios = np.array([.25, .55, .8, 1., 2., 10., 1.e5])
        excess = np.maximum(ratios - .55, 0.) / .45
        target = np.minimum(ratios, .55) + .45 * excess / (1. + np.sqrt(excess))**2
        for gamut in study.GAMUTS:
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
        for gamut in study.GAMUTS:
            for d in (-.6, 0., 1.):
                np.testing.assert_array_equal(compress(points, .55, d, 0., gamut), points)
                np.testing.assert_array_equal(compress(points, .55, d, .75, gamut)[:4], expected)
                c = .25 * model.capacity(0., 100., gamut)
                low = np.array([[100., c, 0.]])
                np.testing.assert_array_equal(compress(low, .25 + 1.e-8, d, 1., gamut), low)
                np.testing.assert_allclose(compress(low, .25 - 1.e-8, d, 1., gamut), low, rtol=1.e-10)

    def test_fitter_chart_and_public_output_agree_with_study(self):
        xyz = np.array([[2.29702234, -.165475994, 17.48924255], [.1, .4, 1.4], [0., 0., 0.],
                        [-.2, -.1, .25], [3., 5., 1.], [45., 10., 2.]])
        points = study.enter_xyz(xyz)
        for density in (-.6, 1.):
            controls = dict(compression_knee=.55, compression_density=density, compression_strength=.72)
            theta = ref.parameters(controls)
            expected = study.compress(points, .55, density, .72, "relative", "ap1")
            np.testing.assert_allclose(ref.DESIGN.finish_chart(theta, points, None), expected,
                                       rtol=1.e-11, atol=1.e-11)
            for gamut in study.GAMUTS:
                mapped = study.compress(points, .55, density, .72, "relative", gamut)
                actual = ref.evaluate_stage("output", xyz, controls, gamut=gamut)
                np.testing.assert_allclose(actual, study.exit_xyz(mapped), rtol=1.e-9, atol=1.e-10)

    def test_finite_gradients_including_strength_reset(self):
        points = jnp.array([[0., 0., 0.], [0., 12., -4.], [100., 0., 0.], [1.e-6, 20., -10.],
                            [-50., 150., 10.], [50., 180., 30.]])
        for gamut in study.GAMUTS:
            grad = jax.jit(jax.grad(lambda p, sliders: model.compress(p, *sliders, gamut).sum(),
                                    argnums=(0, 1)))
            for sliders in ([.65, 0., 0.], [0., -.6, .8], [spec.KNEE_MAX, 1., 1.], [.65, 0., .7]):
                dp, ds = grad(points, jnp.array(sliders))
                self.assertTrue(np.isfinite(dp).all() and np.isfinite(ds).all())
            self.assertTrue(np.all(np.abs(ds) > 1.e-6))
            # At zero Density, the Strength derivative of absolute chroma
            # is the entire distance to the full shoulder, even at reset.
            b = float(model.capacity(0., 100., gamut))
            sample = jnp.array([[100., b, 0.]])
            _, ds = grad(sample, jnp.array([.55, 0., 0.]))
            self.assertAlmostEqual(float(ds[2]) / b, -.75 * .45, places=11)

