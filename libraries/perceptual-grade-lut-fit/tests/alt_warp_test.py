"""Warp substudies preserve signed density, neutral points and circular order."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_warp as model, alt_warp_checks as checks, control_hue as study, full, warp,
)


def settings():
    theta = study.BASELINE.reset.copy()
    anchors = theta[full.WARP][:-1].reshape((6, 5))
    anchors[:, 0] = [-.5, .25, .1, -.38, .5, 0.]
    anchors[:, 1] = [-95., 150., 0., 30., -75., 100.]
    anchors[:, 2] = [164., 159., 178., -165., -169., -163.]
    anchors[:, 3] = [-1., -.2, 1., .2, -.7, .1]
    anchors[:, 4] = [90., 0., -90., 45., -72., -10.]
    return theta


class AlternativeWarpTest(unittest.TestCase):
    def test_matching_and_reset(self):
        z = study.BASELINE.origin.copy()
        z[model._EXPOSURES] = [0., .3, .2, .5, .8, 1.]
        before = z[model._EXPOSURES] - .5
        for option, amount in (("exposure-1", 1.), ("exposure-2", 2.)):
            options = (option,)
            start = z.copy()
            model.start(options, start, False)
            theta = study.decode(start, study.BASELINE.mask("xyz"), study.BASELINE)
            np.testing.assert_allclose(model.physical(options, theta)[model._EXPOSURES], before)
            self.assertEqual(model.physical(options, settings())[model._EXPOSURES][-2], amount)
        points = checks._probes()
        for option in model.OPTIONS:
            with self.subTest(option=option):
                result = model.apply((option,), study.BASELINE.reset, points)
                np.testing.assert_allclose(result, points, atol=2.e-11)
        theta = settings()
        # Match the original for identical primary settings, including protection.
        expanded = theta.copy()
        expanded[model._EXPOSURES] *= .5
        np.testing.assert_allclose(model.apply(("exposure-1",), expanded, points),
                                   model.apply((), theta, points), atol=1.e-10)

    def test_hues_and_density(self):
        anchors = jnp.asarray(settings()[full.WARP][:-1].reshape((6, 5)))
        h = jnp.linspace(-180., 180., 3601)
        i, t = warp.sector_fraction(h)
        starts = jnp.arange(6)
        for options in [(x,) for x in model.OPTIONS] + [("hue-geometric", "hue-cubic")]:
            with self.subTest(options=options):
                gain, stops = model.shape(options, anchors, i, t)
                self.assertGreater(float(gain.min()), 0.)
                self.assertTrue(np.all(np.abs(stops) <= model._multiplier(options) * .5 + 1.e-10))
                a, s = model.shape(options, anchors, starts, jnp.zeros(6))
                np.testing.assert_allclose(a, 1. + .01 * anchors[:, 1])
                np.testing.assert_allclose(s, anchors[:, 0] * model._multiplier(options))
                np.testing.assert_allclose(model._bell(options, jnp.array([0., .5, 1.])), [0., 1., 0.])
                delta = model.hue_segment(options, anchors, i, t) + anchors[i, 2] - 60. * t
                unwrapped = np.unwrap(np.asarray(delta + h), period=360.)
                self.assertTrue(np.all(np.diff(unwrapped) > 0.))
                self.assertAlmostEqual(unwrapped[-1] - unwrapped[0], 360.)

    def test_inverse(self):
        theta = settings()
        rng = np.random.default_rng(91)
        points = rng.normal(size=(512, 3)) * 60.
        for options in [
            (), ("compensation-half", "density-protect", "exposure-1", "hue-geometric"),
            ("compensation-none", "exposure-cubic", "density-rational", "bell-quadratic", "density-multiply"),
            ("compensation-quadratic", "density-cubic", "hue-cubic", "exposure-2", "hue-arithmetic"),
        ]:
            with self.subTest(options=options):
                check = checks.screen(options, theta, points)
                self.assertTrue(check["passed"], check)
                self.assertGreater(check["min_rate"], 0.)
                self.assertEqual(len(checks.curves(options, theta)["Hue shift (°)"][1]), 361)
                direction = jnp.linspace(-1.e-6, 1.e-6, len(theta))
                rows = jnp.asarray(points[:12])
                cost = lambda q: model.apply(options, q, rows).sum()
                g = jax.grad(cost)(jnp.asarray(theta))
                self.assertTrue(np.isfinite(g).all())
                np.testing.assert_allclose(g @ direction,
                                           (cost(theta + direction) - cost(theta - direction)) * .5,
                                           atol=2.e-7, rtol=1.e-5)
