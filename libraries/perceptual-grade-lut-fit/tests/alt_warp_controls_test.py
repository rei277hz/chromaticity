"""Matched starts, destination lookup, gradients and inversion of reduced Warp controls."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_warp, alt_warp_checks, alt_warp_controls as law, control_density, control_hue as prior,
    control_protection, control_toning, full,
)


def settings(options):
    base = prior.BASELINE
    unit, active = base.origin.copy(), base.mask("aces")
    law.configure(options, list(base.names()), base.reset.copy(), active)
    controls = unit[full.WARP][:-1].reshape(6, 5)
    controls[:, 0] = [0., .7, .5, 1., .1, .9]
    controls[:, 1] = [0., .45, .6, 1., .8, .3]
    controls[:, 2] = (np.asarray([160., 150., 178., -174., -165., -153.]) + 180.) / 360.
    controls[:, 3] = [.55, .2, .3, .67, 0., 1.]
    controls[:, 4] = [1., .81, .2, .4, 0., .67]
    unit[full.WARP.stop - 1] = .87
    law.start(options, unit, False)
    theta = law.decode(options, unit, prior.decode(unit, active, base))
    return theta, unit, active


class WarpControlsTest(unittest.TestCase):
    def test_drops_and_certificate(self):
        base = prior.BASELINE
        self.assertEqual(len(set(law.INITIAL)), 36)
        self.assertFalse(law.compatible(("destination-both", "drop-exposure")))
        self.assertFalse(law.compatible(("destination-density", "destination-exposure")))
        self.assertTrue(law.compatible(("exposure-2", "drop-midpoint-hue")))
        self.assertFalse(law.compatible(("exposure-2", "drop-exposure")))
        self.assertFalse(law.compatible(("density-knots-cubic", "bell-broad")))
        self.assertFalse(law.compatible(("hue-tight", "drop-midpoint-hue")))
        for options in law.INITIAL:
            with self.subTest(options=options):
                self.assertTrue(law.compatible(options))
                theta, unit, active = settings(options)
                removed = sum(7 if k == "drop-exposure" else 6 for k in options if k.startswith("drop-"))
                self.assertEqual(int(base.mask("aces").sum() - active.sum()), removed)
                expected = prior.PARENT.warp_values(unit)
                self.assertTrue(prior.PARENT.certified(expected))
                np.testing.assert_array_equal(expected[~active[full.WARP]], base.reset[full.WARP][~active[full.WARP]])
                np.testing.assert_array_equal(theta[~active], base.reset[~active])
                np.testing.assert_allclose(theta[full.WARP], expected, atol=1.e-13)
                probes = alt_warp_checks._probes()
                np.testing.assert_allclose(law.apply(options, base.reset, probes), probes, atol=1.e-11)
                if removed:
                    wrong = theta.at[np.flatnonzero(base.mask("aces") & ~active)[0]].add(.1)
                    self.assertFalse(law.screen(options, wrong, probes)["passed"])

    def test_destination_lookup(self):
        # A common +120° rotation moves Red to Green and wraps Blue to Red.
        theta = np.asarray(settings(())[0]).copy()
        anchors = theta[full.WARP][:-1].reshape(6, 5)
        anchors[:, 2], anchors[:, 4] = 120., 0.
        h = np.arange(30., 390., 30.)
        a = np.deg2rad(h)
        rows = jnp.column_stack((np.full(len(h), 12.), np.cos(a), np.sin(a)))
        weight = control_protection.weight(rows, theta[full.WARP][-1], "current")
        gain, stops = alt_warp.shape((), anchors, np.arange(len(h)) // 2, (h % 60. == 0.) * .5)
        for name in law._DESTINATION:
            with self.subTest(name=name):
                options = (name,)
                g = gain if name == "destination-exposure" else jnp.roll(gain, -4)
                s = stops if name == "destination-density" else jnp.roll(stops, -4)
                ab = rows[:, 1:]
                expected = control_density.preserve(rows[:, 0], ab, g[:, None] * jnp.roll(ab, -4, axis=0))
                expected *= jnp.exp2(s * weight)[:, None]
                actual = law.apply(options, theta, rows)
                np.testing.assert_allclose(actual, expected, atol=1.e-11)
                curves = law.curves(options, theta)
                np.testing.assert_allclose(np.asarray(curves["Radial gain"][1])[h.astype(int) % 360], g, atol=1.e-12)
                np.testing.assert_allclose(np.asarray(curves["Exposure (EV)"][1])[h.astype(int) % 360], s, atol=1.e-12)

    def test_recovery_and_gradients(self):
        rows = jnp.asarray(np.random.default_rng(232).normal(size=(32, 3)) * 25.)
        for options in [*law.INITIAL, ("destination-density", "drop-exposure"),
                        ("destination-both", "hue-pchip", "exposure-2", "density-protect", "density-log-cubic"),
                        ("destination-both", "hue-local", "exposure-factor-smooth", "density-knots-cubic")]:
            with self.subTest(options=options):
                theta, _, active = settings(options)
                result = law.screen(options, theta, rows)
                self.assertTrue(result["passed"], result)
                if "drop-exposure" in options:
                    np.testing.assert_allclose(control_toning.brightness(law.apply(options, theta, rows)),
                                               control_toning.brightness(rows), atol=1.e-10)
                if options[0] in law._DESTINATION:
                    loss = lambda t: law.apply(options, t, rows).sum()
                    grad = jax.grad(loss)(theta)
                    direction = jnp.where(active, jnp.linspace(-1.e-6, 1.e-6, len(theta)), 0.)
                    self.assertTrue(np.isfinite(grad).all())
                    np.testing.assert_allclose(grad @ direction, (loss(theta + direction) - loss(theta - direction)) * .5,
                                               rtol=1.e-5, atol=1.e-7)
