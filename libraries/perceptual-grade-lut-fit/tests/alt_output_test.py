"""Check C/M/Y parameter masks, shoulder formulas and hard-clip invariants."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_output as model, alt_output_checks as checks, ap1_guard, control_hue as study,
)


def controls(options, z):
    names = list(study.BASELINE.names())
    reset = study.BASELINE.reset.copy()
    active = study.BASELINE.mask("aces")
    model.configure(options, names, reset, active)
    x = z.copy()
    model.start(options, x, False)
    theta = study.decode(x, study.BASELINE.mask("aces"), study.BASELINE)
    theta = jnp.where(active, model.decode(options, x, theta), reset)
    return theta, active, reset, names


class AlternativeOutputTest(unittest.TestCase):
    def test_options(self):
        rgb = jnp.asarray(checks._probes())
        for options in [
            (), ("coupled",), ("peak-smooth",), ("power-extended",), ("power-half",), ("power-two",),
            ("power-one",), ("shoulder-poly",), ("share-threshold",), ("share-limit",),
            ("share-threshold", "power-half"), ("share-limit", "power-half"), ("limit-only", "power-half"),
            ("threshold-only", "power-half"), ("cmy-amount", "power-half"),
        ]:
            with self.subTest(options=options):
                self.assertTrue(model.compatible(options))
                theta, mask, reset, names = controls(options, study.BASELINE.origin)
                np.testing.assert_allclose(theta[model._OUTPUT], reset[model._OUTPUT], atol=1.e-14)
                np.testing.assert_array_equal(model.compress(options, theta, rgb), np.maximum(rgb, 0.))
                expected = 7 - int(bool(set(options) & model._FIXED.keys()))
                if {"share-limit", "share-threshold"}.intersection(options):
                    expected -= 2
                if {"limit-only", "threshold-only", "cmy-amount"}.intersection(options):
                    expected -= 3
                self.assertEqual(int(mask[model._OUTPUT].sum()), expected)
                self.assertEqual(len(set(names)), len(names))
                draw = study.BASELINE.origin.copy()
                draw[model._OUTPUT] = [.75, .9, .35, .25, .8, .44, .8]
                fitted = controls(options, draw)[0]
                out = np.asarray(model.compress(options, fitted, rgb))
                self.assertTrue(np.isfinite(out).all() and np.all(out >= 0.))
                np.testing.assert_allclose(out.max(axis=1), np.maximum(0., rgb.max(axis=1)), atol=1.e-12)
                self.assertTrue(np.any(out > np.maximum(rgb, 0.)))
                if "power-extended" in options:
                    self.assertAlmostEqual(float(fitted[model._P]), .5 + 3.5 * .8)
        self.assertFalse(model.compatible(("cmy-amount",)))

    def test_fixed_powers(self):
        samples = jnp.asarray(np.random.default_rng(54).normal(size=(400, 3)))
        draw = study.BASELINE.origin.copy()
        draw[model._OUTPUT] = [.55, .25, .81, .18, .9, .65, .7]
        for key, exponent in model._FIXED.items():
            options = (key,)
            theta = controls(options, draw)[0]
            if exponent is not None:
                expected = ap1_guard.compress(samples, *model.parameters(options, theta))
                np.testing.assert_allclose(model.compress(options, theta, samples), expected, atol=1.e-13)
            x = jnp.linspace(-1., 1., 5001)
            ramp = jnp.column_stack((x, jnp.ones_like(x), .25 * jnp.ones_like(x)))
            values = np.asarray(model.compress(options, theta, ramp))[:, 0]
            self.assertTrue(np.all(np.diff(values) >= -1.e-12))
            np.testing.assert_allclose(values[x >= .45], x[x >= .45], atol=1.e-13)
            np.testing.assert_allclose(values[x <= -.18], 0., atol=1.e-13)

    def test_replay_and_gradients(self):
        points = jnp.asarray([[0., 0., 0.], [10., 8., 0.], [-10., -12., 5.]])
        draw = study.BASELINE.origin.copy()
        draw[model._OUTPUT] = [.75, .9, .35, .25, .8, .44, .8]
        for options in [(), ("power-extended", "peak-smooth"), ("coupled", "power-half"),
                        ("cmy-amount", "shoulder-poly"), ("threshold-only", "power-two")]:
            theta, _, reset, _ = controls(options, draw)
            for value in (theta, reset):
                record = checks.screen(options, value, points)
                self.assertTrue(record["passed"], record)
            self.assertEqual(len(checks.curves(options, theta)), 3)
            g = jax.grad(lambda v: model.apply(options, v, points).sum())(theta)
            self.assertTrue(np.isfinite(g).all())
