"""Check analytical controls against the signed Grade used by the refits."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_tone, jmh_shadow as sh, jmh_trial
from color_tools.perceptual_grade_lut_fit import jmh_trio_model as model, jmh_trio_refit as refit


class TrioTests(unittest.TestCase):
    def test_conditional_search(self):
        self.assertEqual(len(set(model.IDS)), 32)
        self.assertEqual(refit.selected("short", {"qualifying": ["exact"]})["keys"], [])
        self.assertEqual(refit.selected("short", {"qualifying": []})["keys"], ["current", *model.IDS])
        self.assertEqual(refit.selected("full", {"next": []})["keys"], [])
        self.assertEqual(refit.selected("full", {"next": list(model.IDS[:2])})["keys"], ["current", *model.IDS[:2]])
        for keys in (["current"], ["unknown"], [model.IDS[0]] * 2, list(model.IDS[:3])):
            with self.assertRaises(ValueError):
                refit.selected("full", {"next": keys})

    def test_spline_grid(self):
        for key in model.IDS:
            d = model.design(key)
            reset = model.curve(d, {})
            np.testing.assert_allclose(reset[0], reset[1], rtol=1.e-13)
            np.testing.assert_allclose(reset[3], 1., atol=1.e-12)
            values = dict(input_midtones_ev=-4., midtone_contrast=1.5, white_contrast=-.25)
            reference = model.curve(d, values)
            for depth, c in ((-3., 3.), (3., -3.), (1., .5)):
                controls = dict(values, shadow_depth=depth, shadow_contrast=c)
                theta = sh.parameters(d, controls)
                actual = sh.curve(d, theta)
                expected = model.curve(d, controls)
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, b, rtol=1.e-13)
                for a, b in zip(expected, reference, strict=True):
                    np.testing.assert_allclose(a[-2:], b[-2:], rtol=1.e-13)
                np.testing.assert_allclose(expected[3][-3], reference[3][-3])
                self.assertGreater(min(expected[2]), 0.)
                self.assertGreater(min(expected[3]), 0.)
                self.assertAlmostEqual(expected[0][-4], d.fraction * expected[0][-3])
            h = jnp.linspace(0., 450., 513)
            y = b02_tone.remap(h, actual, 12)
            self.assertGreater(np.diff(y).min(), 0.)
            np.testing.assert_allclose(b02_tone.remap(y, actual, 12, inverse=True), h, atol=1.e-10)

    def test_black_and_roundtrip(self):
        scene = np.array([[1., 1., 1.], [.1, .3, .9], [-.7, .21, .05], [-.1, -.1, -.1]])
        pixels = (scene[:, None] * 2.**np.linspace(-13., 3., 64)[:, None]).reshape(-1, 3)
        light = np.linspace(-80., 80., 257)
        for key in (model.IDS[0], model.IDS[-1]):
            d = model.design(key)
            for level in (0., 1., 24., model.MAX_LEVEL):
                controls = dict(shadow_depth=-.5, shadow_contrast=.25, merged_black_level=level)
                theta = sh.parameters(d, controls)
                trace = sh.trace(d, theta, pixels)
                actual = model.black(d, trace["tone"][:, 0], level)
                np.testing.assert_allclose(actual, trace["black"][:, 0], atol=1.e-13)
                y = model.black(d, light, level)
                self.assertAlmostEqual(y[len(y) // 2], level)
                self.assertGreater(np.diff(y).min(), 0.)
                np.testing.assert_allclose(model.black(d, y, level, inverse=True), light, atol=1.e-12)
                opened = sh.grade(theta, pixels, design=d)
                closed = sh.grade(theta, opened, design=d, inverse=True)
                np.testing.assert_allclose(closed, pixels, rtol=2.e-8, atol=2.e-8)

    def test_fit_transfer(self):
        for key in (model.IDS[0], model.IDS[-1]):
            d = model.design(key)
            for row in sh.frozen()["model"]["fits"]:
                values, clips = refit.transfer(d, row["controls"], row["mode"])
                unit = jmh_trial.encode(d, values, row["mode"])
                self.assertEqual(unit.shape, d.reset.shape)
                if "midtone_contrast" not in clips:
                    reference = model.curve(model.design("current"), row["controls"])
                    self.assertAlmostEqual(model.curve(d, values)[3][-3], reference[3][2])
            theta = jnp.asarray(sh.parameters(d, sh.mixed(d)))
            fn = lambda z: jnp.sum(sh.grade(z, jnp.array([[.2, .1, .3]]), design=d))
            self.assertTrue(np.isfinite(np.asarray(jax.grad(fn)(theta))).all())
