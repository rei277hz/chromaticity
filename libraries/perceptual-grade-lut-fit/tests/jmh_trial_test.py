"""Check warm transfers, masks and analytical shadow behavior without grade returns."""
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_tone, jmh_shadow as sh, jmh_trial as trial, ok_model, pg01_solver,
)


class ShadowTests(unittest.TestCase):
    def test_fitted_transfers(self):
        for record in sh.frozen()["model"]["fits"]:
            mode = record["mode"]
            for key in ("current", "toe", "d125", "auto-position", "auto-tangent", "t5+s10+l3p5", "m8", "disabled"):
                d = sh.design(key)
                values, clipped = trial.transfer(d, record["controls"], mode)
                unit = trial.encode(d, values, mode)
                theta = pg01_solver.physical(unit, d.mask(mode), d, evaluator=sh)
                self.assertEqual(set(values), set(d.names_for(mode)))
                result = sh.controls(d, theta, mode)
                np.testing.assert_allclose([result[k] for k in values], list(values.values()), atol=1.e-9)
                if key == "current":
                    self.assertFalse(clipped)
                    np.testing.assert_allclose(list(values.values()), [record["controls"][k] for k in values], atol=1.e-9)

    def test_curve_shapes_and_mask(self):
        for key in (*sh.TONES, "current", "d25+m6", "toe+disabled"):
            d = sh.design(key)
            self.assertEqual(d.mask("aces").sum(), len(d.limits))
            self.assertEqual(d.mask("xyz").sum(), 61 - int(d.tone in ("toe", "auto-position", "auto-tangent"))
                             - 2 * int(d.tint != "pairs"))
            for k in sh.DEFAULTS.keys() - d.limits.keys():
                with self.assertRaises(ValueError):
                    sh.parameters(d, {k: 0.})
            for sign in (-1, 0, 1):
                edits = {k: sign * 3. for k in ("shadow_contrast", sh.DEPTH) if k in d.limits}
                curve = sh.curve(d, sh.parameters(d, edits))
                x, y, rates, slopes = map(np.array, curve)
                self.assertTrue(np.all(rates > 0.) and np.all(slopes > 0.))
                samples = jnp.sort(jnp.r_[x, jnp.geomspace(.0001, 400., 501)])
                out = b02_tone.remap(samples, curve, 12)
                self.assertTrue(np.all(np.diff(out) > 0.))
                np.testing.assert_allclose(b02_tone.remap(out, curve, 12, inverse=True), samples, atol=1.e-10)
                if sign == 0:
                    np.testing.assert_allclose(out, samples, atol=1.e-11)
                if d.tone == "depth":
                    self.assertAlmostEqual(x[1] / x[2], d.fraction)
                    self.assertEqual(np.sign(x[1] - y[1]) if sign else 0., sign)
                    self.assertAlmostEqual(slopes[1], 2.**(sign * 3.))
                if d.tone == "toe":
                    self.assertEqual(len(x), 4)

    def test_signed_grade_and_reset(self):
        scene = np.array([[0., 0., 0.], [1., -.1, .6], [.033, .2, .4], [-.3, -.5, -.8], [12., 3., 1.]])
        for key in ("current", "toe+m6", "auto-tangent", "auto-position", "d125+s7", "t8p5+l4p25"):
            d = sh.design(key)
            np.testing.assert_allclose(sh.grade(sh.parameters(d), scene, design=d), scene, atol=2.e-10)
            theta = sh.parameters(d, sh.mixed(d))
            value = sh.grade(theta, scene, design=d)
            restored = sh.grade(theta, value, design=d, inverse=True)
            np.testing.assert_allclose(restored, scene, atol=1.e-9)
            if key == "current":
                np.testing.assert_array_equal(value, ok_model.grade(theta, scene, design=d.base))

    def test_knot_continuity_and_compensation(self):
        d = sh.design("current")
        raised = sh.design("s9p5")
        controls = sh.mixed(d)
        pair = sh.compensate(controls, d.layout, raised.layout)
        new = sh.parameters(raised, controls | dict(zip(sh.SHADOWS, pair, strict=True)))
        old = sh.parameters(d, controls)
        heights = jnp.linspace(raised.layout[3], 70., 300)
        points = jnp.stack([heights, heights * .2, heights * .1], axis=-1)
        def tint(design, theta):
            knots = jnp.array([0., *design.layout[3:6], 100., design.layout[6]])
            return design.tint_curve(jnp.asarray(theta), points, knots, False)
        np.testing.assert_allclose(tint(d, old), tint(raised, new), atol=1.e-12)
        for key in ("current", "toe", "d125", "auto-position", "auto-tangent"):
            other = sh.design(key)
            curve = sh.curve(other, sh.parameters(other, sh.mixed(other)))
            x, y, _, slopes = map(np.asarray, curve)
            for direction in (-1., 1.):
                side = b02_tone.remap(jnp.asarray(x[1:] + direction * 1.e-6), curve, 12)
                np.testing.assert_allclose((side - y[1:]) / (direction * 1.e-6), slopes[1:], atol=2.e-5)
