"""Isolated B02 color laws on signed rays and actual Appearance Distribution guides."""
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, b02_color as color, b02_model as model, b02_tone, control_appearance as appearance,
    control_toning, stages, tone,
)


_BASE = model.Design(3, 0, "none")
_INDEX = np.array([appearance.FOLLOW, -2, -1, appearance.CONTRAST, appearance.PIVOT,
                   alt_tone.SHADOW, alt_tone.FIT, 9, 10, 11])
_ROWS = np.array([[0., 0., 0.], [20., 0., 0.], [-6., 0., 0.], [.1, 1.e-12, 0.],
                  [0., 3., -4.], [1.e-14, -1., 12.], [-1.e-12, 60., -80.],
                  [5., -.2, .13], [-.1, 2.e-4, 5.e-5], [20., 7., 3.],
                  [-93., 43., -18.], [-120., 8., -2.], [420., 50., -12.]])


def _settings(k=.9, contrast=1.6, saturation=.4):
    theta = _BASE.reset.copy()
    theta[_INDEX] = [k, -k, .3*k, contrast, saturation, .6, -.25, 1.6, 39., 620.]
    return theta


def _rays(h, raw):
    """Rays of a given H–K magnitude and C / |J_A|, including negative lightness."""
    r = tone.HK * raw[:, None]
    height = 2. * h**2 / (np.hypot(2. * h, r) + r)
    chroma = height * raw[:, None]
    return np.stack((height * np.array([[1.], [-1.], [1.]]), -.6 * chroma, .8 * chroma), axis=-1)


def _objective(values):
    theta = jnp.asarray(_BASE.reset).at[_INDEX].set(values[:10])
    knots = alt_order_knots.knots(jnp.asarray(_BASE.locations).at[jnp.array([0, 1, 7, 10])].set(values[10:]))
    fit = b02_tone.prepare(theta, knots[0], 3)
    profiles = [color.prepare(theta, fit, 3, n) for n in range(7)]

    def loss(bands):
        profile = (*profiles[0][:2], bands)
        return jnp.stack([color.apply(theta, _ROWS, knots, profile, stage).sum() for stage in ("early", "late")])
    return jax.vmap(loss)(jnp.stack([p[-1] for p in profiles]))


class ColorTests(TestCase):
    def test_lightness_axis_preserves_order_and_ordinary_white(self):
        for peak in (100.1, 101., 104., 125., 184., 400.):
            h = jnp.linspace(0., peak, 1001)
            axis, slope = jax.jvp(lambda x: color.position(x, peak), (h,), (jnp.ones_like(h),))
            self.assertTrue(np.all(np.diff(axis) > 0.))
            self.assertGreaterEqual(float(slope.min()), .01 / peak - 1.e-14)
            np.testing.assert_allclose(np.asarray(axis)[[0, -1]], [0., 1.], atol=1.e-13)
            if peak >= 125.:
                self.assertAlmostEqual(float(color.position(100., peak)), .8)

    def test_laws_and_closed_inverse_on_signed_extremes(self):
        knots = alt_order_knots.knots(_BASE.locations)
        for k, contrast, saturation in ((-.9, .1, 2.), (.9, 4., -2.), (0., 1.5, -.75)):
            theta = _settings(k, contrast, saturation)
            fit = b02_tone.prepare(theta, knots[0], 3)
            x, y, m = (np.asarray(row)[[1, 2, 4]] for row in b02_tone.landmarks(fit, 3))
            e = (x * m / y)**2
            expected = [np.zeros(3), k * (e - 1.) / (e + 1.), k * (y - x) / (y + x),
                        [0., k, 0.], [-k, 0., k], [k, 0., -k], [k, -k, .3*k]]
            for n, bands in enumerate(expected):
                profile = color.prepare(theta, fit, 3, n)
                np.testing.assert_allclose(profile[2], bands, atol=1.e-14)
                np.testing.assert_allclose(color.amount(jnp.array([0., y[1], 500.]), profile), bands, atol=1.e-14)
                for stage in (("early", "late") if n else ("none",)):
                    with self.subTest(color=n, stage=stage, k=k):
                        moved = color.apply(theta, _ROWS, knots, profile, stage)
                        restored = color.apply(theta, moved, knots, profile, stage, inverse=True)
                        np.testing.assert_allclose(restored, _ROWS, atol=1.e-11, rtol=1.e-11)
                        np.testing.assert_allclose(control_toning.brightness(moved),
                                                   control_toning.brightness(_ROWS), atol=1.e-12)
                        np.testing.assert_array_equal(np.sign(moved), np.sign(_ROWS))
                        np.testing.assert_allclose(moved[:, 1] * _ROWS[:, 2], moved[:, 2] * _ROWS[:, 1], atol=1.e-12)
                        if n == 0 or k == 0.:
                            np.testing.assert_allclose(moved, _ROWS, atol=1.e-12, rtol=1.e-12)

    def test_rendered_guides_match_pixels_and_have_no_overshoot_or_inflection(self):
        for pivot, contrast, saturation in ((.5, 1., 0.), (.36, 2.3, -.8), (.67, .3, 1.2)):
            theta = _settings(-.9, contrast, saturation)
            knots = alt_order_knots.knots((*_BASE.locations[:10], pivot))
            target = knots[0]
            h = np.r_[np.linspace(target[:-1], target[1:], 64, axis=1, endpoint=False).ravel(), target[-1]]
            axis = np.asarray(color.position(h, target[-1]))
            # Saturation at black is a limit along a ray, so probe actual pixels above zero.
            raw = np.asarray(stages._decode_saturation(jnp.array([.25, .5, .75])))
            points = _rays(h[1:], raw)
            saturated = model.advance("S", theta, points, knots, _BASE)
            late = _rays(h[1:], np.asarray(saturated[:, 0, 2] / abs(saturated[:, 0, 0])) / .8)
            for n in range(7):
                for stage in (("early", "late") if n else ("none",)):
                    design = model.Design(3, n, stage)
                    params = model.prepare(theta, knots, design)
                    curves = np.asarray(color.guides(theta, knots, h, params[1]))
                    self.assertTrue((np.diff(curves, axis=0) > 0.).all())
                    if stage == "late":
                        self.assertIn("SF", design.order)
                        pixels = model.advance("F", theta, late, knots, design, prepared=params)
                    elif stage == "early":
                        self.assertIn("TF", design.order)
                        early = model.advance("F", theta, points, knots, design, prepared=params)
                        pixels = model.advance("S", theta, early, knots, design)
                    else:
                        self.assertNotIn("F", design.order)
                        pixels = saturated
                    np.testing.assert_allclose(color.saturation(pixels), curves[:, 1:], atol=1.e-12, rtol=1.e-12)
                    self._check_intervals(axis, curves)

    def _check_intervals(self, axis, curves):
        # A quadratic in the actual plot coordinates has constant curvature sign.
        # Endpoint derivatives in physical plot units must match across joins.
        previous = np.zeros(3)
        for i in range(4):
            section = slice(i * 64, (i + 1) * 64 + 1)
            x = axis[section]
            span = x[-1] - x[0]
            t = (x - x[0]) / span
            y = curves[:, section].T
            matrix = np.column_stack((np.ones_like(t), t, t**2))
            coefficients = np.linalg.lstsq(matrix, y, rcond=None)[0]
            np.testing.assert_allclose(matrix @ coefficients, y, atol=1.e-12, rtol=1.e-12)
            _, b, c = coefficients
            np.testing.assert_allclose(b / span, previous, atol=1.e-10)
            previous = (b + 2. * c) / span
            self.assertTrue(np.all(b * (b + 2. * c) >= -1.e-12))
        np.testing.assert_allclose(previous, 0., atol=1.e-10)

    def test_signed_fitting_derivatives(self):
        values = np.r_[_settings(.6)[_INDEX], 9., 45., 150., .48]
        forward = jax.jit(jax.jacfwd(_objective))(values)
        backward = jax.jit(jax.jacrev(_objective))(values)
        self.assertTrue(np.isfinite(forward).all())
        np.testing.assert_allclose(forward, backward, rtol=1.e-9, atol=1.e-9)
        evaluate = jax.jit(_objective)
        for i, step in enumerate(1.e-5 * np.diag(np.maximum(1., np.abs(values)))):
            delta = (evaluate(values + step) - evaluate(values - step)) / (2. * step[i])
            np.testing.assert_allclose(forward[..., i], delta, rtol=1.e-5, atol=1.e-6)
