"""B06 signed rays, saturation odds and physically matched compression."""
from types import SimpleNamespace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_color as color, b02_model, b05_model, b06_appearance as model,
    control_appearance as app, control_toning, stages, tone,
)


_BASE = b05_model.Design(12, response=7, saturation=(.03, .25, .37, .52, .80, .99))
_KNOTS = alt_order_knots.knots(_BASE.locations)
_POINTS = jnp.array([[0., 0., 0.], [0., 30., -40.], [1.e-14, -6., 8.], [-50., 0., 0.],
                     [-10., 1.e-8, 0.], [23., -.2, .1], [38., -20., 5.], [-120., -40., 90.]])


def _settings(regional="base", appearance="base"):
    design = SimpleNamespace(regional_id=regional, appearance_id=appearance)
    theta = _BASE.reset.copy()
    theta[app.FOLLOW], theta[-2] = -model.REGIONAL_LIMITS[regional], model.REGIONAL_LIMITS[regional]
    theta[app.CONTRAST], theta[app.PIVOT], theta[-3] = 1.8, -.65, .31
    theta[app.STRENGTH:app.SLOPE + 1] = [1.4, .37, -.73]
    return design, theta


def _profile(theta):
    return color._Smooth(_KNOTS[0], jnp.asarray(_BASE.saturation), jnp.array([theta[app.FOLLOW], 0., theta[-2]]))


def _rays(h):
    raw = stages._decode_saturation(jnp.array([.25, .5, .75]))
    rays = jnp.stack((jnp.array([1., -1., 1.]), -.6 * raw, .8 * raw), axis=1)
    return rays[:, None] * tone.ray_gain(1., tone.HK * raw[:, None], h, False)[..., None]


class AppearanceTests(TestCase):
    def test_baseline_reproduces_b05(self):
        d, theta = _settings()
        profile = _profile(theta)
        for token, op in (("F", model.regional), ("S", model.global_sat), ("C", model.compress)):
            expected = b02_model.advance(token, theta, _POINTS, _KNOTS, _BASE)
            extra = (profile,) if token == "F" else ()
            np.testing.assert_allclose(op(theta, _POINTS, _KNOTS, *extra, d), expected, atol=1.e-12)

    def test_odds_fade_the_displacement_on_each_single_bowed_half(self):
        v = np.linspace(.001, 1., 1000)
        h = color.height(v, _BASE.locations[7])

        def ramp(a, b, c):
            t = np.clip((v - a) / (b - a), 0., 1.)
            s = np.clip((c - v) / (c - b), 0., 1.)
            return np.where(v < b, (b - a) * t**3 * (2. - t) / (c - a),
                            1. - (c - b) * s**3 * (2. - s) / (c - a))

        for key in ("odds-match", "odds2", "odds3"):
            d, theta = _settings(key)
            theta[app.CONTRAST], theta[app.PIVOT] = 1., 0.
            x = model.guides(theta, _KNOTS, h, _profile(theta), d)
            u = np.array([[.25], [.5], [.75]])
            gain = np.exp2(np.where(v < _BASE.saturation[2], theta[app.FOLLOW], theta[-2]))
            w = 1. - ramp(*_BASE.saturation[:3]) + ramp(*_BASE.saturation[-3:])
            expected = (1. - w) * u + w * gain * u / (1. - u + gain * u)
            np.testing.assert_allclose(x, expected, atol=1.e-13, rtol=0.)
            if key == "odds-match":
                np.testing.assert_allclose(np.asarray(x)[1, [0, -1]], [.275, .725], atol=1.e-13)

    def test_regional_and_global_round_trips_and_faithful_guides(self):
        h = color.height(jnp.linspace(.001, 1., 101), _BASE.locations[7])
        points = _rays(h)
        pairs = [(key, "base") for key in model.REGIONAL_LIMITS]
        pairs.extend(("odds3", key) for key in ("gain-low", "gain-high", "dual", "pivot"))
        for regional, appearance in pairs:
            with self.subTest(regional=regional, appearance=appearance):
                d, theta = _settings(regional, appearance)
                profile = _profile(theta)
                moved = model.regional(theta, points, _KNOTS, profile, d)
                result = model.global_sat(theta, moved, _KNOTS, d)
                np.testing.assert_allclose(color.saturation(result), model.guides(theta, _KNOTS, h, profile, d),
                                           atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(control_toning.brightness(moved), jnp.broadcast_to(h, result.shape[:-1]),
                                           atol=1.e-12)
                for rows in (points, _POINTS):
                    moved = model.regional(theta, rows, _KNOTS, profile, d)
                    restored = model.regional(theta, moved, _KNOTS, profile, d, inverse=True)
                    np.testing.assert_allclose(restored, rows, atol=1.e-10, rtol=1.e-11)

    def test_odds_derivatives_at_reset_and_full_travel(self):
        design, theta = _settings("odds3")

        def edit(stops):
            values = jnp.asarray(theta).at[jnp.array([app.FOLLOW, -2])].set(stops)
            return model.regional(values, _POINTS, _KNOTS, _profile(values), design)

        for stops in (jnp.zeros(2), jnp.array([-3., 3.])):
            derivative = jax.jacrev(edit)(stops)
            self.assertTrue(np.isfinite(derivative).all())
            np.testing.assert_allclose(derivative, jax.jacfwd(edit)(stops), atol=1.e-11)
            for i, delta in enumerate(np.eye(2) * 1.e-5):
                difference = (edit(stops + delta) - edit(stops - delta)) / 2.e-5
                np.testing.assert_allclose(derivative[..., i], difference, atol=1.e-7, rtol=1.e-6)

    def test_compression_laws_at_matched_strength(self):
        q = 2.
        x = np.array([.01, 1., 12., 50., 200.])
        rows = jnp.stack((jnp.ones_like(x), x, jnp.zeros_like(x)), axis=1)
        z = q * x / 100.
        variants = {"algebraic": (q**2, 1. / np.sqrt(1. + z**2)), "rational": (q, 1. / (1. + z)),
                    "root": (q, 2. / (1. + np.sqrt(1. + 4. * z)))}
        for key in model.APPEARANCES:
            d, theta = _settings(appearance=key)
            strength, ratio = variants.get(key, (q**.5, 1. / (1. + np.sqrt(z))**2))
            theta[app.STRENGTH:app.SLOPE + 1] = [strength, 0., 0.]
            moved = model.compress(theta, rows, _KNOTS, d)
            np.testing.assert_allclose(moved[:, 1], x * ratio, atol=1.e-12)
            restored = model.compress(theta, moved, _KNOTS, d, inverse=True)
            np.testing.assert_allclose(restored, rows, atol=1.e-11, rtol=1.e-12)
