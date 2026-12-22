"""Native stage parity and recovery of signed chart points without forward intermediates."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_interleave, alt_model, alt_order_knots as laws, ap1_guard, chart, control_appearance as appearance,
    control_landmarks as anchors, control_model, control_slope, warp_pipeline as study,
)


_ROWS = jnp.array([[0., 0., 0.], [0., 15., -1.], [-.01, -4., 2.], [-4., .2, -.4], [-28., 18., 47.],
                   [-180., -85., 22.], [20., 0., 0.], [54., 8., .05], [84., 55., -16.], [250., 120., -60.]])
_LOCATIONS = (*control_slope.TONE, *control_slope.TONING, 65., 60., anchors.PEAK, anchors.PEAK, .31, .5)
_LEARNED = jnp.array([9., 46., 14., 31., 53., 49., 58., 179., 191., .28, .62])


def settings():
    theta = alt_model.BASELINE.reset.copy()
    theta[9:12] = [.26, 42., 1600.]
    theta[anchors.FIT], theta[anchors.SHADOW] = -1.2, .85
    theta[appearance.FOLLOW], theta[alt_black.LEVEL] = -.89, 7.
    theta[appearance.FIXED.landmarks.colors] = [[-3., 2.], [4., -6.], [4., 3.], [2., 8.], [-5., 14.]]
    theta[list(appearance.APPEARANCE_INDICES)] = [1.9, .42, 2.5, .33, -.4]
    return jnp.asarray(theta)


def run(code, theta, locations, rows, *, inverse=False, **options):
    knots = laws.knots(locations)
    for token in reversed(code) if inverse else code:
        rows = study.advance(token, theta, rows, knots, inverse=inverse, **options)
    return rows


class WarpPipelineTest(unittest.TestCase):
    def test_native_laws(self):
        theta = settings()
        design = alt_model.Design.make({
            "tone": ["tone-kernel-tangent"],
            "black": ["black-endpoint-shared", "black-fraction-shared", "black-negative-cubic"],
            "toning": ["tint-cone", "tint-linear-tail", "tint-root", "tint-smooth"],
            "appearance": ["comp-soft", "sat-gain-contrast"],
            "output": ["share-limit", "shoulder-poly"],
        }, {"black-endpoint-shared": _LOCATIONS[6], "black-fraction-shared": _LOCATIONS[9]}, "XTBNAE")
        native = theta.at[alt_black.ENDPOINT].set(_LOCATIONS[6]).at[alt_black.FRACTION].set(_LOCATIONS[9])
        expected = _ROWS
        for token in "TBNA":
            expected = alt_model.advance(token, native, expected, design)
        actual = run("TBNSC", theta, _LOCATIONS, _ROWS, f9=True)
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-11)
        knots = laws.knots(_LEARNED)
        effective = laws.settings(theta, knots)
        for token in "TBLUCS":
            expected = alt_interleave.advance(token, effective, _ROWS, knots)
            actual = study.advance(token, effective, _ROWS, knots)
            np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-11)

    def test_combined_round_trip(self):
        theta = settings()
        for code, f9, exact in (("TBLUCS", False, False), ("TBLUCS", False, True), ("TBNSC", True, True)):
            with self.subTest(code=code, exact=exact):
                mapped = run(code, theta, _LEARNED, _ROWS, f9=f9, exact=exact)
                recovered = run(code, theta, _LEARNED, mapped, f9=f9, exact=exact, inverse=True)
                np.testing.assert_allclose(recovered, _ROWS, rtol=1.e-8, atol=1.e-8)
        for f9 in (True, False):
            split = run("LU", theta, _LEARNED, _ROWS, f9=f9)
            np.testing.assert_allclose(split, run("N", theta, _LEARNED, _ROWS, f9=f9), atol=1.e-11)

    def test_black_inverse_at_joins_and_lift_bounds(self):
        for q, r, m in ((.25, .75, 35.), (.75, .25, 80.), (.4, .68, 58.)):
            locations = _LEARNED.at[6].set(m).at[9:].set(jnp.array([q, r]))
            near = np.array([-1., -r, 0., q, 1.])[:, None] + np.array([-1.e-10, 0., 1.e-10])
            j = m * np.r_[np.linspace(-1.2, 1.2, 1025), near.ravel()]
            rows = jnp.column_stack((j, .2 * j, .4 * j))
            for fraction in (0., 1.e-12, .4, 1.):
                theta = settings().at[alt_black.LEVEL].set(fraction * alt_black.maximum(laws.BLACK, m, q))
                for f9 in (False, True):
                    moved = run("B", theta, locations, rows, f9=f9)
                    if fraction == 1.:
                        self.assertTrue(np.any((j < 0.) & (moved[:, 0] > 0.)))
                    back = run("B", theta, locations, moved, inverse=True, f9=f9)
                    np.testing.assert_allclose(back, rows, rtol=1.e-12, atol=1.e-12)

    def test_continuous_locations(self):
        theta = settings()
        for f9 in (True, False):
            def objective(v, locations):
                return run("TBNSC", v, locations, _ROWS, f9=f9).sum()

            controls, locations = jax.grad(objective, (0, 1))(theta, _LEARNED)
            self.assertTrue(np.isfinite(controls).all() and np.isfinite(locations).all())
            # The last shared location moves the F9 pivot or the negative Black join.
            self.assertNotEqual(float(locations[-1]), 0.)
            self.assertNotEqual(float(controls[anchors.FIT]), 0.)

    def test_invalid_compression_inverse(self):
        rows = jnp.array([[0., 100., 0.]])
        for f9 in (True, False):
            invalid = run("C", settings(), _LEARNED, rows, f9=f9, inverse=True)
            self.assertFalse(np.isfinite(invalid).all())

    def test_linear_after_decode(self):
        theta = settings().at[:9].set(jnp.array([.7, .31, .335, .05, .2, -4., 3., 7., -5.]))
        scene = jnp.array([[0., 0., 0.], [-.02, .3, .06], [1., 2., 4.], [3., .2, .01]])
        opened = control_model.enter(theta, scene)
        decoded = ap1_guard.decode(chart.close(opened))
        np.testing.assert_allclose(study.undo_linear(theta, decoded), scene, atol=1.e-12, rtol=1.e-11)
