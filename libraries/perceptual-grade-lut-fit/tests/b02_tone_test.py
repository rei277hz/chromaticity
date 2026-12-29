"""B02 exact Tone maps, control semantics, signed rays and fitting derivatives."""
from functools import partial
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_tone, b02_tone as tone, control_toning, f9_model
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000


_TARGET = np.array([0., 8., 50., 100., 175.])
_INDEX = np.array([9, 10, 11, alt_tone.SHADOW, alt_tone.FIT, -3])
_ROWS = np.array([[0., 0., 0.], [-10., 3., -.25], [.2, .8, .1], [0., -1., 6.],
                  [40., 100., 4.], [100., 0., 0.], [2000., 500., 25.]])


def _settings(source, stops):
    theta = np.r_[A02_1000.reset, 0., 0., 0.]
    theta[_INDEX] = np.r_[control_toning.nits(source), stops]
    return theta


@partial(jax.jit, static_argnums=2)
def _probe(theta, target, family):
    params = tone.prepare(theta, target, family)
    x, y, slopes = tone.landmarks(params, family)
    grid = jnp.linspace(params[0][:-1], params[0][1:], 257, axis=1)
    grid = jnp.r_[grid[:, :-1].ravel(), x[-1], 2. * x[-1]]
    values, deriv = jax.jvp(lambda h: tone.remap(h, params, family), (grid,), (jnp.ones_like(grid),))
    restored = tone.remap(values, params, family, inverse=True)
    mapped = tone.apply(theta, _ROWS, params, family)
    points = tone.apply(theta, mapped, params, family, inverse=True)
    return x, y, slopes, grid, values, deriv, restored, points


@partial(jax.jit, static_argnums=1)
def _objective(values, family):
    theta = jnp.asarray(np.r_[A02_1000.reset, 0., 0., 0.]).at[_INDEX].set(values[:6])
    target = jnp.asarray(_TARGET).at[np.array([1, 2, 4])].set(values[6:])
    params = tone.prepare(theta, target, family)
    grid = jnp.array([0., 5., 12., 32., 53., 80., 98., 114., 157., 203.])
    return jnp.sum(tone.apply(theta, _ROWS, params, family)) + jnp.sum(tone.remap(grid, params, family))


class ToneTests(TestCase):
    def test_exact_knots_neutral_tail_derivatives_and_inverse(self):
        for family in range(1, 9):
            for source, stops in (((8., 50., 175.), (0., 0., 0.)),
                                  ((11., 50., 170.), (.7, -1., 1.25)),
                                  ((25., 25.1, 302.), (2. if family == 1 else 3., 3., -3.)),
                                  ((2.5, 99., 100.2), (-2. if family == 1 else -3., -3., 3.))):
                with self.subTest(family=family, source=source):
                    theta = _settings(source, stops)
                    x, y, slopes, grid, values, deriv, restored, points = map(np.asarray, _probe(theta, _TARGET, family))
                    np.testing.assert_allclose(x, [0., *source[:2], 100., source[-1]], atol=1.e-12)
                    np.testing.assert_array_equal(y, _TARGET)
                    index = 256 * np.array([0, 1, 3, 4, 6] if family == 8 else [0, 1, 2, 3, 4])
                    np.testing.assert_allclose(values[index], y, atol=1.e-11)
                    np.testing.assert_allclose(deriv[index], slopes, atol=1.e-11)
                    self.assertTrue((deriv > 0.).all())
                    self.assertTrue((np.diff(values) > 0.).all())
                    self.assertAlmostEqual(values[-1], y[-1] + slopes[-1] * x[-1])
                    np.testing.assert_allclose(restored, grid, rtol=1.e-9, atol=1.e-10)
                    np.testing.assert_allclose(points, _ROWS, rtol=1.e-9, atol=1.e-10)
                    if stops == (0., 0., 0.):
                        np.testing.assert_allclose(values, grid, rtol=1.e-11)
                    if family == 1:
                        np.testing.assert_allclose(values, f9_model.tone_curve(theta, grid, y, 1.), rtol=1.e-11)

    def test_independent_controls_and_bend_positions(self):
        for family in range(2, 9):
            theta = _settings((12., 44., 180.), (1., -2., 2.))
            params = tone.prepare(theta, _TARGET, family)
            source, target, rates, slopes = map(np.asarray, params[:4])
            default = 2. / (1. / rates[:-1] + 1. / rates[1:])
            edits = np.log2(slopes[1:-1] / default)
            if family == 8:
                np.testing.assert_allclose(edits, [1., 0., 0., 0., 0.], atol=1.e-12)
                np.testing.assert_allclose(source[[2, 5]], [28., 140.])
                np.testing.assert_allclose(target[[2, 5]], [8. + .2 * 42., 100. + .8 * 75.])
            else:
                np.testing.assert_allclose(edits, [1., 0. if family == 2 else -2., 2. if family in (4, 6) else 0.],
                                           atol=1.e-12)
            if family in (5, 6, 8):
                curvature = jax.grad(jax.grad(lambda h: tone.remap(h, params, family)))
                np.testing.assert_allclose(jax.vmap(curvature)(source), 0., atol=1.e-10)

    def test_bezier_parameter_extremes(self):
        a, b, t = np.meshgrid([1./34., .1, .33, .5], [1./34., .1, .33, .5], np.linspace(0., 1., 1025))
        x = tone._bezier(t, a, b)
        np.testing.assert_allclose(tone._parameter(x, a, b), t, rtol=0., atol=1.e-13)

    def test_forward_and_reverse_fit_derivatives(self):
        values = np.r_[_settings((10., 60., 185.), (.5, -.7, 1.25))[_INDEX], _TARGET[[1, 2, 4]]]
        for family in range(1, 9):
            with self.subTest(family=family):
                grad = np.asarray(jax.grad(_objective)(values, family))
                self.assertTrue(np.isfinite(grad).all())
                np.testing.assert_allclose(jax.jacfwd(_objective)(values, family), grad, atol=1.e-9)
                for i, step in enumerate(1.e-6 * np.diag(np.maximum(1., np.abs(values)))):
                    delta = (_objective(values + step, family) - _objective(values - step, family)) / (2. * step[i])
                    np.testing.assert_allclose(grad[i], delta, atol=1.e-5, rtol=1.e-5)
