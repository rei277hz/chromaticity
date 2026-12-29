"""Check the training pullback and sampled curvature against direct B01 pixels."""
from functools import partial
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black, alt_order_knots, alt_tone, alt_toning
from color_tools.perceptual_grade_lut_fit import b01_loss, b01_model, control_appearance, f9_layout, f9_place


DESIGN = b01_model.FIXED
PIXELS = np.geomspace(.00001, 8., 18)[:, None] * np.array([.23, .8, .31])
TARGET = np.linspace(0., 30., len(PIXELS))[:, None] * np.array([1., -.17, -.3])
MASS = np.linspace(.3, 1., len(PIXELS))
BLOCKS = tuple(a.reshape((3, 6, *a.shape[1:])) for a in (PIXELS, TARGET, MASS))


def _controls():
    z = DESIGN.origin.copy()
    z[9:12] = [.55, .7, .34]
    z[alt_tone.FIT], z[alt_tone.SHADOW], z[control_appearance.FOLLOW] = .55, .64, .83
    z[alt_black.LEVEL] = .045
    z[alt_toning.PAIRS] = [[.504, .503], [.51, .49], [.53, .52], [.48, .49], [.52, .55]]
    z[control_appearance.CONTRAST] = .33
    z[control_appearance.STRENGTH:control_appearance.SLOPE + 1] = [.42, .2, .6]
    return z


@partial(jax.jit, static_argnames=("mode",))
def _pixels(z, v, mode):
    if v is not None:
        z = f9_place._destinations(z)
    theta = b01_model.decode(z, DESIGN.mask(mode), DESIGN)
    knots = None if v is None else alt_order_knots.knots(v[:11])
    return b01_model.predict(theta, PIXELS, mode=mode, design=DESIGN, knots=knots)[1]


def _error(pixels):
    return np.average(np.sum((np.asarray(pixels) - TARGET)**2, axis=1), weights=MASS)


class B01LossTests(unittest.TestCase):
    def check_column(self, predict, point, i, gradient, curvature):
        step = 1.e-6 * max(abs(point[i]), 1.)
        delta = np.zeros_like(point)
        delta[i] = step
        hi, lo = (np.asarray(predict(x)) for x in (point + delta, point - delta))
        g = (_error(hi) - _error(lo)) / (2. * step)
        derivative = (hi - lo) / (2. * step)
        c = 2. * np.sum(MASS[:, None] * derivative**2)
        np.testing.assert_allclose(gradient[i], g, rtol=3.e-4, atol=1.e-5)
        np.testing.assert_allclose(curvature[i], c, rtol=3.e-4, atol=1.e-5)
        return derivative

    def test_joint_loss_and_curvature_of_ten_independent_constants(self):
        domain = f9_layout.Domain(DESIGN)
        self.assertEqual(len(domain.active), 10)
        z = f9_place.hue.encode_destinations(_controls(), f9_place.hue.study.CENTERS)
        v = domain.base
        value, (local, shared) = b01_loss.loss(z, v, BLOCKS, "xyz", DESIGN, True)
        expected = _error(_pixels(z, v, "xyz"))
        self.assertAlmostEqual(float(value), expected, places=8)
        self.assertAlmostEqual(float(b01_loss.loss(z, v, BLOCKS, "xyz", DESIGN, False)), expected, places=8)
        diagonal, gram = b01_loss.curvature(z, v, PIXELS, MASS, "xyz", DESIGN)
        self.assertTrue(np.isfinite(local).all() and np.isfinite(diagonal).all())
        for i in (9, alt_tone.FIT, alt_tone.SHADOW, control_appearance.FOLLOW):
            with self.subTest(control=i):
                self.check_column(lambda x: _pixels(x, v, "xyz"), z, i, local, diagonal)
        derivatives = np.zeros((len(v), *PIXELS.shape))
        for i in domain.active:
            with self.subTest(location=f9_layout.NAMES[i]):
                derivatives[i] = self.check_column(lambda x: _pixels(z, x, "xyz"), v, i,
                                                   shared, np.diag(gram))
        rows = (derivatives * np.sqrt(2. * MASS)[None, :, None]).reshape(len(v), -1)
        np.testing.assert_allclose(gram, rows @ rows.T, rtol=1.e-3, atol=1.e-4)

    def test_frozen_display_fit(self):
        z = _controls()
        options = dict(design=DESIGN, mode="aces", model=b01_model.backend(DESIGN))
        value, grad = b01_loss.compiled(z, BLOCKS, **options)
        self.assertAlmostEqual(float(value), _error(_pixels(z, None, "aces")), places=8)
        diagonal = b01_loss.per_grade_curvature(z, PIXELS, MASS, diagonal=True, **options)
        self.assertTrue(np.isfinite(grad).all() and np.isfinite(diagonal).all())
        for i in (10, alt_tone.FIT, alt_tone.SHADOW, control_appearance.FOLLOW):
            with self.subTest(control=i):
                self.check_column(lambda x: _pixels(x, None, "aces"), z, i, grad, diagonal)
