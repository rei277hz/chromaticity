"""B25 placement, pixel derivatives, and frozen T17 equivalence."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black, alt_order_knots, alt_toning, b02_color
from color_tools.perceptual_grade_lut_fit import b22_model, b25_layout as layout, b25_model as model
from color_tools.perceptual_grade_lut_fit import control_appearance


def settings(d):
    unit = d.origin.copy()
    unit[alt_toning.PAIRS] = np.linspace(.49, .512, 10).reshape(5, 2)
    unit[alt_black.LEVEL] = .045
    unit[control_appearance.CONTRAST] += .08
    unit[list(d.regional_indices)] = .71, .32
    unit[model.OUTPUT] = .6, .5, .7
    return unit


class PlacementTests(unittest.TestCase):
    def test_seeds_and_host_jacobian(self):
        source = model.design()
        seeds = [layout.seed(source, i) for i in range(4)]
        self.assertEqual(seeds[0], source)
        self.assertEqual(len(set(seeds)), 4)
        for d in seeds:
            self.assertEqual(model.Design.read(d.fields()), d)
            domain = layout.Domain(d)
            self.assertEqual(len(domain.active), 14)
            z = domain.unit()
            v, jac = domain.unpack(z)
            self.assertTrue(domain.valid(v))
            self.assertEqual(np.linalg.matrix_rank(jac), 14)
            np.testing.assert_allclose(v, domain.base, atol=1.e-12)
            for i, step in enumerate(np.eye(14) * 1.e-6):
                slope = (domain.unpack(z + step)[0] - domain.unpack(z - step)[0]) / 2.e-6
                np.testing.assert_allclose(slope, jac[:, i], atol=1.e-7)
            for mode in ("xyz", "aces"):
                np.testing.assert_allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10)
        with self.assertRaises(ValueError):
            model.Design.read(b22_model.design().fields())
        self.assertNotEqual(source.fields(), replace(source, regional_peak=130.).fields())
        with self.assertRaises(ValueError):
            replace(source, regional_peak=101.)

    def test_axis_and_fades(self):
        d = model.design()
        domain = layout.Domain(d)
        for z in (np.zeros(14), np.ones(14)):
            values, _ = domain.unpack(z)
            self.assertTrue(domain.valid(values))
            moved = layout.updated(d, values)
            self.assertEqual(moved.saturation[-1], 1.)
            self.assertTrue(layout.boundaries(moved))
        for index, value in ((11, .49), (14, .91), (15, 100.), (5, 11.)):
            v = domain.base.copy()
            v[index] = value
            self.assertFalse(domain.valid(v))
        peaks = jnp.linspace(*layout.PEAK, 257)
        _, fraction, *_ = b02_color._axis(peaks)
        np.testing.assert_array_equal(fraction, 1.)
        np.testing.assert_allclose(b02_color.position(100., peaks), .8, atol=1.e-13)
        np.testing.assert_allclose(b02_color.position(peaks, peaks), 1., atol=1.e-13)

    def test_original_and_placed_pixel_paths(self):
        source = model.design()
        moved = layout.seed(source, 1)
        v = layout.Domain(moved).base
        scene = np.array([[.02, .045, .075], [.18, .06, .08], [-.12, .34, .57], [1., .55, .08], [3., 2., 1.]])
        for mode in ("xyz", "aces"):
            unit = settings(source)
            theta = model.decode(unit, source.mask(mode), source)
            actual, _ = model.predict(theta, scene, mode=mode, design=source)
            expected, _ = b22_model.predict(theta, scene, mode=mode, design=b22_model.design())
            np.testing.assert_array_equal(actual, expected)
            dynamic, _ = model.Placement.predict(theta, scene, mode=mode, design=source,
                                                  knots=alt_order_knots.knots(v[:11]), shapes=v[11:])
            frozen = model.decode(unit, moved.mask(mode), moved)
            reference, _ = model.predict(frozen, scene, mode=mode, design=moved)
            np.testing.assert_allclose(dynamic, reference, atol=1.e-11, rtol=1.e-11)
            self.assertGreater(float(jnp.max(jnp.abs(dynamic - actual))), 1.e-4)

    def test_all_fourteen_native_pixel_derivatives(self):
        d = model.design()
        theta = model.Placement.decode(settings(d), d.mask("xyz"), d)
        scene = np.geomspace(.0001, 10., 80)[:, None] * np.array([1.2, .8, .6])
        weights = np.random.default_rng(2025).normal(size=scene.shape)

        def projection(v):
            _, coords = model.Placement.predict(theta, scene, mode="xyz", design=d,
                                                 knots=alt_order_knots.knots(v[:11]), shapes=v[11:])
            return jnp.sum(coords * weights)

        v = layout.Domain(d).base
        value = jax.jit(projection)
        grad = np.asarray(jax.jit(jax.grad(projection))(v))
        np.testing.assert_array_equal(grad[[5, 9]], 0.)
        for i in layout.ACTIVE:
            with self.subTest(name=layout.NAMES[i]):
                step = max(1., abs(v[i])) * 1.e-6
                delta = np.eye(len(v))[i] * step
                slope = (value(v + delta) - value(v - delta)) / (2. * step)
                self.assertGreater(abs(grad[i]), 1.e-7)
                np.testing.assert_allclose(grad[i], slope, atol=1.e-6, rtol=1.e-5)
