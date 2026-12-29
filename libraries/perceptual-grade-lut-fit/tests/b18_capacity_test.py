"""B18 variable shoulder tests against B16 and the ACES display path."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b16_capacity, b16_spec, b18_model as model, control_model


SHAPED = ("power", "pivot", "tail")
ANCHOR = b16_spec.LOCATIONS[5]


def polar(hue, height, usage, gamut="ap1"):
    hue, height, usage = np.broadcast_arrays(hue, height, usage)
    c = usage * b16_capacity.capacity(hue, height, gamut)
    angle = np.deg2rad(hue)
    return np.stack((height, c * np.cos(angle), c * np.sin(angle)), axis=-1)


def target(u, knee, shape, family):
    """Full-strength mapping in relative chroma, independent of the stable implementation."""
    x = np.maximum(0., u - knee) / (1. - knee)
    if family == "power":
        p = .5 * 2.**(2. * shape)
        mapped = x / (1. + x**p)**(1. / p)
    elif family == "pivot":
        mapped = x / (1. + 2. * x**(.5 + .25 * shape) + x)
    else:
        x += (.75 * shape - .15 * shape**2) * np.maximum(0., x - 1.)**3 / np.maximum(1., x)**2
        mapped = x / (1. + np.sqrt(x))**2
    return np.where(u <= knee, u, knee + (1. - knee) * mapped)


class BlendedShoulderTests(unittest.TestCase):
    def test_fitted_controls_and_fixed_strength_comparisons(self):
        for family in (*SHAPED, "full", "off"):
            d = model.design(family)
            active, opened = d.mask("aces"), d.mask("xyz")
            shaped, enabled = family in SHAPED, family != "off"
            self.assertEqual(opened.sum(), 60)
            self.assertFalse(opened[model.OUTPUT].any())
            self.assertEqual(active.sum(), 60 + 2 * enabled + 2 * shaped)
            self.assertEqual(active[model.OUTPUT].tolist(), [shaped, enabled, shaped, False, enabled])
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            for stop in (0., 1.):
                unit = d.origin.copy()
                unit[model.OUTPUT] = stop
                out = np.asarray(model.decode(unit, active, d))
                self.assertEqual(out[model.STRENGTH], stop if shaped else float(family == "full"))
                if enabled:
                    self.assertAlmostEqual(out[model.KNEE], .99999 * stop)
                    self.assertAlmostEqual(out[model.DENSITY], 2. * stop - 1.)
                if shaped:
                    self.assertAlmostEqual(out[model.SHAPE], 2. * stop - 1.)
                np.testing.assert_allclose(model.decode(unit, opened, d), d.reset, atol=1.e-10)

    def test_zero_shape_matches_b16_across_strengths(self):
        hue = np.arange(-170., 180., 37.)[:, None, None]
        j = np.array([-.1, -100., .0002, 36., 105., 600., 1.e4])[:, None]
        u = np.array([0., .3, .65, .95, 1., 2., 60.])
        for gamut in b16_capacity.GAMUTS:
            p = polar(hue, j, u, gamut)
            for strength, density in ((0., -1.), (.23, -.7), (.6, .8), (1., 1.)):
                before = b16_capacity.compress(p, strength, .65, density, ANCHOR, "original", gamut)
                for family in SHAPED:
                    actual = model.compress(p, strength, .65, 0., density, ANCHOR, family, gamut)
                    np.testing.assert_allclose(actual, before, rtol=1.e-11, atol=1.e-11)

    def test_blend_precedes_density_and_capacity_reconstruction(self):
        hue = np.array([20., 95., 235.])[:, None, None]
        j = np.array([.5, 50., 200.])[:, None]
        u = np.array([.2, .7, .85, 1., 1.1, 3., 20.])
        p = polar(hue, j, u)
        knee = .65
        capacity = b16_capacity.capacity(hue, j)
        axis = np.where(j < ANCHOR, 2. * ANCHOR - ANCHOR**2 / j, j)
        for family in SHAPED:
            for shape in (-1., .4, 1.):
                full = target(u, knee, shape, family)
                self.assertLess(full.max(), 1.)
                for strength, density in ((0., 1.), (.35, .7), (.35, -.8), (1., 1.)):
                    q = model.compress(p, strength, knee, shape, density, ANCHOR, family)
                    usage = (1. - strength) * u + strength * full
                    shifted = axis - .9 * density / knee * (u - usage) * capacity
                    height = np.where(shifted >= ANCHOR, shifted,
                                      ANCHOR**2 / (ANCHOR + np.maximum(0., ANCHOR - shifted)))
                    np.testing.assert_allclose(q, polar(hue, height, usage), rtol=1.e-11, atol=1.e-11)
                    np.testing.assert_array_equal(q[..., 0, :], p[..., 0, :])
                    if strength == 0.:
                        np.testing.assert_array_equal(q, p)

    def test_shape_directions(self):
        p = polar(0., 50., [.3, .8, 1., 2., 10.])
        for family in SHAPED:
            results = [model.compress(p, .6, .65, z, 0., ANCHOR, family) for z in (-1., 0., 1.)]
            diff = np.diff(np.asarray(results)[..., 1], axis=0)
            np.testing.assert_array_equal(diff[:, 0], 0.)
            if family == "power":
                self.assertTrue(np.all(diff[:, 1:] > 0.))
            elif family == "pivot":
                self.assertTrue(np.all(diff[:, 1] > 0.))
                np.testing.assert_allclose(diff[:, 2], 0., atol=1.e-12)
                self.assertTrue(np.all(diff[:, 3:] < 0.))
            else:
                np.testing.assert_allclose(diff[:, :3], 0., atol=1.e-12)
                self.assertTrue(np.all(diff[:, 3:] > 0.))

    def test_black_neutral_and_fitting_gradients(self):
        points = jnp.array([[0., 0., 0.], [0., 12., -4.], [100., 0., 0.],
                            [1.e-6, 20., -10.], [50., 180., 30.]])
        for family in SHAPED:
            def response(p, sliders):
                return model.compress(p, *sliders, ANCHOR, family)

            q = response(points, [.75, .65, .8, -.5])
            np.testing.assert_array_equal(q[:3], [[0., 0., 0.], [0., 3., -1.], [100., 0., 0.]])
            grad = jax.jit(jax.grad(lambda p, s: response(p, s).sum(), argnums=(0, 1)))
            for sliders in ([0., .65, 0., 0.], [1., .99999, 1., 1.], [.5, 0., -1., -1.], [.6, .65, 0., 0.]):
                dp, ds = grad(points, jnp.array(sliders))
                self.assertTrue(np.isfinite(dp).all() and np.isfinite(ds).all())
            # A zero shape must still be trainable from the matched B16 start.
            self.assertGreater(abs(ds[2]), 1.e-6)
            self.assertGreater(abs(ds[3]), 1.e-6)

    def test_aces_scores_already_clamp_negative_ap1(self):
        signed = jnp.asarray([[-.1, .5, .2], [2., -.2, 1.], [.5, .1, -3.], [-1., -.1, -.5]])
        clamped = jnp.maximum(signed, 0.)
        display, score = control_model.score_rgb(signed, "aces")
        reference, expected = control_model.score_rgb(clamped, "aces")
        np.testing.assert_array_equal(display, reference)
        np.testing.assert_array_equal(score, expected)
        self.assertTrue(np.isfinite(score).all())
        # The same clamp would change the open XYZ comparison.
        self.assertFalse(np.array_equal(control_model.score_rgb(signed, "xyz")[0],
                                        control_model.score_rgb(clamped, "xyz")[0]))
