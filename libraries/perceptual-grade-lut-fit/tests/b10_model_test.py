"""Check B10 transport, reversible edits, solver costs and travel classification."""
from itertools import product
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_model, b05_replay, b06_model, b09_audit, b09_model, b09_starts,
    b10_fit, b10_model as model, control_appearance as app, f9_model, linear, stages,
)


def parent():
    return b09_model.Design(seed=24, source_floor=.00125, kappa=(.5, .5), authority=(1.2, 1.2))


def decode(d, z, mode="aces"):
    return model.decode(z, d.mask(mode), d)


class ModelTests(TestCase):
    def test_identity_and_physical_transfer(self):
        src = parent()
        d = model.candidate(src, 1, 1.5)
        self.assertEqual(model.Design.read(d.fields()), d)
        for mode in ("xyz", "aces"):
            np.testing.assert_allclose(decode(d, d.origin, mode), d.reset, atol=1.e-10)
            np.testing.assert_allclose(d.warm(src.origin, mode, src), d.origin, atol=1.e-11)
            z = src.origin.copy()
            z[list(src.regional_indices)] = [0., 1.]
            z[5:11] = [.04, .07, .55, .48, .3, .6]
            z[[app.KNEE, app.SLOPE, app.PIVOT, f9_model._PROTECTION]] = [.15, 1., .9, 0.]
            moved = d.warm(z, mode, src)
            np.testing.assert_allclose(decode(d, moved, mode), decode(src, z, mode), atol=1.e-10)
            for _, i, draw in b09_starts.starts_for([d], mode, starts=4):
                self.assertTrue(d.certified(d.warp_values(draw)))
                self.assertAlmostEqual(d.warp_values(draw)[-1], float(decode(d, draw, mode)[f9_model._PROTECTION]))
        self.assertRaises(ValueError, d.warm, z, "xyz", b09_model.Design())

    def test_directional_basis_excludes_collinearity_and_zero_radius(self):
        d = model.candidate(parent(), 1, 1.5)
        z = np.tile(d.origin, (16, 1))
        z[:, 5:9] = list(product((0., 1.), repeat=4))
        values = jax.vmap(lambda x: decode(d, x))(jnp.asarray(z))
        matrices = np.asarray(jax.vmap(linear.linear_matrix)(values[:, :9]))
        self.assertGreater(np.min(np.linalg.det(matrices)), 1.e-5)
        # Every intermediate separation angle stays on the same side of
        # 0 and 180 degrees. No target y coordinate reaches its clip.
        axes = linear._ANCHORS - linear.WHITE_XY
        phase = np.degrees(np.arctan2(axes[:, 1], axes[:, 0]))
        separation = abs((phase[1] - phase[0] + 180.) % 360. - 180.)
        self.assertGreater(separation - model._SEPARATION, 0.)
        self.assertLess(separation + model._SEPARATION, 180.)
        self.assertGreater(linear.WHITE_XY[1] - model._RADIUS[1] * np.linalg.norm(axes, axis=1).max(), .01)
        for i, unit in enumerate(z):
            physical = model.physical(values[i], d)
            self.assertAlmostEqual(physical[7], 90. * (unit[7] * 2. - 1.))
            self.assertAlmostEqual(physical[8], 50. * (unit[8] * 2. - 1.))

    def test_density_independent_of_knee_in_slider_units(self):
        d = model.candidate(parent(), 1, 1.6)
        z = d.origin.copy()
        z[app.STRENGTH] = .45
        points = jnp.array([[5., .01, 0.], [-75., 20., -100.], [90., -210., 50.], [0., 0., 0.]])
        knots = alt_order_knots.knots(d.locations)
        for density, knee in product((0., .2, .5, .8, 1.), (0., .75, 1.)):
            z[app.SLOPE] = density
            moved = b06_model.edit(d, z, app.KNEE, knee)
            self.assertEqual(moved[app.KNEE], knee)
            theta = decode(d, moved)
            self.assertAlmostEqual(model.physical(theta, d)[app.SLOPE], 2. * density - 1.)
            rate = theta[app.SLOPE] * stages._decode_saturation(theta[app.KNEE])
            self.assertLessEqual(abs(float(rate)), .9 + 1.e-12)
            out = b02_model.advance("C", theta, points, knots, d)
            np.testing.assert_allclose(b02_model.advance("C", theta, out, knots, d, inverse=True),
                                       points, rtol=1.e-10, atol=1.e-10)
            if knee == 0. and density != .5:
                self.assertIsNotNone(b09_audit._old_side(d, app.SLOPE, moved, {}))
            if knee == 1.:
                self.assertIsNone(b09_audit._old_side(d, app.SLOPE, moved, {}))

    def test_regional_extremes_keep_smooth_guides_and_algebraic_inverse(self):
        d = model.candidate(parent(), 1, 1.6)
        knots = alt_order_knots.knots(d.locations)
        rows = jnp.array([[1., 2., .4], [0., 0., 0.], [-12., 15., 3.], [103., -20., 55.]])
        for pair in product((0., 1.), repeat=2):
            z = d.origin.copy()
            z[list(d.regional_indices)] = pair
            theta = decode(d, z)
            curves = b05_replay.curves(d, theta)
            self.assertTrue(b05_replay.profile_check(d, curves)["passed"])
            result = b02_model.advance("F", theta, rows, knots, d)
            np.testing.assert_allclose(b02_model.advance("F", theta, result, knots, d, inverse=True),
                                       rows, rtol=1.e-10, atol=1.e-10)
            for i, endpoint in zip(d.regional_indices, pair, strict=True):
                self.assertEqual(b09_audit._old_side(d, i, z, dict(midpoint=.4 * (2 * endpoint - 1))),
                                 "high" if endpoint else "low")

    def test_weighted_training_cost_is_finite_and_exactly_zero_at_reset(self):
        d = model.candidate(parent(), 1, 1.5)
        cost = b10_fit.Reserve(d, "xyz", .004)
        self.assertEqual(cost.penalty(d.origin.tolist())[0], 0.)
        self.assertTrue(np.all(cost.penalty(d.origin)[1] == 0.))
        z = d.origin.copy()
        for i in [app.SLOPE, *d.regional_indices, f9_model._PROTECTION, 0, 5, 7]:
            for p in (.01, .035, .5, .9, .99):
                z[i] = p
                value, grad = cost.penalty(z.tolist())
                delta = np.eye(len(z))[i] * 1.e-7
                numeric = (cost.penalty(z + delta)[0] - cost.penalty(z - delta)[0]) / 2.e-7
                self.assertAlmostEqual(numeric, grad[i], places=6)
                self.assertGreaterEqual(value, 0.)
        self.assertEqual(cost.penalty(z)[1][f9_model._LIMIT], 0.)
        self.assertTrue(np.isfinite(cost.penalty(np.zeros_like(z))[0]))
        self.assertTrue(np.isfinite(cost.penalty(np.ones_like(z))[0]))

    def test_response_cost_covers_both_neighbors_and_the_output_bypass(self):
        d = model.candidate(parent(), 7, 1.6)
        cost = b10_fit.Reserve(d, "aces", .004)
        value, grad = cost.penalty(d.origin)
        self.assertEqual(value, 0.)
        np.testing.assert_array_equal(grad, np.zeros_like(grad))
        z = d.origin.copy()
        hue = f9_model._ANCHORS[:, 2]
        shadow, highlight = d.regional_indices
        z[hue[-1]] += .15
        z[[shadow, highlight, 9, app.SLOPE, f9_model._PROTECTION]] = [.9, .06, .1, .8, .17]
        magenta = b09_model._THRESHOLDS.start + 1
        z[magenta] = .76
        self.assertEqual(cost.response_cost(z)[1][magenta], 0.)
        z[f9_model._LIMIT] = .018
        value, grad = cost.penalty(z)
        self.assertGreater(value, 0.)
        self.assertLess(grad[hue[0]], 0.)
        self.assertAlmostEqual(grad[hue[0]], -grad[hue[-1]])
        for i in [hue[0], hue[-1], shadow, highlight, 9, app.SLOPE, f9_model._PROTECTION,
                  magenta, f9_model._LIMIT]:
            delta = np.eye(len(z))[i] * 1.e-7
            numeric = (cost.penalty(z + delta)[0] - cost.penalty(z - delta)[0]) / 2.e-7
            self.assertAlmostEqual(numeric, grad[i], places=6)

    def test_moderated_draws_avoid_the_linear_separation_limit(self):
        d = model.candidate(parent(), 7, 1.6)
        for mode in ("xyz", "aces"):
            draws = b09_starts.starts_for([d], mode, starts=4, factors=b10_fit.MODERATED)
            self.assertTrue(all(0. < z[8] < 1. for _, _, z in draws))
