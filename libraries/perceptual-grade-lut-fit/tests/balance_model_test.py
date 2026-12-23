"""Regression, arithmetic and reversibility checks for one-pass Toning designs."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_order_knots, alt_order_pool, alt_tone, alt_toning, balance_model as model,
    balance_pipeline as laws, control_appearance as appearance, control_toning_search as search,
    full, warp, warp_cost, warp_model,
)


_SCENE = jnp.array([[0., 0., 0.], [-.04, .1, .4], [.3, .3, .3], [2., .03, .09], [-.3, -.5, -.1]])
_ROWS = jnp.array([[0., 0., 0.], [0., 15., -1.], [-.1, 2., 3.], [-4., .2, -.4], [-28., 18., 47.],
                   [-180., -85., 22.], [20., 0., 0.], [54., 8., .05], [84., 55., -16.], [250., 120., -60.]])


def _theta(d):
    values = d.reset.copy()
    anchors = values[full.WARP][:-1].reshape(6, 5)
    anchors[:, 0] = [.25, -.44, .01, .07, .1, -.1]
    anchors[:, 1] = [123., 5., -66., 12., 2., 20.]
    anchors[:, 2] = [130., 127., 110., 98., 138., 120.]
    anchors[:, 3] = [.23, -.2, -.3, .6, .1, .9]
    anchors[:, 4] = [-37., 30., 28., -12., -3., 88.]
    values[9:12] = [.6, 27., 700.]
    values[alt_tone.FIT], values[alt_tone.SHADOW] = -.8, .41
    values[appearance.FOLLOW], values[alt_black.LEVEL] = .57, 9.
    values[alt_toning.PAIRS] = [[-3., 2.], [4., -6.], [4., 3.], [2., 8.], [-5., 14.]]
    values[list(appearance.APPEARANCE_INDICES)] = [1.7, .31, .47, .2, .31]
    return jnp.asarray(np.where(d.mask("aces"), values, d.reset))


def _trace(d, **kwargs):
    return warp_cost.measure(lambda theta, rgb: model.grade(theta, rgb, design=d, **kwargs),
                             jnp.asarray(d.reset), jnp.ones((1, 3)))


class BalanceModelTest(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(len(model.ORDERS), 24)
        self.assertEqual(len({d.key for d in model.ORDERS}), 24)
        self.assertEqual(len({(alt_order_pool.equivalence(d.order), d.hue) for d in model.ORDERS}), 24)
        for d in model.ORDERS:
            self.assertEqual(model.Design.read(d.fields()), d)
            self.assertEqual(d.fields()["controls"], {"xyz": 62, "aces": 66})
            self.assertEqual(d.order.count("N"), 1)
            self.assertTrue(d.order.endswith("E"))
            with self.subTest(order=d.order, hue=d.hue):
                theta = _theta(d)
                rgb = model.grade(theta, _SCENE, design=d)
                back = model.grade(theta, rgb, design=d, inverse=True)
                np.testing.assert_allclose(back, _SCENE, rtol=1.e-8, atol=1.e-8)

    def test_baseline(self):
        d = model.BASELINE
        prior = warp_model.Design("f9", 44, model.LOCATIONS)
        self.assertEqual(d.key, "f9-044")
        for mode in ("xyz", "aces"):
            np.testing.assert_array_equal(d.mask(mode), prior.mask(mode))
            self.assertEqual(d.names(), prior.names())
            z = search.tasks([d], mode, starts=8)[3][2]
            np.testing.assert_array_equal(z, search.tasks([prior], mode, starts=8)[3][2])
            theta = model.decode(z, d.mask(mode), d)
            np.testing.assert_array_equal(theta, warp_model.decode(z, prior.mask(mode), prior))
            np.testing.assert_allclose(model.predict(theta, _SCENE, mode=mode, design=d),
                                       warp_model.predict(theta, _SCENE, mode=mode, design=prior), atol=1.e-12)
            rgb = model.grade(theta, _SCENE, design=d)
            np.testing.assert_allclose(model.grade(theta, rgb, design=d, inverse=True),
                                       warp_model.grade(theta, rgb, design=prior, inverse=True), atol=1.e-12)
        self.assertRaises(ValueError, model.grade, theta, _SCENE, design=d, display=True, inverse=True)

    def test_active_and_round_trip(self):
        self.assertEqual(len(model.REDUCTIONS), 22)
        expected = [7, 6, 6, 12, 1, 1, 1, 0, 1, 0, 0, 0, 2, 2, 2, 1, 1, 0, 1, 1, 1, 1]
        for edits, removed in zip(model.REDUCTIONS, expected, strict=True):
            d = model.Design(edits=edits)
            with self.subTest(edits=edits):
                self.assertEqual(d, model.Design.read(d.fields()))
                self.assertEqual(d.mask("aces").sum(), 66 - removed)
                self.assertTrue(d.mask("xyz")[:9].all())
                active = d.mask("aces")
                np.testing.assert_allclose(model.decode(d.origin, active, d)[active], d.reset[active], atol=1.e-10)
                z = search.tasks([d], "aces")[2][2]
                theta = model.decode(z, active, d)
                np.testing.assert_array_equal(theta[~active], d.reset[~active])
                theta = _theta(d)
                knots = alt_order_knots.knots(d.locations)
                for token in d.order:
                    moved = model.advance(token, theta, _ROWS, knots, d)
                    back = model.advance(token, theta, moved, knots, d, inverse=True)
                    np.testing.assert_allclose(back, _ROWS, rtol=1.e-8, atol=1.e-8)
                self.assertTrue(np.isfinite(model.grade(theta, _SCENE, design=d, display=True)).all())

    def test_combined(self):
        for edits in (("tint-white", "tint-extend"), ("threshold-only", "cmy-amount"),
                      ("drop-black", "black-quadratic"), ("sat-gain", "sat-contrast"), ("hue-cubic",)):
            self.assertRaises(ValueError, model.Design, edits=edits)
        d = model.Design("TBHDN", "CS", "linear", (
            "drop-exposure", "drop-midpoint-density", "drop-midpoint-hue", "drop-tangent", "drop-follow",
            "drop-shadow", "black-quadratic", "drop-middle", "tint-extend", "tint-linear", "tint-opponent",
            "sat-gain", "comp-rational", "comp-slope-zero", "comp-knee-default", "cmy-amount"))
        theta = _theta(d)
        result = model.grade(theta, _SCENE, design=d)
        np.testing.assert_allclose(model.grade(theta, result, design=d, inverse=True),
                                   _SCENE, rtol=1.e-8, atol=1.e-8)
        locations = jnp.asarray(d.locations)
        grad = jax.grad(lambda v: model.grade(theta, _SCENE[1:], design=d, knots=alt_order_knots.knots(v)).sum())
        self.assertTrue(np.all(np.isfinite(grad(locations))))

    def test_hue_and_density_knots(self):
        h = jnp.linspace(0., 360., 7201)
        i, t = warp.sector_fraction(h)
        for edits in ((), ("drop-midpoint-hue", "drop-midpoint-density")):
            for hue in model.HUES:
                d = model.Design(hue=hue, edits=edits)
                anchors = _theta(d)[full.WARP][:-1].reshape(6, 5)
                offsets = anchors[:, 2]
                y = h + offsets[i] + (laws.hue_segment(d, anchors, i, t) - 60. * t)
                self.assertTrue(np.all(np.diff(y) > 0.))
                self.assertAlmostEqual(float(y[-1] - y[0]), 360.)
                _, unwrapped, _, _ = laws.ramp(d, _theta(d))
                np.testing.assert_allclose(unwrapped, y, atol=1.e-10)
                jumps = laws.slope_jumps(d, _theta(d))
                self.assertEqual(len(jumps), 6 if edits else 12)
                if hue == "linear":
                    knot = np.arange(600, 7201, 1200 if edits else 600) % 7200
                    rates = np.diff(unwrapped) / .05
                    np.testing.assert_allclose(jumps, rates[knot] - rates[knot - 1], atol=1.e-10)
                else:
                    np.testing.assert_allclose(jumps, 0.)
                j, u = laws.source(d, anchors, y)
                diff = (30. + 60. * (j + u) - h + 180.) % 360. - 180.
                np.testing.assert_allclose(diff, 0., atol=1.e-10)
                g = 1. + .01 * anchors[:, 1]
                gain = laws.density(d, anchors, i, t)
                np.testing.assert_allclose(gain[600::1200], g)
                expected = ((g + jnp.roll(g, -1)) / 2. if edits else
                            jnp.sqrt(g * jnp.roll(g, -1)) * 2.**anchors[:, 3])
                np.testing.assert_allclose(gain[1200::1200], expected)

    def test_reductions_remove_arithmetic(self):
        full_cost = _trace(model.BASELINE, display=True)
        self.assertEqual((full_cost["cpu"], full_cost["gpu"]), (2147, 1827))
        for edits in (("drop-exposure",), ("drop-follow",), ("drop-black",),
                      ("comp-slope-zero",), ("drop-midpoint-hue",), ("drop-midpoint-density",)):
            with self.subTest(edits=edits):
                work = _trace(model.Design(edits=edits), display=True)
                self.assertLess(work["operations"], full_cost["operations"])
        self.assertLess(_trace(model.Design(hue="linear"), inverse=True)["cpu"],
                        _trace(model.BASELINE, inverse=True)["cpu"])
