"""F9-044 reference replay, static and differentiable placement, and slider domains."""
from dataclasses import replace
import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_order_knots, alt_tone, alt_toning, balance_model as prior,
    control_appearance as a, control_toning as tint, control_toning_search as search,
    f9_model as model, full, warp_cost,
)


_SCENE = jnp.array([[0., 0., 0.], [.3, .3, .3], [-.04, .1, .4], [-.35, -.27, -.08], [.8, .33, -.37],
                    [2., .03, .09], [4., 5., 7.]])
_POINTS = jnp.array([[0., 0., 0.], [0., 13., -.1], [-.1, 2., 3.], [-4., .2, -.4], [-28., 18., 47.],
                     [-180., -85., 22.], [20., 0., 0.], [54., 8., .05], [84., 55., -16.], [250., 120., -60.]])


def _settings(design):
    v = design.reset.copy()
    v[9:12] = [.83, 27., 700.]
    v[alt_tone.FIT], v[alt_tone.SHADOW] = -.8, .41
    v[a.FOLLOW], v[alt_black.LEVEL] = .57, 9.
    v[alt_toning.PAIRS] = [[-3., 2.], [4., -6.], [4., 3.], [2., 8.], [-5., 14.]]
    v[list(a.APPEARANCE_INDICES)] = [1.7, .31, .47, .2, .31]
    return jnp.asarray(v)


class F9ModelTest(unittest.TestCase):
    def test_matched_reference(self):
        ref, new = prior.BASELINE, model.BASELINE
        self.assertEqual(ref.key, new.key)
        np.testing.assert_array_equal(new.origin, ref.origin)
        np.testing.assert_allclose(new.reset, ref.reset, atol=1.e-12)
        for mode in ("xyz", "aces"):
            np.testing.assert_array_equal(ref.mask(mode), new.mask(mode))
            actual = search.tasks([new], mode, starts=8)
            expected = search.tasks([ref], mode, starts=8)
            for (_, _, x), (_, _, y) in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(new.warp_values(x), prior.PARENT.warp_values(y))
            z = actual[2][2]
            settings = model.decode(z, new.mask(mode), new)
            np.testing.assert_array_equal(settings, prior.decode(z, ref.mask(mode), ref))
            np.testing.assert_allclose(model.physical(settings, new), prior.physical(settings, ref), atol=1.e-12)
            np.testing.assert_allclose(model.predict(settings, _SCENE, mode=mode, design=new),
                                       prior.predict(settings, _SCENE, mode=mode, design=ref), atol=1.e-12)
        work = warp_cost.measure(lambda t, x: model.grade(t, x, design=new, display=True),
                                 jnp.asarray(new.reset), jnp.ones((1, 3)))
        self.assertEqual((work["cpu"], work["gpu"]), (2147, 1827))

    def test_black_branches(self):
        for kind, floor in itertools.product(model.BLACKS, (.025, .05, .1, .2)):
            design = model.Design(black=kind, floor=floor)
            m, q = design.locations[6], design.locations[9]
            j = m * jnp.r_[jnp.linspace(-1.1, 1.1, 1025), -1., 0., q, .5, 1.]
            for b in (0., model.maximum(design)):
                with self.subTest(family=kind, floor=floor, level=b):
                    mapped, slope = jax.jvp(lambda x: model.black_j(design, x, b, m, q), (j,), (jnp.ones_like(j),))
                    recovered = model.black_j(design, mapped, b, m, q, inverse=True)
                    np.testing.assert_allclose(recovered, j, atol=1.e-10, rtol=1.e-10)
                    np.testing.assert_allclose(mapped[[-5, -4, -1],], [-m, b, m], atol=1.e-12)
                    self.assertAlmostEqual(float(slope.min()), floor if b else 1.)
                    self.assertAlmostEqual(model.minimum(design, b), float(slope.min()))
                    if not b:
                        np.testing.assert_allclose(mapped, j, atol=1.e-12)
            if kind != "current":
                self.assertEqual(q, 0.)

    def test_slider_domains(self):
        new = model.Design(ranges=model.RANGES)
        active = new.mask("aces")
        h = model.physical(model.decode(np.ones_like(new.origin), active, new), new)
        self.assertAlmostEqual(h[11], 40000.)
        self.assertAlmostEqual(h[0], 8.)
        np.testing.assert_allclose(h[full.WARP][:-1].reshape(6, 5)[0], [2., 250., 180., 2., 95.])
        self.assertAlmostEqual(h[full.WARP.stop - 1], 2.)
        self.assertAlmostEqual(h[alt_tone.FIT], 4.)
        self.assertAlmostEqual(h[alt_tone.SHADOW], 4.)
        self.assertAlmostEqual(h[a.FOLLOW], 2.)
        np.testing.assert_allclose(h[alt_toning.PAIRS], 150.)
        self.assertAlmostEqual(h[a.CONTRAST], 8.)
        self.assertAlmostEqual(h[a.PIVOT], 3.)
        self.assertAlmostEqual(h[new.names().index("output_shared_limit")], 3.)
        for p in (0., .25, .5, .95):
            z = new.origin.copy()
            z[a.SLOPE], z[a.KNEE] = 1., p / .95
            expected = .9 / max(.45, model.stages.chroma_slope.raw_saturation(p))
            self.assertAlmostEqual(float(model.decode(z, active, new)[a.SLOPE]), expected)
        self.assertEqual(len(model.hits(new, np.ones_like(new.origin), "aces")), 66)
        self.assertEqual(len(model.hits(new, np.ones_like(new.origin), "xyz")), 62)

    def test_reset_and_range_transport(self):
        base = model.BASELINE
        z = search.tasks([base], "aces", starts=8)[6][2]
        for d in (replace(base, ranges=model.RANGES), model.Design(black="spline", floor=.025),
                  model.Design(ranges=("highlights",), locations=(*model.LOCATIONS[:7], 500., *model.LOCATIONS[8:]))):
            self.assertEqual(d, model.Design.read(d.fields()))
            self.assertNotEqual(d.key, base.key)
            initial = model.decode(d.origin, d.mask("aces"), d)
            np.testing.assert_allclose(initial, d.reset, atol=1.e-10)
            np.testing.assert_allclose(model.grade(initial, _SCENE, design=d), _SCENE, atol=1.e-10)
            changed = model.remap(z, base, d)
            self.assertTrue(d.certified(d.warp_values(changed)))
            np.testing.assert_allclose(model.remap(changed, d, base), z, atol=1.e-12)
            np.testing.assert_allclose(model.decode(changed, d.mask("aces"), d)[full.WARP],
                                       d.warp_values(changed), atol=1.e-12)

    def test_stages_and_dynamic_placement(self):
        for kind, powers in zip(model.BLACKS, (model.SHAPES, (1., 1., .5), (1.5, 3., 2.), (2., 4., .25)),
                                strict=True):
            d = model.Design(black=kind, shapes=powers)
            theta = _settings(d)
            knots = alt_order_knots.knots(d.locations)
            for token in d.order:
                moved = model.advance(token, theta, _POINTS, knots, d)
                dynamic = model.advance(token, theta, _POINTS, knots, d, shapes=jnp.asarray(powers))
                np.testing.assert_allclose(moved, dynamic, atol=1.e-10, rtol=1.e-10)
                back = model.advance(token, theta, moved, knots, d, inverse=True)
                np.testing.assert_allclose(back, _POINTS, atol=1.e-8, rtol=1.e-8)
            result = model.grade(theta, _SCENE, design=d)
            np.testing.assert_allclose(model.grade(theta, result, design=d, inverse=True), _SCENE,
                                       atol=1.e-8, rtol=1.e-8)

        def loss(v, shape):
            return model.grade(theta, _SCENE, design=d, knots=alt_order_knots.knots(v), shapes=shape).sum()

        loc = jnp.asarray(d.locations)
        p = jnp.array([.8, 2.2, 1.3])
        grads = jax.grad(loss, (0, 1))(loc, p)
        self.assertTrue(all(np.isfinite(g).all() for g in grads))
        for direction, value in zip(np.eye(3), grads[1], strict=True):
            step = 1.e-5 * direction
            finite_difference = (loss(loc, p + step) - loss(loc, p - step)) / 2.e-5
            np.testing.assert_allclose(value, finite_difference, rtol=1.e-4, atol=1.e-6)

    def test_constraints(self):
        for bad in (dict(black="unknown"), dict(floor=0.), dict(shapes=(.25, 2., .5)), dict(ranges=("unused",)),
                    dict(locations=(*model.LOCATIONS[:5], 110., *model.LOCATIONS[6:])),
                    dict(locations=(.3, *model.LOCATIONS[1:]))):
            self.assertRaises(ValueError, model.Design, **bad)
        self.assertRaises(ValueError, model.grade, model.BASELINE.reset, _SCENE, design=model.BASELINE,
                          display=True, inverse=True)
