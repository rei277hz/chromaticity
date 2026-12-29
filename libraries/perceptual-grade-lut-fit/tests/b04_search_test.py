"""B04 continuous search domains, gradient flow, inversion and training-only selection."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_color, b02_model, b02_tone, b03_model, b04_layout, b04_model as model,
    b04_screen, b04_search, control_appearance, f9_place,
)


class B04SearchTests(TestCase):
    prior = b03_model.Design(9, 8, saturation=(.06, .35, .62, .81, .95))

    def test_dynamic_layout_and_jacobian(self):
        for g in range(10):
            for r in (0, 6):
                d = b04_screen.initial(self.prior, 12, g, r)
                self.assertEqual(model.Design.read(d.fields()), d)
                domain = b04_layout.Domain(d)
                u = domain.unit()
                self.assertEqual(len(u), 15 - 2 * (d.fixed_ends + d.centered) + (r == 6))
                v, jac = domain.unpack(u)
                np.testing.assert_allclose(v, domain.base)
                self.assertEqual(np.linalg.matrix_rank(jac), len(u))
                for i, delta in enumerate(np.eye(len(u)) * 1.e-5):
                    diff = (domain.unpack(u + delta)[0] - domain.unpack(u - delta)[0]) / 2.e-5
                    np.testing.assert_allclose(jac[:, i], diff, rtol=1.e-8, atol=1.e-9)
                for pt in product((0., 1.), repeat=len(u) - 10):
                    native = domain.unpack(np.r_[u[:10], pt])[0]
                    self.assertTrue(domain.valid(native))
                    rebuilt = b04_layout.Domain(b04_layout.updated(d, native))
                    np.testing.assert_allclose(rebuilt.unpack(rebuilt.unit())[0], native, atol=1.e-13)
        self.assertRaises(ValueError, model.Design, 12, geometry=6, saturation=self.prior.saturation)
        self.assertRaises(ValueError, model.Design, 12, response=4, skew=-1.)
        self.assertRaises(ValueError, model.Design, 12, response=2)

    def test_warm_controls_and_common_starts(self):
        loc = [control_appearance.FOLLOW, -2, -1]
        point = self.prior.origin.copy()
        point[loc] = [.05, .25, .73]
        point[control_appearance.PIVOT] = .6
        for mode, response in product(("aces", "xyz"), range(7)):
            d = b04_screen.initial(self.prior, 9, 8, response)
            original = self.prior.mask(mode)
            self.assertEqual(d.mask(mode).sum(), original.sum() - (response in (1, 2)))
            z = b04_screen.warm_start(d, point, mode)
            before = np.array(b02_model.decode(point, original, self.prior))
            after = np.asarray(b02_model.decode(z, d.mask(mode), d))
            if response == 2:
                before[-2], before[-1] = before[-1], 0.
            if response == 1:
                before[control_appearance.PIVOT] = 0.
            np.testing.assert_allclose(after, before, atol=1.e-12)
            jobs = b04_search.starts_for([d], mode, starts=2)
            self.assertEqual([i for _, i, _ in jobs], [0, 1])

    def test_tone_slopes_and_inversion(self):
        target = alt_order_knots.knots(self.prior.locations)[0]
        theta = self.prior.reset.copy()
        theta[9:12] = [.8, 34., 2000.]
        fits = {t: b02_tone.prepare(theta, target, t) for t in (*model.FAMILIES, 5)}
        np.testing.assert_allclose(fits[11][3], .5 * (fits[9][3] + fits[3][3]))
        np.testing.assert_allclose(fits[12][3][:3], fits[9][3][:3])
        self.assertAlmostEqual(float(fits[12][3][3]), float(np.sqrt(np.prod(fits[12][2][2:]))))
        np.testing.assert_allclose(fits[13][3], fits[9][3])
        for left, right in zip(fits[14], fits[5], strict=True):
            np.testing.assert_allclose(left, right)
        for family, prepared in fits.items():
            x, y = prepared[:2]
            u = jnp.linspace(0., x[-1] * 1.5, 1001)
            v = b02_tone.remap(u, prepared, family)
            self.assertTrue(np.all(np.diff(v) > 0.))
            np.testing.assert_allclose(b02_tone.remap(x, prepared, family), y, atol=1.e-12)
            np.testing.assert_allclose(b02_tone.remap(v, prepared, family, inverse=True), u, atol=1.e-10)

    def test_skewed_guide_inverse_including_linear_and_rim_limits(self):
        u = jnp.linspace(0., 1., 1001)
        for skew in (-1., -.9, -.3, 0., .4, .9, 1.):
            for d in (-.97, -.9, 0., .9, .97, skew * .9):
                v = u + d * u * (1. - u) / (1. + max(-skew, 0.) + skew * u)
                self.assertTrue(np.all(np.diff(v) > 0.))
                gain = b02_color.gain(u, d, False, skew=skew)
                recovered = b02_color.gain(v, d, True, skew=skew)
                np.testing.assert_allclose(gain * recovered, 1., atol=2.e-11, rtol=0.)
                if skew == 0.:
                    np.testing.assert_allclose(gain, b02_color.gain(u, d, False))

    def test_dynamic_skew_and_shape_reproduce_frozen_pixels(self):
        d = replace(b04_screen.initial(self.prior, 12, 8, 6), skew=.36)
        z = d.origin.copy()
        z[[control_appearance.FOLLOW, -2, -1]] = [.75, .21, .69]
        point = jnp.asarray(f9_place.hue.encode_destinations(z, f9_place.hue.study.CENTERS))
        scene = np.geomspace(.00001, 18., 257)[:, None] * np.array([.28, .62, .39])

        def loss(v):
            return jnp.sum(f9_place._coordinates(point, v, scene, "xyz", d, model)**2)

        evaluate = jax.jit(loss)
        native = b04_layout.Domain(d).base
        grad = jax.jit(jax.grad(loss))(native)
        self.assertGreater(float(np.min(np.abs(grad[-6:]))), 1.e-6)
        for i in range(-6, 0):
            step = np.eye(len(native))[i] * 1.e-5
            diff = (evaluate(native + step) - evaluate(native - step)) / 2.e-5
            np.testing.assert_allclose(diff, grad[i], rtol=1.e-4, atol=.001)
        frozen = replace(d, skew=-.3, saturation=(.02, .3, .65, .8, .98))
        theta = b02_model.decode(z, frozen.mask("xyz"), frozen)
        expected = b02_model.render(theta, scene, mode="xyz", design=frozen)[1]
        np.testing.assert_allclose(evaluate(b04_layout.Domain(frozen).base), np.sum(expected**2), rtol=1.e-10)

    def test_rank_only_uses_full_training_and_enforces_coverage(self):
        def row(t, g, r):
            d = b04_screen.initial(self.prior, t, g, r)
            return dict(code=d.key, design=d.fields(), ratio=t + g * .1 + r * 100.,
                        boundaries=b04_layout.boundaries(d), holdout=-t, validation=-g)

        rows = [row(t, g, 0) for t in model.FAMILIES for g in range(10)]
        parents = b04_search.parents(rows)
        self.assertEqual(len({r["design"]["geometry"] for r in parents}), 4)
        self.assertTrue(any(r["design"]["family"] in (13, 14) for r in parents))
        self.assertTrue(any(r["design"]["geometry"] in (5, 6, 7) for r in parents))
        responses = [row(p["design"]["family"], p["design"]["geometry"], r)
                     for p in parents for r in range(1, 7)]
        full, selected = b04_search.shortlist(rows[::-1], responses[::-1])
        self.assertEqual((len(full), len(selected)), (84, 6))
        self.assertEqual(selected[0]["code"], "B04-T3-G0-R0")
        self.assertIn("B04-T3-G5-R0", [r["code"] for r in selected])
        self.assertIn("B04-T3-G0-R1", [r["code"] for r in selected])
        self.assertRaises(ValueError, b04_search.shortlist, rows, responses[:-1])
        self.assertRaises(ValueError, b04_search.parents, rows[:-1] + [rows[0]])
