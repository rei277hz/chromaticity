"""B08 slider budgets, matched regional travel and the shared training/replay pixel law."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, b02_color, b02_replay, b07_model, b08_model as model,
    control_appearance as app, control_toning,
)


_SCENE = np.geomspace(.000001, 21., 257)[:, None] * np.array([.56, .13, .29])
_LEVELS = (.10, .38, .57, .79, .95)
_LAWS = tuple(product((False, True), repeat=2))


class ModelTests(TestCase):
    def test_controls_design_roundtrip_and_budgets(self):
        self.assertEqual(model.budget(2), (2, 60))
        self.assertEqual(model.budget(4), (4, 200))
        keys = set()
        for odds, crossover in product(_LAWS, (False, True)):
            d = model.Design(odds=odds, crossover=crossover, beta=6.)
            self.assertNotIn(d.key, keys)
            keys.add(d.key)
            selected = dict(next=[dict(code=d.key, design=d.fields())])
            self.assertEqual(model.entry(selected, 0), (d.key, d, model))
            self.assertEqual(len(model.controls(d)), 13 + crossover)
            self.assertEqual(len(d.regional_indices), 2 + crossover)
            for mode, total in (("xyz", 63), ("aces", 67)):
                active = d.mask(mode)
                self.assertEqual(int(active.sum()), total + crossover)
                self.assertEqual(active[-1], crossover)
                self.assertEqual(d.names()[-1] == "tonal_crossover", crossover)
                np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-11)
                for u in (0., 1.):
                    theta = model.backend.decode(np.full_like(d.origin, u), active, d)
                    np.testing.assert_allclose(model.midpoint(d, theta), (2. * u - 1.) * .225)
                    self.assertEqual(float(theta[-1]), (2. * u - 1.) * crossover)
        for bad in (dict(odds=(False,)), dict(odds=(1, True)), dict(smooth=False), dict(ending="unknown"),
                    dict(beta=7.), dict(room=-.1), dict(crossover=1)):
            self.assertRaises(ValueError, model.Design, **bad)
        self.assertRaises(ValueError, b07_model.Design, shadow_id="detail", geometry_values=(.5, 1.), beta=6.)

    def test_legacy_matches_b07_and_transport_preserves_plateau_midpoints(self):
        prior = b07_model.Design(shadow_id="detail", geometry_values=(.5, 1.), smooth=True, beta=4.)
        d = model.Design()
        z = d.origin.copy()
        z[list(model.controls(d))] = np.linspace(.15, .9, len(model.controls(d)))
        for mode in ("xyz", "aces"):
            before = b07_model.decode(z, prior.mask(mode), prior)
            theta = model.decode(z, d.mask(mode), d)
            np.testing.assert_array_equal(theta, before)
            expected = b07_model.predict(before, _SCENE, mode=mode, design=prior)
            actual = model.predict(theta, _SCENE, mode=mode, design=d)
            np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)
            for odds in _LAWS:
                candidate = replace(d, odds=odds, crossover=True)
                warm = candidate.transport(z, mode)
                after = model.decode(warm, candidate.mask(mode), candidate)
                np.testing.assert_allclose(model.midpoint(candidate, after), model.midpoint(d, before))
                self.assertEqual(float(after[-1]), 0.)

    def test_crossover_rescales_bends_and_keeps_five_percent_floor(self):
        for knots, travel in ((_LEVELS, .15), ((.1, .16, .4, .8, 1.), .05),
                              ((.1, .3, .7, .94, 1.), .05), ((.1, .3, .7, .95, 1.), 0.)):
            d = model.Design(crossover=True, saturation=knots)
            self.assertAlmostEqual(float(model.crossover_span(knots)), travel)
            ratios = np.diff(knots)[::2] / np.diff(knots)[1::2]
            for position in (-1., 0., .45, 1.):
                theta = d.reset.copy()
                theta[-1] = position
                levels = np.asarray(d.effective_levels(theta))
                self.assertEqual((levels[0], levels[-1]), (knots[0], knots[-1]))
                self.assertAlmostEqual(levels[2], knots[2] + position * travel)
                self.assertGreaterEqual(np.diff(levels).min(), .05 - 1.e-12)
                np.testing.assert_allclose(np.diff(levels)[::2] / np.diff(levels)[1::2], ratios)

    def test_dynamic_geometry_matches_frozen_pixels_and_has_gradients(self):
        d = model.Design(odds=(True, False), crossover=True, beta=6.)
        frozen = replace(d, saturation=_LEVELS, geometry_values=(.62, .82))
        knots = alt_order_knots.knots(d.locations)
        shape = jnp.array([*d.shapes, *_LEVELS, *frozen.geometry_values])
        z = d.origin.copy()
        z[[alt_tone.SHADOW, app.FOLLOW, -2, -1]] = [.22, .07, .87, .87]
        theta = model.decode(z, d.mask("xyz"), d)

        def evaluate(v):
            return model.predict(theta, _SCENE, mode="xyz", design=d, knots=knots, shapes=v)[1]

        expected = model.predict(theta, _SCENE, mode="xyz", design=frozen)[1]
        np.testing.assert_allclose(evaluate(shape), expected, rtol=1.e-10, atol=1.e-10)
        grad = jax.jit(jax.grad(lambda v: jnp.sum(evaluate(v)**2)))(shape)
        self.assertTrue(np.all(np.isfinite(grad)))
        self.assertGreater(np.min(np.abs(grad[3:])), 1.e-9)

    def test_mixed_laws_on_signed_points_and_gradients_at_reset(self):
        rows = jnp.array([[0., 0., 0.], [0., 30., -40.], [1.e-14, -6., 8.], [-50., 0., 0.],
                          [-10., 1.e-8, 0.], [23., -.2, .1], [38., -20., 5.], [-120., -40., 90.]])
        for odds in _LAWS:
            d = model.Design(odds=odds, crossover=True, saturation=_LEVELS)
            self.assertEqual(b02_replay._iterative_inverses(d), ("T",))
            knots = alt_order_knots.knots(d.locations)
            for direction in (-1., 1.):
                z = d.origin.copy()
                z[list(d.regional_indices)] += .5 * direction * np.array([-1., 1., 1.])
                theta = model.decode(z, d.mask("xyz"), d).at[app.PIVOT].set(-.65).at[app.CONTRAST].set(1.8)
                moved = model.advance("F", theta, rows, knots, d)
                restored = model.advance("F", theta, moved, knots, d, inverse=True)
                np.testing.assert_allclose(control_toning.brightness(moved), control_toning.brightness(rows),
                                           atol=1.e-11, rtol=1.e-11)
                np.testing.assert_allclose(restored, rows, atol=1.e-10, rtol=1.e-11)
            h = b02_color.height(np.linspace(.001, 1., 101), d.locations[7])

            def guides(values):
                t = jnp.asarray(d.reset).at[jnp.array(d.regional_indices)].set(values)
                return d.guides(t, knots, h, model.prepare(t, knots, d)[1])

            for state in (jnp.zeros(3), jnp.array([-.5, .7, -.3])):
                jac = jax.jacfwd(guides)(state)
                self.assertTrue(np.isfinite(jac).all())
                for i, delta in enumerate(np.eye(3) * 1.e-5):
                    diff = (guides(state + delta) - guides(state - delta)) / 2.e-5
                    np.testing.assert_allclose(jac[..., i], diff, atol=1.e-8, rtol=1.e-6)
