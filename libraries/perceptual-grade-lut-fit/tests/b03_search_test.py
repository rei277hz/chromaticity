"""B03 control budgets, warm starts, separate landmark domains and dynamic JAX derivatives."""
from dataclasses import replace
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, b02_color, b02_model, b02_search, b02_tone, b03_feasibility, b03_layout,
    b03_model as model, b03_screen, b03_search, control_appearance, f9_place, full,
)


class B03SearchTests(TestCase):
    def test_all_combinations_preserve_controls_and_matched_sobol_starts(self):
        seen, rows = {}, []
        for d in model.candidates():
            active = b02_model.numbers(d)
            expected = 5 + (d.family in (4, 10)) + 2 + (d.color in (6, 8))
            self.assertEqual(len(active), expected)
            self.assertEqual(model.Design.read(d.fields()), d)
            for mode in ("aces", "xyz"):
                self.assertEqual(d.mask(mode).sum(), d.base.mask(mode).sum() - 6 + expected)
                jobs = b03_search.starts_for([d], mode, starts=4)
                self.assertEqual([i for _, i, _ in jobs], list(range(4)))
                z = np.array([point for _, _, point in jobs])
                original = b02_search.starts_for([d], mode, starts=8)
                np.testing.assert_array_equal(z, [original[i][2] for i in (0, 1, 4, 5)])
                for i in active:
                    name = d.names()[i]
                    if name in b02_search._AUXILIARY:
                        np.testing.assert_array_equal(z[:, i], seen.setdefault((mode, name), z[:, i]))
            rows.append(dict(code=d.key, design=d.fields(), chart="train", ratio=1., boundaries=[]))
        refs = [dict(code=model.REFERENCE, design=b02_model.A02_1000.fields())]
        for t, c in ((4, 4), (4, 5), (3, 6)):
            d = b02_model.Design(t, c, "early")
            refs.append(dict(code=d.key, design=d.fields()))
        prior = dict(chart="train", next=refs)
        result = b03_search.select(rows[::-1], prior)
        self.assertEqual(len(result["next"]), 28)
        self.assertEqual(result["next"][:4], refs)
        self.assertEqual({model.entry(result, i)[1] for i in range(4, 28)}, set(model.candidates()))
        self.assertRaises(ValueError, b03_search.select, rows[:-1], prior)
        self.assertRaises(ValueError, b03_search.select, rows[:-1] + [rows[0]], prior)
        self.assertRaises(ValueError, model.Design, 2, 5)
        self.assertRaises(ValueError, model.Design, 3, 6, "late")
        self.assertRaises(ValueError, model.Design, 4, 5, saturation=(0., .5, .509, .8, 1.))
        self.assertRaises(ValueError, b02_model.Design, 4, 6, "early")

    def test_domains_jacobian_and_extremes(self):
        d = model.Design(10, 8, saturation=(.09, .36, .62, .77, .95))
        domain = b03_layout.Domain(d)
        u = domain.unit()
        self.assertEqual(u.shape, (15,))
        values, jac = domain.unpack(u)
        np.testing.assert_allclose(values, domain.base)
        self.assertEqual(np.linalg.matrix_rank(jac), 15)
        np.testing.assert_array_equal(jac[:-5, -5:], 0.)
        np.testing.assert_array_equal(jac[-5:, :-5], 0.)
        for i, delta in enumerate(np.eye(len(u)) * 1.e-5):
            g = (domain.unpack(u + delta)[0] - domain.unpack(u - delta)[0]) / 2.e-5
            np.testing.assert_allclose(jac[:, i], g, rtol=1.e-8, atol=1.e-9)
        for point in product((0., 1.), repeat=5):
            v = domain.unpack(np.r_[u[:-5], point])[0]
            self.assertTrue(domain.valid(v))
            moved = b03_layout.updated(d, v)
            self.assertTrue(b03_layout.boundaries(moved))
            rebuilt = b03_layout.Domain(moved)
            np.testing.assert_allclose(rebuilt.unpack(rebuilt.unit())[0], v, atol=1.e-13)

    def test_weighted_slopes_match_pchip_inside_and_keep_linear_tails(self):
        for family in (9, 10):
            d = model.Design(family, 8)
            target = alt_order_knots.knots(d.locations)[0]
            theta = d.reset.copy()
            theta[9:12] = [.63, 43., 2850.]
            theta[[alt_tone.SHADOW, alt_tone.FIT, -3]] = [1.25, -.7, 2.]
            fit = b02_tone.prepare(theta, target, family)
            x, y, rates, slopes = map(np.asarray, fit)
            baseline = PchipInterpolator(x, y).derivative()(x[1:-1])
            np.testing.assert_allclose(np.log2(slopes[1:-1] / baseline), [1.25, -.7, 2. if family == 10 else 0.],
                                       atol=1.e-12)
            np.testing.assert_allclose(slopes[[0, -1]], rates[[0, -1]])
            grid = jnp.r_[jnp.linspace(x[:-1], x[1:], 77).ravel(), x[-1] * 1.6]
            move = lambda h: b02_tone.remap(h, fit, family)
            mapped, derivative = jax.jvp(move, (grid,), (jnp.ones_like(grid),))
            self.assertGreater(float(derivative.min()), 0.)
            np.testing.assert_allclose(move(jnp.asarray(x)), y, atol=1.e-12)
            np.testing.assert_allclose(b02_tone.remap(mapped, fit, family, inverse=True), grid, atol=1.e-10)

    def test_b02_seed_recovers_shared_quadratic_guides(self):
        for t, c in ((4, 5), (3, 6)):
            old = b02_model.Design(t, c, "early")
            z = b02_search.starts_for([old], "xyz", starts=8)[5][2]
            new, (moved,) = b03_screen.warm_start(model.Design(t, c), old, [z], ["xyz"])
            theta = b02_model.decode(z, old.mask("xyz"), old)
            np.testing.assert_allclose(theta, b02_model.decode(moved, new.mask("xyz"), new))
            knots = alt_order_knots.knots(old.locations)
            def guides(d):
                color = b02_model.prepare(theta, knots, d)[1]
                return b02_color.guides(theta, knots, jnp.arange(256.), color)
            np.testing.assert_allclose(guides(old), guides(new), atol=1.e-12)
            independent = replace(new, locations=(*new.locations[:1], new.locations[1] + 2., *new.locations[2:]))
            np.testing.assert_allclose(guides(new), guides(independent), atol=1.e-12)

    def test_all_five_heights_are_live_in_training_and_replay(self):
        scene = np.geomspace(.00001, 18., 257)[:, None] * np.array([.28, .62, .39])
        for color in (5, 8):
            d = model.Design(10, color)
            v = b03_layout.Domain(d).base
            z = d.origin.copy()
            z[[control_appearance.FOLLOW, -2, -1]] = [.75, .21, .69]
            z[full.EFFECTS.start:full.EFFECTS.start + 8] = np.linspace(.47, .53, 8)
            point = jnp.asarray(f9_place.hue.encode_destinations(z, f9_place.hue.study.CENTERS))
            def loss(native):
                return jnp.sum(f9_place._coordinates(point, native, scene, "xyz", d, model)**2)
            evaluate = jax.jit(loss)
            grad = jax.jit(jax.grad(loss))(v)
            self.assertGreater(float(np.min(np.abs(grad[-5:]))), 1.e-6)
            for i in range(-5, 0):
                step = np.eye(len(v))[i] * 1.e-5
                diff = (evaluate(v + step) - evaluate(v - step)) / 2.e-5
                np.testing.assert_allclose(diff, grad[i], rtol=1.e-4, atol=.001)
            frozen = replace(d, saturation=(.02, .3, .65, .8, .98))
            decoded = b02_model.decode(z, frozen.mask("xyz"), frozen)
            expected = b02_model.render(decoded, scene, mode="xyz", design=frozen)[1]
            np.testing.assert_allclose(evaluate(b03_layout.Domain(frozen).base), np.sum(expected**2), rtol=1.e-10)

    def test_freeze_records_cost_respects_veto_and_reset_wins_ties(self):
        d = model.Design(4, 6)
        accepted, rejected = dict(passed=True), dict(passed=False)
        fit = dict(starts=[dict(start=i, best_unit=d.origin.tolist(), loss=loss)
                           for i, loss in enumerate((.1, .3, .2, .2))], reset_loss=.25)
        for reset, winner in ((.25, 2), (.2, None)):
            fit["reset_loss"] = reset
            with patch.object(b03_feasibility, "feasibility", side_effect=[accepted, rejected] + [accepted] * 3):
                b03_feasibility.freeze(d, b02_model, "xyz", None, {"photo": fit})
            self.assertEqual(fit["start"], winner)
            self.assertEqual(fit["unconstrained_start"], 0)
            self.assertAlmostEqual(fit["loss_cost"], .1)
            self.assertFalse(fit["starts"][0]["feasibility"]["passed"])
