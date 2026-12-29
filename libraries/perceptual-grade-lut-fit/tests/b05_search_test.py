"""Continuous B05 layout, matched controls, active gradients and training-only selection."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_model, b02_search, b03_model, b05_layout, b05_model as model, b05_screen, b05_search,
    control_appearance, f9_place,
)


class B05SearchTests(TestCase):
    prior = b03_model.Design(9, 8, saturation=(.03, .62, .63, .86, .95))

    def test_all_screens_and_spacing_floors(self):
        designs = {}
        for i in range(b05_screen.LANES):
            group = b05_screen.lane(i)
            self.assertEqual(len({spec[:2] for spec in group}), 1)
            for spec in group:
                d = b05_screen.initial(self.prior, *spec)
                self.assertEqual(d.key, model.code(*spec))
                self.assertNotIn(d.key, designs)
                self.assertEqual(model.Design.read(d.fields()), d)
                self.assertEqual(d.locations, self.prior.locations)
                self.assertEqual(len(d.saturation), 5 if d.response == 2 else 6)
                self.assertAlmostEqual(d.saturation[-3] - d.saturation[2], 0. if d.response == 2 else .01)
                expected = np.full(4, d.spacing / 100.)
                if d.targeted:
                    expected[[0, 2, 3]] = .01
                np.testing.assert_array_equal(d.gaps, expected)
                self.assertTrue(np.all(model.widths(d.saturation) >= expected - 1.e-12))
                designs[d.key] = d
        self.assertEqual(len(designs), 38)
        self.assertEqual(sum(d.targeted for d in designs.values()), 8)
        self.assertRaises(ValueError, model.Design, 12, spacing=1, targeted=True)
        self.assertRaises(ValueError, model.Design, 12, geometry=8, spacing=2, targeted=True)
        self.assertRaises(ValueError, model.Design, 12, response=7)
        self.assertRaises(ValueError, model.Design, 12, response=7, saturation=(0., .2, .51, .5, .7, 1.))
        self.assertRaises(ValueError, model.Design, 12, spacing=5, saturation=(0., .2, .24, .7, 1.))

    def test_layout_jacobians_and_all_saturation_box_corners(self):
        for response, targeted in product((2, 7), (False, True)):
            for spacing in model.SPACINGS:
                if spacing == 1 and targeted:
                    continue
                v = (.04, .28, .48, .72, .96) if response == 2 else (.04, .28, .48, .55, .72, .96)
                d = model.Design(12, saturation=v, response=response, targeted=targeted, spacing=spacing)
                n = len(v)
                domain = b05_layout.Domain(d)
                u = domain.unit()
                self.assertEqual(len(u), 10 + n)
                values, jac = domain.unpack(u)
                np.testing.assert_allclose(values, domain.base, atol=1.e-13)
                self.assertEqual(np.linalg.matrix_rank(jac), len(u))
                np.testing.assert_array_equal(jac[:-n, -n:], 0.)
                np.testing.assert_array_equal(jac[-n:, :-n], 0.)
                for i, delta in enumerate(np.eye(len(u)) * 1.e-5):
                    diff = (domain.unpack(u + delta)[0] - domain.unpack(u - delta)[0]) / 2.e-5
                    np.testing.assert_allclose(jac[:, i], diff, rtol=1.e-8, atol=1.e-9)
                for corner in product((0., 1.), repeat=n):
                    edge = domain.unpack(np.r_[u[:-n], corner])[0]
                    self.assertTrue(domain.valid(edge), (d.key, corner, edge))
                    moved = b05_layout.updated(d, edge)
                    limits = b05_layout.boundaries(moved, expanded=True)
                    self.assertTrue(limits)
                    self.assertEqual("neutral_band" in limits, response == 7 and corner[3] == 0.)
                    rebuilt = b05_layout.Domain(moved)
                    np.testing.assert_allclose(rebuilt.unpack(rebuilt.unit())[0], edge, atol=1.e-13)

    def test_warm_start_drops_middle_only_and_local_starts_match(self):
        point = self.prior.origin.copy()
        point[[control_appearance.FOLLOW, -2, -1, control_appearance.PIVOT]] = [.05, .25, .73, .6]
        self.assertEqual(model.BUDGET, (2, 60))
        for mode, response in product(("aces", "xyz"), (2, 7)):
            d = b05_screen.initial(self.prior, 0, response, 5)
            self.assertEqual(d.mask(mode).sum(), self.prior.mask(mode).sum() - 1)
            self.assertEqual(len(b02_model.numbers(d)), 7)
            active = [d.names()[i] for i in b02_model.numbers(d)]
            self.assertEqual(active[-2:], ["shadow_color", "highlight_color"])
            z = b05_screen.warm_start(d, point, mode)
            before = np.array(b02_model.decode(point, self.prior.mask(mode), self.prior))
            before[-2], before[-1] = before[-1], 0.
            np.testing.assert_allclose(b02_model.decode(z, d.mask(mode), d), before, atol=1.e-12)
            jobs = b05_search.starts_for([d], mode, starts=2)
            self.assertEqual([i for _, i, _ in jobs], [0, 1])
            reference = b02_search.starts_for([d], mode, starts=8)
            np.testing.assert_array_equal([z for _, _, z in jobs], [reference[i][2] for i in (0, 1)])
            self.assertRaises(ValueError, b05_search.starts_for, [d], mode, starts=4)

    def test_all_dynamic_heights_have_gradients_and_match_frozen_pixels(self):
        scene = np.geomspace(.00001, 18., 257)[:, None] * np.array([.28, .62, .39])
        for response in (2, 7):
            levels = (.04, .28, .48, .72, .96) if response == 2 else (.04, .28, .48, .55, .72, .96)
            d = model.Design(12, saturation=levels, response=response)
            z = d.origin.copy()
            z[[control_appearance.FOLLOW, -2]] = [.75, .21]
            point = jnp.asarray(f9_place.hue.encode_destinations(z, f9_place.hue.study.CENTERS))

            def loss(native):
                return jnp.sum(f9_place._coordinates(point, native, scene, "xyz", d, model)**2)

            evaluate = jax.jit(loss)
            native = b05_layout.Domain(d).base
            grad = jax.jit(jax.grad(loss))(native)
            n = len(levels)
            self.assertGreater(float(np.min(np.abs(grad[-n:]))), 1.e-6)
            for i in range(-n, 0):
                delta = np.eye(len(native))[i] * 1.e-5
                diff = (evaluate(native + delta) - evaluate(native - delta)) / 2.e-5
                np.testing.assert_allclose(diff, grad[i], rtol=1.e-4, atol=.001)
            frozen = replace(d, saturation=tuple(np.asarray(levels) + .02))
            theta = b02_model.decode(z, frozen.mask("xyz"), frozen)
            expected = b02_model.render(theta, scene, mode="xyz", design=frozen)[1]
            np.testing.assert_allclose(evaluate(b05_layout.Domain(frozen).base), np.sum(expected**2), rtol=1.e-10)

    def test_selection_keeps_matched_controls_and_training_leaders(self):
        rows = []
        for i in range(b05_screen.LANES):
            for spec in b05_screen.lane(i):
                d = b05_screen.initial(self.prior, *spec)
                ratio = 2. + i + d.spacing / 100.
                if d.response == 2 and d.geometry == 8 or d.response == 7 and d.targeted:
                    ratio = 1. + d.spacing / 100.
                rows.append(dict(code=d.key, design=d.fields(), chart="training", ratio=ratio,
                                 boundaries=b05_layout.boundaries(d, expanded=True), holdout=-ratio,
                                 sample=dict(ratio=-ratio, iterations=30)))
        ranked, selected = b05_search.shortlist(rows[::-1])
        expected = {model.code(0, r, s) for r in (2, 7) for s in (1, 5)}
        expected.update({model.code(8, 2, 1), model.code(0, 7, 2, True)})
        self.assertEqual({r["code"] for r in selected}, expected)
        self.assertEqual(b05_search.summary(ranked, selected).count("| Yes |"), 6)
        selection = b05_search.select(selected, dict(chart="training", screen=ranked))
        self.assertEqual([model.entry(selection, i)[0] for i in range(6)], [r["code"] for r in selected])
        self.assertRaises(ValueError, b05_search.shortlist, rows[:-1] + [rows[0]])
        self.assertRaises(ValueError, b05_search.shortlist, rows[:-1] + [dict(rows[-1], ratio=np.nan)])
        self.assertRaises(ValueError, b05_search.select, selected, dict(chart="other", screen=ranked))
