"""B08 placement coordinates, independent geometry constraints and training preferences."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b08_layout as layout, b08_model as model, b08_screen as screen, control_landmarks, tone,
)


def _designs():
    seed = model.Design(saturation=(.10, .31, .55, .78, .94), geometry_values=(.45, .76))
    yield seed
    yield replace(seed, reverse=True)
    for ending, centered, full in product(("peak", "plateau"), (False, True), (False, True)):
        end = 1. if ending == "peak" else .94
        yield replace(seed, ending=ending, centered=centered, full_span=full,
                      saturation=(.10, .31, .55, (.55 + end) / 2. if centered else .78, end),
                      geometry_values=(.45, 1. if full else .76))


class LayoutTests(TestCase):
    def test_initial_pool_and_crossover_screening_use_fitted_heights(self):
        seeds = list(screen.initial(model.Design()))
        self.assertEqual(len(seeds), screen.COUNT)
        self.assertEqual(len({d.key for d in seeds}), len(seeds))
        self.assertEqual({d.beta for d in seeds}, {0., 2., 4., 6.})
        for d in seeds:
            domain = layout.Domain(d, expanded=True)
            self.assertTrue(domain.valid(domain.base), d.key)
            np.testing.assert_allclose(domain.unpack(domain.unit())[0], domain.base, atol=1.e-12)
            self.assertEqual(model.Design.read(d.fields()), d)
            if d.room:
                self.assertAlmostEqual(layout.headroom(d.locations[0]), d.room)
        for end, crossover in product(("peak", "plateau"), (False, True)):
            variants = [d for d in seeds if d.ending == end and d.crossover == crossover]
            self.assertEqual({d.odds for d in variants}, set(product((False, True), repeat=2)))
            d = variants[0]
            z = np.tile(d.origin, (3, 1))
            z[:, -1] = [0., .5, 1.]
            self.assertEqual(screen.proxy(d, z)["exact"], 0)
            z[:, d.regional_indices[0]] = .7
            levels = []
            for unit in z:
                theta = model.decode(unit, d.mask("xyz"), d)
                levels.append(d.effective_levels(theta))
            stats = screen.proxy(d, z)
            self.assertEqual(stats["exact"], 2 if crossover else 0)
            self.assertAlmostEqual(stats["curvature"], layout.peaks(levels).max())

    def test_domain_jacobians_and_structural_coordinates(self):
        for d in _designs():
            with self.subTest(design=d.key):
                domain = layout.Domain(d, expanded=True)
                point = domain.unit()
                self.assertEqual(len(point), 17 - d.centered - d.full_span - (d.ending == "peak"))
                self.assertEqual(len(domain.active), len(point))
                values, jac = domain.unpack(point)
                self.assertTrue(domain.valid(values))
                np.testing.assert_allclose(values, domain.base, atol=1.e-12)
                self.assertEqual(np.linalg.matrix_rank(jac), len(point))
                for i, delta in enumerate(np.eye(len(point)) * 1.e-6):
                    plus, _ = domain.unpack(point + delta)
                    minus, _ = domain.unpack(point - delta)
                    np.testing.assert_allclose((plus - minus) / 2.e-6, jac[:, i], atol=1.e-7)
                if d.centered:
                    np.testing.assert_allclose(2. * jac[17], jac[16] + jac[18])
                if not d.centered and not domain.forward:
                    self.assertEqual(jac[18, domain.active.index(17)], 0.)
                for index in domain.structural:
                    bad = values.copy()
                    bad[index] -= .01
                    self.assertFalse(domain.valid(bad))

    def test_packed_corners_and_boundary_labels(self):
        for d in _designs():
            domain = layout.Domain(d, expanded=True)
            base = domain.unit()[:len(domain.inner.active)]
            for corner in product((0., 1.), repeat=len(domain.active) - len(base)):
                v, _ = domain.unpack(np.r_[base, corner])
                self.assertTrue(domain.valid(v), (d.key, corner, v))
                self.assertGreaterEqual(np.diff(v[14:19]).min(), .05 - 1.e-12)
                if d.ending == "peak":
                    self.assertEqual(v[18], 1.)
                if d.centered:
                    self.assertAlmostEqual(v[17], (v[16] + v[18]) / 2.)
                if d.full_span:
                    self.assertEqual(v[20], 1.)
                updated = layout.updated(d, v)
                rebuilt = layout.Domain(updated, expanded=True)
                np.testing.assert_allclose(rebuilt.unpack(rebuilt.unit())[0], v, atol=1.e-12)
            edge = replace(d, saturation=(*d.saturation[:3], .775 if d.centered else .78, 1.),
                           geometry_values=(.1, 1.))
            hits = layout.boundaries(edge, expanded=True)
            self.assertEqual("high" in hits, d.ending != "peak")
            self.assertEqual("shadow_geometry_1" in hits, not d.full_span)
            self.assertIn("shadow_geometry_0", hits)

    def test_curvature_proxy_for_every_half_and_neutral_headroom(self):
        levels = np.array([(.02, .15, .57, .95, 1.), (.10, .28, .53, .74, .95), (0., .05, .10, .9, 1.)])
        estimates = layout.peaks(levels)
        self.assertEqual(estimates.shape, (3, 4))
        t = np.linspace(0., 1., 100001)
        for row, estimate in zip(levels, estimates, strict=True):
            np.testing.assert_array_equal(layout.peaks(row), estimate)
            for i, (a, b, c) in enumerate((row[:3], row[-3:])):
                rate = .225 / (c - a)
                speed = rate * (6. * t**2 - 4. * t**3)
                curvature = 12. * rate * t * (1. - t) / (1. + speed**2)**1.5
                exact = curvature.max() / np.array([b - a, c - b])
                np.testing.assert_allclose(estimate[2 * i:2 * i + 2], exact, rtol=.002)
        stops = np.array([0., .15, 1., 2.5, 3.5, 6.])
        heights = control_landmarks.neutral(tone.LOWER[0] * np.exp2(stops))
        np.testing.assert_allclose(layout.headroom(heights), stops, atol=1.e-12)

    def test_penalty_and_projected_gradient_at_constrained_layout(self):
        locations = list(model.Design().locations)
        locations[0] = control_landmarks.neutral(tone.LOWER[0] * 2.)
        d = model.Design(ending="plateau", crossover=True, room=3.5, locations=tuple(locations),
                         saturation=(.017, .26, .68, .928, .99), geometry_values=(.4, .8))
        domain = layout.Domain(d, expanded=True)
        point = domain.unit()
        v, jac = domain.unpack(point)
        cost, grad = layout.regularizer(d, v)
        self.assertGreater(cost, .035 * (3.5 - 1.)**2)
        self.assertAlmostEqual(cost, layout.costs(d, v))
        self.assertLess(grad[0], 0.)
        self.assertLess(grad[14], 0.)
        self.assertGreater(grad[17], 0.)
        np.testing.assert_array_equal(grad[np.r_[1:14, 19:21]], 0.)
        for i, delta in enumerate(np.eye(len(point)) * 2.e-6):
            plus, _ = domain.unpack(point + delta)
            minus, _ = domain.unpack(point - delta)
            expected = (layout.costs(d, plus) - layout.costs(d, minus)) / 4.e-6
            np.testing.assert_allclose(grad @ jac[:, i], expected, atol=1.e-7, rtol=1.e-6)
        # A centered peak is an intentional endpoint. Only a requested plateau pays for its absence.
        v[14:19] = [.10, .30, .50, .75, 1.]
        peak = replace(d, ending="peak", room=0., centered=True)
        self.assertAlmostEqual(layout.costs(peak, v), 0.)
        self.assertAlmostEqual(layout.costs(replace(peak, ending="plateau"), v), .03)
