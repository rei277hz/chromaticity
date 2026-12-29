"""B09 full-domain curvature, fade constraints and independent source travel."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b08_model, b09_layout as layout, b09_model as model, b09_screen as screen, b09_search as search,
    control_landmarks,
)


class LayoutTests(TestCase):
    def test_lowering_the_source_floor_preserves_every_s3_landmark(self):
        source = b08_model.Design(saturation=(.13, .52, .63, .9498, .9999), geometry_values=(.66, 1.))
        rows = screen.singles(source)
        floors = [model.Design.read(row["design"]) for row in rows if row["group"] == "floor"]
        self.assertEqual(tuple(d.source_floor for d in floors), screen.FLOORS)
        for d in floors:
            self.assertEqual(d.locations, source.locations)
            self.assertEqual(d.geometry_values, source.geometry_values)
            self.assertEqual(d.saturation, source.saturation)
            self.assertAlmostEqual(layout.headroom(d), np.log2(source.reset[9] / d.source_floor))
        changed = model.Design.read(rows[screen.FIXED - 1]["design"])
        self.assertEqual(changed.saturation, (*source.saturation[:3], .9, 1.))
        self.assertLess(layout.peaks(changed).max(), .51 * layout.peaks(floors[0]).max())

    def test_domain_jacobian_and_packed_highlight_corners(self):
        for centered, full, fade in product((False, True), (False, True), (.1, .125, .25)):
            with self.subTest(centered=centered, full=full, fade=fade):
                d = model.Design(centered=centered, full_span=full, fade=fade,
                                 geometry_values=(.55, 1. if full else .81),
                                 saturation=(.07, .25, .4, .7 if centered else .73, 1.))
                domain = layout.Domain(d, expanded=True)
                z = domain.unit()
                v, jac = domain.unpack(z)
                self.assertEqual(len(z), 16 - centered - full)
                self.assertTrue(domain.valid(v))
                np.testing.assert_allclose(v, domain.base, atol=1.e-12)
                self.assertEqual(np.linalg.matrix_rank(jac), len(z))
                for i, delta in enumerate(np.eye(len(z)) * 1.e-6):
                    plus, _ = domain.unpack(z + delta)
                    minus, _ = domain.unpack(z - delta)
                    np.testing.assert_allclose((plus - minus) / 2.e-6, jac[:, i], atol=1.e-7)
                bad = v.copy()
                bad[17] = 1. - fade / 2.
                self.assertFalse(domain.valid(bad))
                columns = [domain.active.index(i) for i in (16, 17) if i in domain.active]
                for corner in product((0., 1.), repeat=len(columns)):
                    z[columns] = corner
                    v, _ = domain.unpack(z)
                    self.assertTrue(domain.valid(v), v)
                    self.assertEqual(v[18], 1.)
                    self.assertGreaterEqual(min(np.diff(v[16:19])), fade - 1.e-12)
                    if centered:
                        self.assertAlmostEqual(2. * v[17], v[16] + v[18])
                    candidate = layout.updated(d, v)
                    new = layout.Domain(candidate, expanded=True)
                    np.testing.assert_allclose(new.unpack(new.unit())[0], v, atol=1.e-12)
                    hits = layout.boundaries(candidate, expanded=True)
                    self.assertNotIn("high", hits)
                    if corner[0]:
                        self.assertIn("highlight_inner", hits)
                        self.assertIn("highlight_outer", hits)

    def test_extrema_cover_both_signs_and_the_entire_saturation_axis(self):
        # A skewed response peaks away from the midpoint and the three drawn
        # guides. Sample the full law independently of the extrema solver.
        u = np.linspace(0., 1., 40001)
        t = np.linspace(0., 1., 20001)
        for kappa, authority in (((0., .5), (.9, .9)), ((.5, .5), (1.2, 1.2)), ((.75, .5), (1.2, .9))):
            d = model.Design(kappa=kappa, authority=authority, saturation=(.05, .14, .2, .86, 1.))
            shifts = layout.maximum_shifts(d)
            peaks = layout.peaks(d)
            for i, (k, a) in enumerate(zip(kappa, authority, strict=True)):
                levels = d.saturation[2 * i:2 * i + 3]
                for amount in (-a, a):
                    shift = amount * u * (1. - u) / (1. + k * amount * (2. * u - 1.))
                    self.assertAlmostEqual(float(np.abs(shift).max()), shifts[i], places=8)
                rate = shifts[i] / (levels[2] - levels[0])
                slope = rate * (6. * t**2 - 4. * t**3)
                second = rate * 12. * t * (1. - t)
                curvature = second / (1. + slope**2)**1.5
                np.testing.assert_allclose(peaks[2 * i:2 * i + 2], curvature.max() / np.diff(levels), rtol=1.e-7)
        # Equal midpoint displacement on the quadratic and odds references.
        earlier = b08_model.Design(odds=(False, True))
        current = model.Design(kappa=(0., .5))
        np.testing.assert_allclose(layout.maximum_shifts(earlier), layout.maximum_shifts(current))
        self.assertGreater(layout.maximum_shifts(earlier)[1], .225)

    def test_geometry_penalty_tracks_floor_and_uses_actual_regional_authority(self):
        loc = list(model.Design().locations)
        loc[0] = control_landmarks.neutral(.02)
        d = model.Design(locations=tuple(loc), saturation=(.08, .42, .72, .89, 1.),
                         kappa=(0., .5), authority=(.9, 1.2))
        domain = layout.Domain(d, expanded=True)
        z = domain.unit()
        v, jac = domain.unpack(z)
        cost, grad = layout.regularizer(d, v)
        wider = replace(d, source_floor=.00125)
        self.assertAlmostEqual(cost - layout.regularizer(wider, v)[0], .035 * (3. - 1.)**2)
        self.assertGreater(cost, layout.regularizer(replace(d, authority=(.9, .9)), v)[0])
        self.assertLess(grad[0], 0.)
        self.assertGreater(grad[17], 0.)
        np.testing.assert_array_equal(grad[np.r_[1:14, 19:21]], 0.)
        for i, delta in enumerate(np.eye(len(z)) * 2.e-6):
            plus, _ = domain.unpack(z + delta)
            minus, _ = domain.unpack(z - delta)
            hi, lo = layout.costs(d, np.stack((plus, minus)))
            np.testing.assert_allclose(grad @ jac[:, i], (hi - lo) / 4.e-6, atol=1.e-7, rtol=1.e-6)

    def test_training_portfolio_contains_recoverable_geometry_and_matched_parents(self):
        prior = b08_model.Design()
        rows = screen.singles(prior)

        def place(row):
            d = model.Design.read(row["design"])
            domain = layout.Domain(d, expanded=True)
            self.assertTrue(domain.valid(domain.base), d.key)
            np.testing.assert_allclose(domain.unpack(domain.unit())[0], domain.base, atol=1.e-12)
            info = screen.proxy(d, [d.origin], ["aces"])
            self.assertEqual(info["exact"], 0)
            return dict(row, ratio=1. + .0001 * d.seed, proxy=info, initial=row["design"])

        originals = [place(r) for r in rows]
        crossed = [place(r) for r in search.proposals(originals)]
        self.assertEqual(len(crossed), screen.COMBINED)
        selected = search.shortlist(originals + crossed)
        self.assertEqual(len(selected), screen.FINALISTS)
        self.assertIn(originals[screen.FIXED - 1], selected)
        designs = search.selection(selected)
        self.assertEqual(len(set(d["code"] for d in designs)), len(designs))
        parents = {d["parent"]: d["design"] for d in designs if not d["penalty"]}
        self.assertEqual(len(parents), screen.FINALISTS)
        for d in designs:
            if d["penalty"]:
                self.assertIn(d["penalty"], search.WEIGHTS)
                self.assertEqual(d["design"], dict(parents[d["parent"]], seed=d["design"]["seed"]))
