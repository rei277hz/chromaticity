"""Photographic rounding preserves the control law, geometric bounds and independent axes."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b09_layout, b10_fit, b10_model, b11_grid as grid, b11_model, b11_round, control_landmarks, control_toning,
)


def layout():
    d = b10_model.Design(seed=8, source_floor=.00125, kappa=(.5, .5), authority=(1.6, 1.6),
                         expanded_ranges=("saturation", "slope", "warp-exposure"),
                         geometry_values=(.724, 1.), saturation=(.051, .505, .64, .8247, 1.))
    v = np.array(d.locations)
    v[list(grid.EV)] = control_landmarks.neutral(np.array([.01251, 61.18, .994, 12.88, 43.8, 444.45, 434.9]))
    v[[5, 6, 10]] = (77.49, 58.91, .395)
    return grid.Grid(replace(d, locations=tuple(v)))


class GridTests(TestCase):
    def test_independent_photographic_references(self):
        g = layout()
        self.assertEqual(len(g.source), 15)
        nearest = g.direct(False)
        self.assertEqual(nearest[:9], (-14., -1.5, -7.5, -4., -2., 75., 60., 1., 1.))
        self.assertFalse(g.legal(nearest))
        for k, ev in grid.ANCHORS.items():
            p = grid.shifted(nearest, [k], [ev])
            d = g.model(p)
            self.assertEqual(grid.record(p)["special"], [grid.NAMES[k]])
            self.assertAlmostEqual(control_toning.nits(d.locations[k]), 36.54 if k in (1, 4) else 1000.)
            self.assertEqual(d.ties, ())
            self.assertEqual([i for i in grid.INDICES if g.native(p)[i] != g.native(nearest)[i]], [k])
        np.testing.assert_allclose(g.native(g.source), g.domain.base, atol=1.e-12)

    def test_only_grid_ticks_and_axis_specific_exceptions_count(self):
        p = layout().direct(True)
        self.assertIn("tone_midtones", grid.record(p)["fine"])
        for i, v in ((0, -13.9), (1, grid.ANCHORS[7]), (5, 76.), (9, .402), (14, .71)):
            with self.assertRaisesRegex(ValueError, grid.NAMES[i]):
                grid.record(grid.shifted(p, [i], [v]))

    def test_two_sided_probes_and_legality_are_separate(self):
        g = layout()
        for fine in (False, True):
            p = g.nearest_legal(fine)
            self.assertTrue(g.legal(p))
            self.assertTrue(g.supported(p))
            self.assertLessEqual(max(b09_layout.peaks(g.model(p))), 15.)
            pairs = g.neighbors(p, lambda q: 1. + sum(abs(x-y) for x, y in zip(p, q)))
            self.assertEqual(len(pairs), 15)
            for name, x in zip(grid.NAMES, p, strict=True):
                self.assertLess(pairs[name]["lower"]["value"], x)
                self.assertGreater(pairs[name]["upper"]["value"], x)
                self.assertGreater(pairs[name]["lower"]["ratio"], 1.)
            self.assertEqual(pairs["tone_shadows"]["lower"]["value"], -14.25)
        self.assertFalse(g.supported(grid.shifted(g.direct(False), [0], [-14.25])))

    def test_sampled_training_loss_matches_frozen_design(self):
        g = layout()
        scene = np.array([[.005, .002, .004], [.09, .13, .2], [.9, 1., .8], [2., 3., 4.]])
        weights = np.array([.1, .2, .3, .4])
        data = scene, np.zeros_like(scene), weights
        rows = [(mode, b10_fit.draws(g.design, mode, True)[2][2], data, 1.) for mode in ("xyz", "aces")]
        screen = b11_round.Screen(g, rows, workers=1)
        for point in (g.nearest_legal(False), g.nearest_legal(True)):
            d = g.model(point)
            expected = []
            for mode, z, _, _ in rows:
                theta = b11_model.decode(screen.transport(z, point[6]), d.mask(mode), d)
                _, coords = b11_model.render(theta, scene, mode=mode, design=d)
                expected.append(weights @ np.sum(np.asarray(coords)**2, axis=1))
            np.testing.assert_allclose(screen.losses(point), expected, rtol=1.e-10)

    def test_adjustment_budget_and_shortlist_include_both_exact_anchors(self):
        class Sample:
            @staticmethod
            def score(p):
                return 1. + sum((x-y)**2 for x, y in zip(p, g.source))

            adjust = score

        g = layout()
        studies = [b11_round.study(g, Sample(), fine, "training") for fine in (False, True)]
        for s in studies:
            self.assertEqual(len(s["history"]), 10)
            self.assertTrue(all(r["adjusted"] <= 8 for r in s["history"]))
            self.assertEqual(len(s["anchors"]), 4)
        picks = b11_round.choose(studies, g)
        self.assertEqual(len({tuple(r["grid"].values()) for r in picks}), 6)
        self.assertTrue(picks[0]["direct"])
        self.assertTrue(all(row["legal"] for row in picks[1:]))
        self.assertTrue(any(any("midtones" in k for k in row["special"]) for row in picks))
        self.assertTrue(any(any(k in ("tone_peak", "toning_highlights") for k in row["special"]) for row in picks))
        with self.assertRaises(ValueError):
            b11_round.choose([studies[0], dict(studies[1], chart="other")], g)

    def test_each_finalist_keeps_response_reserve_and_cold_draws(self):
        g = layout()
        for i in range(6):
            d = replace(g.model(g.nearest_legal(True)), seed=i)
            self.assertEqual(b11_model.Design.read(d.fields()).key, f"B11-{i:03d}")
            for mode in ("xyz", "aces"):
                cost = b10_fit.Reserve(d, mode, .008)
                self.assertTrue(cost.reserve)
                self.assertEqual(cost.penalty(d.origin)[0], 0.)
                draws = b10_fit.draws(d, mode, True)
                self.assertEqual(len(draws), 4)
                for _, _, z in draws:
                    self.assertTrue(d.certified(d.warp_values(z)))
                    self.assertTrue(0. < z[8] < 1.)
