"""Training-only three-anchor placement and matched contrast comparisons."""
from dataclasses import replace
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_three_anchor as study,
    control_three_select as select, control_toning as parent,
)


class ThreeSelectionTest(unittest.TestCase):
    def test_domain_and_rounding(self):
        for layout in model.THREE:
            seeds = [select.seed_units(layout, i) for i in range(8)]
            self.assertEqual(len(np.unique(seeds, axis=0)), 8)
            for u in [*seeds, np.zeros_like(seeds[0]), np.ones_like(seeds[0]),
                      np.array([.5, 0., 1., .3, 0.])[:len(seeds[0])]]:
                d = select.design_at(layout, u)
                for k in d.knots:
                    self.assertGreaterEqual(np.diff(k).min(), model.GAP - 1.e-10)
                options = select.nearby(d)
                self.assertGreater(len(options), 0)
                for v in options:
                    half = select.design_at(layout, v, rounded=True)
                    for k in half.knots:
                        ticks = 2. * np.log2(parent.nits(k[1:-2]) / 203.)
                        np.testing.assert_allclose(ticks, ticks.round(), atol=1.e-11)
                if layout == "shared3":
                    np.testing.assert_array_equal(*d.knots)
                elif layout == "tone3":
                    self.assertEqual(tuple(map(len, d.knots)), (6, 5))
                else:
                    self.assertEqual(tuple(map(len, d.knots)), (5, 6))

    def test_solve(self):
        scene = np.array([[.03, .2, .1], [.01, .02, .003], [.2, .33, .34], [1.2, 1.1, .02]])
        rows = []
        for mode in ("xyz", "aces"):
            base = study.BASELINE
            z = base.origin.copy()
            z[9:12] = [.65, .61, .4]
            z[model.SHADOW] = .7
            z[model.COLOR[0]] = [.54, .52]
            warped = select.placement._before(model.decode(z, base.mask(mode), base), scene)
            _, target = model.render(base.reset, scene, mode=mode, design=base)
            rows.append((mode, z, (warped, target, np.ones(len(scene))), 1.))
        for layout in model.THREE:
            u = select.seed_units(layout, 0)
            d = select.design_at(layout, u)
            _, settings = select.problem(rows, layout, u)
            size = sum(len(select.placement._downstream(mode, p)) for mode, *_ in rows for p in select.positions(d))
            self.assertEqual(len(settings), size)
            result = select.fit_seed(rows, layout, 0, steps=4)
            self.assertGreater(result["iterations"], 0)
            self.assertTrue(np.isfinite(result["ratio"]))
            rounded = select.polish(rows, layout, result, 0, 32, steps=2)
            self.assertEqual(len(rounded), 1)
            self.assertTrue(rounded[0]["design"]["rounded"])
            json.dumps([result, rounded], allow_nan=False)
            # Check derivatives of both independently sized location arrays.
            direction = np.linspace(.1, -.3, len(u))
            epsilon = 1.e-5
            plus, minus = [select.make_knots(u + s * epsilon * direction, layout) for s in (1., -1.)]
            for a, b, jac in zip(plus, minus, select.knots_jac(u, layout), strict=True):
                np.testing.assert_allclose((a - b) / (2. * epsilon), jac @ direction, atol=1.e-7)

    def test_candidates(self):
        trials, rounded = [], []
        for layout in model.THREE:
            for i in range(8):
                d = select.design_at(layout, select.seed_units(layout, i))
                trials.append({"seed": i, "design": d.fields(), "ratio": 8 - i})
            for i, u in enumerate(select.nearby(d)):
                half = select.design_at(layout, u, rounded=True)
                rounded.append({"design": half.fields(), "ratio": i})
        selection = select.select({}, trials, rounded, 5)
        candidates = [d for group in select.placement.batches(selection) for d in group]
        self.assertEqual(len({d.key for d in candidates}), 10)
        self.assertEqual(len(candidates) + len(study.INITIAL), 13)
        for d in candidates:
            if d.extra_tone is not None:
                self.assertIn(replace(d, middle_contrast=not d.middle_contrast), candidates)
            if not d.rounded:
                np.testing.assert_array_equal(d.knots[0], select.make_knots(select.seed_units(d.layout, 7), d.layout)[0])
        with self.assertRaises(ValueError):
            select.select({}, trials[:-1], rounded, 5)
        with self.assertRaises(ValueError):
            select.select({}, trials, rounded[:-1], 5)
