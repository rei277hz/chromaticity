"""Shared placement on supported training pixels, including transition rounding."""
from dataclasses import replace
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_protection as study, control_protection_select as select,
)


class ProtectionSelectionTest(unittest.TestCase):
    def test_screening_budget(self):
        self.assertEqual(study.FULL_FIT, {"solver": "scaled", "max_iterations": 250})
        matched = dict(study.FULL_FIT, iterations=250, design=study.BASELINE.key, start=0)
        select.trials.check_fit(matched, study.FULL_FIT)
        select.trials.check_fit(dict(matched, iterations=37), study.FULL_FIT)
        for change in ({"solver": "reference"}, {"max_iterations": 1500}, {"iterations": 251}):
            with self.assertRaisesRegex(ValueError, "solver or iteration budget"):
                select.trials.check_fit(dict(matched, **change), study.FULL_FIT)

    def test_seeds(self):
        units = select.seeds()
        self.assertEqual(units.shape, (32, 6))
        self.assertEqual(len(np.unique(units, axis=0)), 32)
        for u in units:
            d = select.continuous("gentle", u)
            np.testing.assert_allclose(select.unit(d), u, atol=1.e-12)
            self.assertTrue(all(np.all(np.diff(k) >= model.GAP - 1.e-9) for k in d.landmarks.knots))
        self.assertEqual(max(select.SWEEP), 100.)
        self.assertEqual(min(select.SWEEP), 1.)
        for u in (units[1], units[12], units[26], units[7]):
            for d in select.neighbors(select.continuous("gentle", u)):
                self.assertTrue(d.transition == 1. or d.transition % 5. == 0.)
                self.assertLessEqual(d.transition, 100.)
                for grid in (d.tone, d.toning):
                    ticks = 2. * np.log2(select.parent.nits(grid) / 203.)
                    np.testing.assert_allclose(ticks, ticks.round(), atol=1.e-9)

    def test_training(self):
        scene = np.array([[.03, .2, .1], [.01, .07, .25], [.03, .01, .04], [0., 0., 0.]])
        rows = []
        for mode in ("xyz", "aces"):
            d = study.Design("gaussian")
            z = d.origin.copy()
            z[model.SHADOW] = .7
            z[model.MIDDLE_AB] = [.51, .48]
            theta = study.decode(z, d.mask(mode), d)
            warped = select._warped(theta, scene, d)
            _, target = study.render(d.reset, scene, mode=mode, design=d)
            rows.append((mode, z, (warped, target, np.ones(len(scene))), 1.))
        record = select.fit(rows, d.curve, 0, steps=4)
        expected = sum(len(select.placement._downstream(row[0], d.landmarks)) - 1 for row in rows)
        self.assertEqual(len(record["point"]), 6 + expected)
        self.assertGreater(record["iterations"], 0)
        self.assertAlmostEqual(np.mean(record["grades"]), record["ratio"])
        half = next(select.neighbors(study.Design.read(record["design"])))
        polished = select.polish(rows, record, [half], steps=2)[0]
        self.assertEqual(polished["design"], half.fields())
        self.assertAlmostEqual(np.mean(polished["grades"]), polished["ratio"])
        json.dumps([record, polished], allow_nan=False)
        u = select.seeds()[11]
        du = np.arange(1, 7) * 1.e-6
        a, b = (select.make_knots(u + sign * du, "toning3") for sign in (1., -1.))
        for x, y, jac in zip(a, b, select.knots_jac(u, "toning3"), strict=True):
            np.testing.assert_allclose((x - y) * .5, jac @ du, atol=1.e-10)

    def test_select(self):
        exact, neighbors, profiles = [], [], []
        for curve in study.CURVES:
            d = replace(study.Design(curve, 62.), grid="continuous", tone=tuple(model.neutral([.76, 35.])))
            exact.extend(dict(seed=i, ratio=1., grades=[.95, 1.05], design=d.fields()) for i in range(32))
            records = [dict(ratio=i + 1., grades=[.95, 1.05], design=c.fields())
                       for i, c in enumerate(select.neighbors(d))]
            neighbors.extend(records)
            for choice in select.sweep_candidates(records[0]):
                grades = [.92, 1.01] if choice.transition == 90. else [.88, 1.03]
                profiles.append(dict(ratio=np.mean(grades), grades=grades, design=choice.fields()))
        result = select.select({}, exact, neighbors, profiles)
        self.assertEqual(len(result["batches"]), 30)
        designs = [d for batch in select.batches(result) for d in batch]
        self.assertEqual(len(set(designs)), len(designs))
        self.assertEqual(len({d.key for d in designs}), len(designs))
        self.assertLess(len(designs), 30)
        for curve, row in result["studies"].items():
            self.assertTrue(row["choices"][-1].endswith("j90_0"))
        with self.assertRaises(ValueError):
            select.select({}, exact, neighbors, profiles[:-1])
        with self.assertRaises(ValueError):
            select.select({}, exact[:-1], neighbors, profiles)
