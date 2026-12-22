"""Matched placement, frozen-layout replay and eligibility-independent screening."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_order_place as placement, control_appearance as appearance
from color_tools.perceptual_grade_lut_fit import full, warp_model as model, warp_replay, warp_select


class WarpReplayTest(unittest.TestCase):
    def test_regional_contributions(self):
        source = SimpleNamespace(regions=("A", "B", "C"), region=np.array([1, 1, 0, 2]))
        error = np.array([[2., 0., 0.], [1., 0., 0.], [0., 3., 4.], [99., 0., 0.]])
        keep = np.array([True, True, True, False])
        uniform = warp_replay.region_stats(source, error, keep, keep)
        self.assertEqual(uniform["C"], {"mass": 0., "pixels": 0, "contribution": 0.})
        self.assertAlmostEqual(uniform["B"]["contribution"], 5. / 3.)
        self.assertAlmostEqual(sum(r["contribution"] for r in uniform.values()), 10.)
        photo = warp_replay.region_stats(source, error, keep, np.array([1., 0., 3., 20.]))
        self.assertEqual(photo["B"], {"mass": .25, "pixels": 2, "contribution": 1.})
        self.assertEqual(photo["A"]["contribution"], 18.75)

    def test_selection_diversity(self):
        rows, costs = [], {}
        for family in model.FAMILIES:
            scores = {}
            for i in range(192):
                key = model.Design(family, i).key
                scores[key] = {"photo": [1. + i, 2.], "uniform": [2., 3.]}
                costs[key] = {path: {"cpu": 300 - i, "gpu": i + 1, "operations": i}
                              for path in ("open", "inverse", "display")}
            for g in range(9):
                rows.append({"grade": str(g), "chart": "a", "family": family, "scores": scores,
                             "mode": "xyz" if g < 2 else "aces"})
        result = warp_select.select(rows, costs)
        summary = warp_select.comparisons(result, costs)
        self.assertIn("| Exposure smooth | +1.04", summary)
        self.assertIn("0 / 240 | +48 | -48 | +48", summary)
        self.assertIn("0 / 480 | +24 | -24 | +24", summary)
        self.assertIn("0 / 40 | +1 | -1 | +1", summary)
        retained = [model.Design.read(f) for f in result["next"]]
        self.assertEqual(len(set(retained)), 67)
        self.assertEqual([d.key for d in retained[:7]], list(model.CONTROLS))
        for family in model.FAMILIES:
            trials = [d for d in retained if d.family == family and d.index]
            self.assertEqual(len(trials), 12)
            self.assertEqual({d.choice[0] for d in trials}, set(range(4)))
            self.assertIn(191, {d.index for d in trials})
            self.assertIn("multiply", {d.fields()["warp"]["trim"] for d in trials})
        with self.assertRaises(ValueError):
            warp_select.select(rows[:-1], costs)
        with self.assertRaises(ValueError):
            warp_select.select([{**rows[0], "mode": "aces"}, *rows[1:]], costs)
        rows[0]["scores"]["split"]["photo"].pop()
        with self.assertRaises(ValueError):
            warp_select.select(rows, costs)

    def test_shared_placement(self):
        for family in ("split", "hybrid-together"):
            d = model.Design(family, 191)
            mode = "xyz"
            seed = placement._seed(d.order, d.locations, pivot=d.f9)
            layout = "pivot" if d.f9 else "toning3"
            np.testing.assert_allclose(placement._locations(seed, layout), d.locations, atol=1.e-11)
            change = seed.copy()
            change[10] = .025
            change[0] += .05
            goal = replace(d, locations=tuple(placement._locations(change, layout)))
            unit = d.origin.copy()
            unit[appearance.CONTRAST] = .6
            unit[appearance.STRENGTH] = .15
            unit[appearance.FIXED.landmarks.colors] = np.linspace(.45, .55, 10).reshape(5, 2)
            unit[full.WARP.start:full.WARP.stop - 1:5] = np.linspace(.25, .75, 6)
            scene = np.geomspace(.0005, 2., 31)[:, None] * np.array([1., .32, .13])

            def predict(z, design):
                theta = model.decode(z, design.mask(mode), design)
                return np.asarray(model.render(theta, scene, mode=mode, design=design)[1])

            target = predict(unit, goal)
            loss = np.mean(np.sum((predict(unit, d) - target)**2, axis=1))
            rows = [(mode, unit, (scene, target, np.ones(len(scene))), loss)]
            result = placement.place(d.order, rows, steps=3, design=d, backend=model, pivot=d.f9)
            self.assertIsNone(result["fallback"])
            self.assertLess(result["ratio"], 1.)
            after = replace(d, locations=tuple(result["locations"]))
            z = np.asarray(result["units"][0])
            np.testing.assert_array_equal(z[full.WARP], unit[full.WARP])
            final = np.mean(np.sum((predict(z, after) - target)**2, axis=1))
            self.assertAlmostEqual(result["ratio"], final / loss, places=6)
            # The short screen dispatches laws inside one compiled derivative.
            theta = model.decode(z, after.mask(mode), after)
            dynamic = jax.jit(lambda x, k: model.predict(theta, x, mode=mode, design=after, choice=k)[1])
            np.testing.assert_allclose(dynamic(scene, np.asarray(after.choice, np.int32)), predict(z, after), atol=1.e-9)
