"""B01 jointly places continuous constants and freezes training winners before replay."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest import TestCase, mock

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_highlights, b01_fit, b01_loss, b01_model, b01_place, f9_layout, f9_model, f9_place, warp_fit,
)


def predict(design, unit, scene):
    theta = b01_model.decode(unit, design.mask("xyz"), design)
    return np.asarray(b01_model.render(theta, scene, mode="xyz", design=design)[1])


class FitTests(TestCase):
    def test_layout_and_reset(self):
        code, fixed = b01_fit.design_for(None)
        self.assertEqual(code, "B01-Fixed")
        self.assertEqual(fixed.locations, a02_highlights.A02_1000.locations)
        self.assertEqual(fixed.ties, ())
        self.assertEqual(f9_layout.independent(fixed), (0, 1, 2, 3, 4, 5, 6, 7, 8, 10))
        for seed in range(8):
            design = f9_layout.seed(fixed, seed)
            self.assertTrue(f9_layout.Domain(design).valid(np.array([*design.locations, *design.shapes])))
            self.assertAlmostEqual(f9_model.maximum(design), design.locations[6] * (1. - np.sqrt(.1)))
            if seed:
                self.assertNotEqual(design.locations[1], design.locations[4])
                self.assertNotEqual(design.locations[1], design.locations[6])
                self.assertNotEqual(design.locations[7], design.locations[8])
            theta = b01_model.decode(design.origin, design.mask("xyz"), design)
            np.testing.assert_allclose(theta[9:12], design.reset[9:12], rtol=1.e-12)

    def test_joint_step_replays_at_frozen_positions(self):
        initial = f9_layout.seed(b01_model.FIXED, 2)
        scene = np.geomspace(.0001, 5., 96)[:, None] * np.array([.28, .62, .39])
        z = initial.origin.copy()
        z[9:12] = [.65, .5, .4]
        target = predict(f9_layout.seed(initial, 4), z, scene)
        err = np.sum((predict(initial, z, scene) - target)**2, axis=1)
        rows = [("xyz", z, (scene, target, w), np.average(err, weights=w))
                for w in (np.ones(len(scene)), np.geomspace(.01, 1., len(scene)))]
        design, info = f9_place.joint(rows, initial, 4, loss_fn=b01_loss.loss,
                                       curvature_fn=b01_loss.curvature)
        self.assertLess(info["ratio"], 1.)
        self.assertNotEqual(design.locations, initial.locations)
        for row, unit, ratio in zip(rows, info["units"], info["ratios"], strict=True):
            loss = np.sum((predict(design, np.asarray(unit), scene) - target)**2, axis=1)
            self.assertAlmostEqual(np.average(loss, weights=row[2][2]) / row[3], ratio, places=7)
        jobs = warp_fit.fit(design, {"photo": rows[0][2]}, "xyz", 1, 8, 3,
                            model=b01_model.backend(design), kernels=b01_loss)
        self.assertEqual(len(jobs["photo"]["starts"]), 8)
        self.assertTrue(np.isfinite(jobs["photo"]["loss"]))

    def test_best_two_seed_ranking_expansion_and_unrounded_export(self):
        rows = [("xyz", b01_model.FIXED.origin, None, 1.)]
        endpoint = 58.38229072889695
        calls = []

        def solve(points, design, steps, *, expanded, **kwargs):
            calls.append((steps, expanded))
            if steps == 350:
                ratio = abs(len(calls) - 5) + 1.
            else:
                ratio = .71 if expanded else .72
                values = list(design.locations)
                values[6] = endpoint if expanded else 80.
                design = replace(design, locations=values)
            return design, dict(scales=[], units=[points[0][1]], ratio=ratio,
                                boundaries=f9_layout.boundaries(design, expanded=expanded))

        with mock.patch.object(f9_place, "joint", solve):
            seeds = [b01_place.search(rows, i, 1, []) for i in range(8)]
            refinements = [b01_place.search(rows, i, 1, seeds) for i in range(2)]
        self.assertEqual([j["seed"] for j in refinements], [4, 3])
        self.assertEqual(calls, [(350, False)] * 8 + [(2400, False), (2400, True)] * 2)
        selected = json.loads(json.dumps(b01_place.select(seeds + refinements), allow_nan=False))
        code, design = b01_fit.design_for(selected)
        self.assertEqual(code, "B01-Continuous")
        self.assertEqual(design.locations[6], endpoint)
        self.assertEqual(selected["winner"]["seed"], 3)
        self.assertEqual(selected["winner"]["phase"], "expand")
        stale = deepcopy(selected)
        stale["winner"]["locations"][0] += .1
        self.assertRaises(ValueError, b01_fit.design_for, stale)
        self.assertRaises(ValueError, b01_place.select, seeds + refinements[:1])
