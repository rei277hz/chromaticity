"""Matched placement and fixed-grid replay on synthetic open colors."""
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_layout as layout, f9_model as model, f9_place as place, full


def predict(design, unit, scene):
    theta = model.decode(unit, design.mask("xyz"), design)
    return np.asarray(model.render(theta, scene, mode="xyz", design=design)[1])


class PlaceTest(unittest.TestCase):
    def test_minimum_gap_faces(self):
        d = model.BASELINE
        rows = np.tile(d.origin, (3, 1))
        rows[0, place.hue.study.ROTATIONS[1:]] = 0.
        rows[1, place.hue.study.ROTATIONS[1:]] = 1.
        rows[2, place.hue.study.ROTATIONS] = [.99, .3, 0., .9, 1., .02]
        for unit in np.asarray(place._restore(rows)):
            self.assertTrue(d.certified(d.warp_values(unit)))

    def test_joint_fit_and_replay(self):
        start = layout.seed(model.Design(ties=("midtones", "fade-tone")), 1, continuous_shapes=True)
        aim = layout.seed(start, 3, continuous_shapes=True)
        scene = np.geomspace(.0003, 2., 64)[:, None] * np.array([.13, 1., .44])
        rows = []
        for mass in (np.ones(len(scene)), np.geomspace(.01, 1., len(scene))):
            z = start.origin.copy()
            changed = z.copy()
            changed[0] += .035
            changed[full.WARP.start:full.WARP.stop - 1:5] = np.linspace(.15, .6, 6)
            target = predict(aim, changed, scene)
            error = np.sum((predict(start, z, scene) - target)**2, axis=1)
            rows.append(("xyz", z, (scene, target, mass), np.average(error, weights=mass)))
        design, record = place.joint(rows, start, 5, workers=2, continuous_shapes=True)
        json.dumps(record, allow_nan=False)
        self.assertLess(record["ratio"], 1.)
        self.assertNotEqual(design.locations, start.locations)
        self.assertEqual(design.locations[1], design.locations[4])
        self.assertEqual(design.locations[1], design.locations[6])
        self.assertAlmostEqual(record["ratio"], np.mean(record["ratios"]))
        for row, unit, ratio in zip(rows, record["units"], record["ratios"], strict=True):
            unit = np.asarray(unit)
            _, initial, (pixels, target, mass), ref = row
            self.assertFalse(np.allclose(unit[:9], initial[:9]))
            self.assertFalse(np.allclose(unit[full.WARP], initial[full.WARP]))
            self.assertTrue(design.certified(design.warp_values(unit)))
            err = np.sum((predict(design, unit, pixels) - target)**2, axis=1)
            self.assertAlmostEqual(ratio, np.average(err, weights=mass) / ref, places=7)
        frozen = layout.snap(design)
        sampled = place.sample_rows(rows, count=32)
        self.assertEqual(sampled[0][2][0].shape, (32, 3))
        self.assertAlmostEqual(sampled[1][2][2].sum(), 1.)
        frozen_result, fit = place.joint(sampled, frozen, 2, fixed=True)
        self.assertEqual(frozen_result, frozen)
        again = place.joint(sampled, frozen, 2, fixed=True, scales=fit["scales"])[1]
        self.assertEqual(fit["ratio"], again["ratio"])
        self.assertLess(fit["ratio"], place.joint(sampled, frozen, 0, fixed=True)[1]["ratio"])

    def test_bad_inputs(self):
        d = model.BASELINE
        scene = np.ones((2, 3))
        with self.assertRaises(ValueError):
            place.joint([], d, 1)
        with self.assertRaises(ValueError):
            place.joint([("xyz", d.origin, (scene, scene, np.zeros(2)), 1.)], d, 1)
        with self.assertRaises(ValueError):
            place.joint([("xyz", d.origin, (scene, scene, np.ones(2)), 0.)], d, 1)
        with self.assertRaises(ValueError):
            place.joint([("xyz", d.origin, (scene, scene, np.ones(2)), 1.)], d, 1, scales=[1.])

