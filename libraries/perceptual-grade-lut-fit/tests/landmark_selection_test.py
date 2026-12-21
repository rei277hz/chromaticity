"""Constrained training proposals and reuse of existing matched ablations."""
from dataclasses import replace
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import control_landmarks as model, control_landmark_select as select


class PlacementTest(unittest.TestCase):
    def test_decoding_and_rounding(self):
        for layout in model.LAYOUTS:
            count = 2 if layout == "independent" else 1
            for u in (np.zeros(2 * count), np.ones(2 * count), np.tile([.4, 0.], count),
                      np.tile(select._unit(model.PAIR), count)):
                knots = np.asarray(select._make_knots(u, layout))
                for k in knots:
                    self.assertTrue(model.valid(k[1:3]))
                    self.assertEqual(k[0], 0.)
                    self.assertEqual(k[-2], 100.)
                    self.assertEqual(k[-1], model.PEAK)
                    for pair in select.half_stop_pairs(k[1:3]):
                        self.assertTrue(model.valid(pair))
                        ev = 2. * np.log2(model.parent.nits(pair) / 203.)
                        np.testing.assert_allclose(ev, ev.round(), atol=1.e-12)
                if layout == "shared":
                    np.testing.assert_array_equal(*knots)
            np.testing.assert_allclose(knots, model.BASELINE.knots)

    def test_gradient_and_joint_selection(self):
        rows = []
        design = model.BASELINE
        scene = np.array([[.03, .2, .1], [.01, .02, .003], [.2, .33, .34], [1.2, 1.1, .02]])
        for mode in ("xyz", "aces"):
            unit = design.start(mode, model.warp.initial_points(mode)[1])
            # At exact reset all four interval rates tie for the minimum.
            # Check the two-sided derivative away from that branch boundary.
            unit[9:12] = [.68, .62, .55]
            unit[model.COLOR[0]] = [.505, .54]
            unit[model.SHADOW] = .8
            theta = model.decode(unit, design.mask(mode), design)
            warped = select._before(theta, scene)
            _, target = model.render(design.reset, scene, mode=mode, design=design)
            data = (warped, target, np.array([.4, .25, .15, .2]))
            value, (_, grad) = select._grade_grad(unit, design.knots, data, mode)
            self.assertTrue(np.isfinite(grad).all())
            self.assertGreater(value, 0.)
            rows.append((mode, unit, data, float(value)))
            delta = np.zeros((2, 5))
            delta[:, 1:3] = [[.6, -.2], [.3, .5]]

            def score(v):
                return select._grade_grad(unit, design.knots + v * delta, data, mode)[0]

            self.assertAlmostEqual(float((score(.0001) - score(-.0001)) / .0002), float((grad * delta).sum()), 5)
        for layout in model.LAYOUTS:
            study = select.learn(rows, layout, steps=4, polish=2)
            self.assertLess(min(r["ratio"] for r in study["continuous"]), 1.)
            exact, rounded = map(model.Design.read, study["winners"])
            self.assertFalse(exact.rounded)
            self.assertTrue(rounded.rounded)
            json.dumps(study, allow_nan=False)

    def test_rounds(self):
        history = {}
        studies = []
        for layout in model.LAYOUTS:
            knots = np.asarray(select._make_knots(np.array([.4, .5, .6, .5]) if layout == "independent"
                                                 else np.array([.4, .5]), layout))
            d = model.Design(layout=layout, tone_pair=tuple(knots[0, 1:3]), toning_pair=tuple(knots[1, 1:3]))
            studies.append({"layout": layout, "winners": [d.fields(), replace(d, rounded=True).fields()]})
        batches = model.INITIAL
        for phase, total in zip(select.PHASES[1:], [8, 21, 8], strict=True):
            for batch in batches:
                for design in batch:
                    self.assertNotIn(design.key, history)
                    history[design.key] = {"design": design.fields(), "ratio": 1. - len(history) * .001}
            proposal = select.propose(phase, history, 4, studies)
            batches = select.batches(proposal)
            self.assertEqual(sum(map(len, batches)), total)
            for batch in batches:
                for design in batch:
                    self.assertTrue(design.free)
                    if not design.probe:
                        self.assertLessEqual(design.count("xyz"), 62)
                        self.assertLessEqual(design.count("aces"), 69)
        self.assertEqual(len(proposal["parents"]), 4)
