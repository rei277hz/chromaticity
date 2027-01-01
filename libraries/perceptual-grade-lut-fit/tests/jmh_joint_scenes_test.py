"""Both sides and sizes must start from the same original grade."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_joint_scenes as scenes, jmh_shadow as sh


class SceneTests(unittest.TestCase):
    def test_balance_and_physical_steps(self):
        pair = ["secant-0.875-0-pin", "bounded-0-0.25-pin"]
        decision = dict(format="jmh-joint-002", settings=scenes.looks(), models={k: {"failures": []} for k in pair},
                        finalists=dict(toe=pair, brightness=pair))
        rows = list(scenes.schedule(decision, 9))
        self.assertEqual(len({r["id"] for r in rows}), 44)
        d = sh.design("current")
        for row in rows:
            _, point = scenes.looks()[row["look"]]
            edits = dict(scenes.parameters(row, point))
            self.assertEqual(set(edits), {"original", "left1", "left2", "right1", "right2"})
            np.testing.assert_array_equal(edits["original"], sh.parameters(d, point))
            before = sh.curve(d, edits["original"])
            sign = scenes.blind.orientation(row["control"], row["direction"])
            for side in ("left", "right"):
                for i in (1, 2):
                    curve = sh.curve(d, edits[side + str(i)])
                    self.assertAlmostEqual(float(np.log2(before[0][1] / curve[0][1])), sign * i * .25, places=10)
                    np.testing.assert_allclose(curve[3][2:], before[3][2:], atol=1.e-11)
        decision["models"][pair[1]]["failures"] = ["blocked"]
        with self.assertRaises(ValueError):
            list(scenes.schedule(decision, 9))

    def test_weak_and_reversed_are_counted_separately(self):
        def effect(a, b):
            return dict(intended=a, opposite=b, visible=a > b)
        row = dict(control="toe", left="a", right="b",
                   effect=dict(left1=effect(0, 0), left2=effect(0, .3), right1=effect(.1, 0), right2=effect(.4, 0)))
        result = scenes.summary([row])
        self.assertEqual(result["a"]["toe"], dict(total=2, visible=0, reversed=1, weak=1))
        self.assertEqual(result["b"]["toe"], dict(total=2, visible=2, reversed=0, weak=0))
