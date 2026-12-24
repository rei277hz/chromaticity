"""Every model keeps its photo-selected design while training objectives vary."""
from copy import deepcopy
import json
import unittest

from color_tools.perceptual_grade_lut_fit import alt_final_summary as study


REF = study.REFERENCE
DESIGNS = {
    REF: {"label": "Reference", "order": REF, "controls": {"xyz": 62, "aces": 69}},
    "F2": {"label": "Alternative A | Same order", "order": REF, "controls": {"xyz": 62, "aces": 66}},
    "F3": {"label": "Alternative B", "order": REF, "controls": {"xyz": 55, "aces": 58}},
    "F4": {"label": "Later Exposure", "order": "XTBNAE", "controls": {"xyz": 62, "aces": 69}},
}


def targets():
    data = {}
    for i in range(9):
        orders = {}
        for code in DESIGNS:
            orders[code] = {}
            for j, training in enumerate(("photo", "uniform")):
                row = {"passed": True, "screens": {}, "start": 2, "settings": {}}
                for part in ("fit", "holdout", "validation"):
                    row[part] = {}
                    for k, score in enumerate(("photo", "uniform")):
                        # Different bases detect pooling or mismatched training objectives.
                        loss = (i + 1.)**2 * (1. + 4. * j + k)
                        row[part][score] = {"loss": loss, "mean_delta_e": loss**.5, "p95_delta_e": 1.2 * loss**.5}
                orders[code][training] = row
        data[f"grade-{i}"] = {"mode": "xyz" if i < 2 else "aces", "validation_retained": 100,
                             "orders": orders}
    return data


class FinalSummaryTest(unittest.TestCase):
    def test_matched_baselines_and_holdout_guards(self):
        data = targets()
        for t in data.values():
            f2 = t["orders"]["F2"]
            f2["photo"]["holdout"]["photo"]["loss"] *= .6
            f2["uniform"]["holdout"]["uniform"]["loss"] *= .8
            f2["uniform"]["holdout"]["photo"]["loss"] *= 1.4
            for weight in ("photo", "uniform"):
                t["orders"]["F3"][weight]["holdout"][weight]["loss"] *= .9
        data["grade-0"]["orders"]["F4"]["photo"]["holdout"]["photo"]["loss"] *= 1.09
        data["grade-1"]["orders"]["F3"]["uniform"]["validation"]["uniform"]["loss"] *= 2.
        original = deepcopy(data)
        result = study.summarize(data, DESIGNS)
        self.assertEqual(data, original)
        self.assertEqual((result["starts"], result["max_iterations"]), (32, 750))
        self.assertEqual([r["code"] for r in result["ranking"]], ["F2", "F3", REF, "F4"])
        f2, f3, _, f4 = result["ranking"]
        self.assertTrue(f2["eligible"])
        self.assertFalse(f2["robust"])
        self.assertTrue(f3["robust"])
        self.assertFalse(f4["eligible"])
        self.assertFalse(f3["validation"]["within_limit"]["diagonal"])
        self.assertAlmostEqual(f2["holdout"]["joint_change_pct"], -30.)
        self.assertAlmostEqual(f2["holdout"]["worst_grade_pct"], 40.)
        self.assertAlmostEqual(f4["holdout"]["joint_change_pct"], .5)
        self.assertEqual(result["alternatives"], {
            "total": 3, "passed": 3, "eligible": 2, "robust": 1,
            "holdout": {"diagonal": 2, "all_four": 1}, "validation": {"diagonal": 2, "all_four": 2}})
        text = study.markdown(result)
        self.assertIn("Alternative A \\| Same order", text)
        self.assertIn("grade-0 +9.00%", text)
        self.assertIn("grade-1 +100.00%", text)
        self.assertIn("2/3 pass those checks and the diagonal", text)
        self.assertIn("Independent 512 chart", text)
        json.dumps(result, allow_nan=False)

    def test_frozen_ranking_and_failed_reference(self):
        data = targets()
        data["grade-2"]["orders"][REF]["uniform"].update(
            passed=False, screens={"warp": {"passed": False, "max_error": 3.e-6}})
        before = study.summarize(data, DESIGNS)
        data["grade-0"]["orders"]["F2"]["uniform"]["validation"]["uniform"]["loss"] *= 50.
        data["grade-7"]["orders"]["F3"]["photo"]["fit"]["photo"]["loss"] *= .01
        after = study.summarize(data, DESIGNS)
        for result in (before, after):
            self.assertEqual([r["code"] for r in result["ranking"]], list(DESIGNS))
            self.assertFalse(result["ranking"][0]["passed"])
            self.assertFalse(result["ranking"][0]["eligible"])
            self.assertTrue(result["ranking"][1]["robust"])
            self.assertIn("failed numerical checks", study.markdown(result))
            self.assertIn("grade-2 | uniform | warp", study.markdown(result))
        self.assertNotEqual(before["alternatives"]["validation"], after["alternatives"]["validation"])

    def test_reject_stale_design_or_grade(self):
        data = targets()
        with self.assertRaisesRegex(ValueError, "numbered"):
            study.summarize(data, dict(reversed(list(DESIGNS.items()))))
        data["grade-1"]["orders"].pop("F2")
        with self.assertRaisesRegex(ValueError, "seven display"):
            study.summarize(data, DESIGNS)
