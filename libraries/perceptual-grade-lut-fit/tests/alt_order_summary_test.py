"""Matched baselines, cross-weight comparisons and 256-only finalist selection."""
from copy import deepcopy
import json
import unittest

from color_tools.perceptual_grade_lut_fit import alt_order_summary as study, alt_orders


REF = study.REFERENCE
CODES = [REF, *(code for code in alt_orders.catalog()[:36] if code != REF)][:36]
CODES.extend("e" + code + "e" for code in CODES[:12])


def metrics(loss):
    return {"loss": loss, "mean_delta_e": loss**.5, "p95_delta_e": 1.1 * loss**.5}


def targets(codes, *, refined=False):
    data = {}
    for i in range(9):
        orders = {}
        for code in codes:
            orders[code] = {}
            for j, training in enumerate(study.WEIGHTS):
                # Different baselines in every grade and cell detect pooling or comparing to the
                # wrong training run. The reference is exactly the same scale as the candidate.
                base = {w: metrics((i + 1.)**2 * (1. + 5. * j + k)) for k, w in enumerate(study.WEIGHTS)}
                orders[code][training] = {
                    "passed": True, "start": 0, "settings": [],
                    "fit": base, "holdout": deepcopy(base),
                }
                if refined:
                    orders[code][training]["validation"] = deepcopy(base)
        data[str(i)] = {"mode": "xyz" if i < 2 else "aces", "orders": orders}
    return data


def edit(data, code, factors, *, part="holdout"):
    for t in data.values():
        for (training, score), ratio in zip(study.CELLS, factors, strict=True):
            cells = t["orders"][code][training][part]
            cells[score] = metrics(cells[score]["loss"] * ratio)


class OrderSummaryTest(unittest.TestCase):
    def test_paired_normalization_and_leaders(self):
        data = targets(CODES)
        joint, photo, uniform, safe, failed = CODES[1:6]
        edit(data, joint, [.75, .75, 1.2, .9])
        edit(data, photo, [.5, 1.3, .5, 1.4])
        edit(data, uniform, [1.3, .5, 1.4, .5])
        edit(data, safe, [.85] * 4)
        edit(data, failed, [.1] * 4)
        data["0"]["orders"][failed]["uniform"]["passed"] = False
        # The first grade counts as much as any other despite its very small reference loss.
        edit({"0": data["0"]}, joint, [.1, 1., 1., 1.], part="fit")
        report = study.summarize(data, CODES)
        self.assertEqual(report["leaders"], {"joint": joint, "photo": photo, "uniform": uniform, "minimax": safe})
        chosen = report["next"]
        self.assertEqual(len(set(chosen)), 8)
        self.assertEqual(chosen[:5], [REF, joint, photo, uniform, safe])
        self.assertGreaterEqual(len(set(chosen) & set(CODES[36:])), 2)
        self.assertNotIn(failed, chosen)
        by_id = {r["code"]: r for r in report["ranking"]}
        self.assertTrue(by_id[joint]["eligible"])
        self.assertFalse(by_id[joint]["robust"])
        self.assertTrue(by_id[safe]["robust"])
        self.assertFalse(by_id[photo]["eligible"])
        self.assertFalse(by_id[failed]["passed"])
        self.assertAlmostEqual(by_id[joint]["holdout"]["joint_change_pct"], -25.)
        self.assertAlmostEqual(by_id[joint]["holdout"]["photo"]["uniform"]["mean_change_pct"], 20.)
        self.assertAlmostEqual(by_id[joint]["fit"]["photo"]["photo"]["mean_change_pct"], -10.)
        self.assertEqual(by_id[REF]["fit"]["joint_change_pct"], 0.)
        self.assertIn("Orders for refinement", study.markdown(report))
        json.dumps(report, allow_nan=False)

    def test_independent_chart_cannot_change_order_or_leaders(self):
        codes = CODES[:8]
        data = targets(codes, refined=True)
        edit(data, codes[1], [.7] * 4)
        edit(data, codes[2], [.8] * 4)
        original = study.summarize(data, codes, refined=True)
        edit(data, codes[1], [100.] * 4, part="validation")
        edit(data, codes[2], [.01] * 4, part="validation")
        other = study.summarize(data, codes, refined=True)
        self.assertEqual(original["leaders"], other["leaders"])
        self.assertEqual(other["next"], [])
        self.assertEqual(other["ranking"][0]["code"], codes[1])
        self.assertEqual(other["ranking"][0]["validation"]["joint_change_pct"], 9900.)
        self.assertTrue(other["ranking"][0]["robust"])
        self.assertIn("Independent 512 chart", study.markdown(other))

    def test_diagnostic_backfill_and_integrity(self):
        data = targets(CODES)
        for code in CODES[4:]:
            data["2"]["orders"][code]["photo"]["passed"] = False
        report = study.summarize(data, CODES)
        self.assertEqual(len(report["next"]), 8)
        self.assertTrue(set(CODES[:4]) <= set(report["next"]))
        self.assertEqual(sum("diagnostic fill" in v for v in report["reasons"].values()), 4)
        with self.assertRaisesRegex(ValueError, "distinct"):
            study.summarize(data, [REF, *CODES[:-1]])
        data["1"]["orders"][REF]["uniform"]["holdout"]["photo"]["loss"] = 0.
        with self.assertRaisesRegex(ValueError, "Invalid holdout"):
            study.summarize(data, CODES)
        data.pop("1")
        with self.assertRaisesRegex(ValueError, "seven display"):
            study.summarize(data, CODES)

    def test_reference_and_multi_stage_failures(self):
        data = targets(CODES)
        prior = study.summarize(data, CODES)
        self.assertIn("All orders passed the numerical checks", study.markdown(prior))
        ref = data["0"]["orders"][REF]["uniform"]
        ref.update(passed=False, screens={
            "warp": {"passed": False, "tested": 66256, "failures": 6, "max_error": 5.991e-8,
                     "min_rate": 1.197e-6},
            "tone": {"passed": True, "max_error": 0.},
        })
        candidate = data["5"]["orders"][CODES[1]]["photo"]
        candidate.update(passed=False, screens={
            "output": {"passed": False, "max_error": None, "gradient_finite": False},
            "compression": {"passed": False, "max_error": 1.e-5, "tolerance": 3.e-8,
                            "chart": 150, "synthetic": 21, "failures": 2},
        })
        report = study.summarize(data, CODES)
        rows = {r["code"]: r for r in report["ranking"]}
        self.assertEqual(report["next"][0], REF)
        self.assertFalse(rows[REF]["eligible"])
        self.assertEqual(rows[REF]["failures"], [{"grade": "0", "training": "uniform", "stages": ["warp"]}])
        self.assertEqual(len(rows[CODES[1]]["failures"]), 1)
        self.assertNotIn(CODES[1], report["next"])
        text = study.markdown(report)
        self.assertIn(f"The reference `{REF}` failed numerical checks", text)
        self.assertIn("0 | uniform | warp | 6 of 66,256 failed", text)
        self.assertIn("max error 5.991e-08 (require ≤ 1e-08)", text)
        self.assertIn("5 | photo | output | max error nonfinite, nonfinite gradient", text)
        self.assertIn("compression | 2 of 171 failed, max error 1e-05 (require ≤ 3e-08)", text)
        self.assertIn("pre_placement_loss", text)
