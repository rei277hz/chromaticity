"""Fair model, view and landmark comparisons under matched photographic and uniform replay."""
from unittest import TestCase
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_opendrt_report as report


def study(layout):
    audit = dict(grade_endpoints=0, grade_blocked=0, grade_near=1, roundtrip_failures=0, failures=[])
    rows = []
    for i, grade in enumerate([*report.GRADES, *(f"print{i}" for i in range(7))]):
        mode = "xyz" if i < 2 else "aces"
        scale = i + 1.
        old = layout == "aces" or mode == "xyz"
        a02 = dict.fromkeys(report.COLUMNS, scale * (1. if old else .8))
        b26 = dict.fromkeys(report.COLUMNS, scale * (2. if old else 1.))
        if layout == "retrained":
            b26["holdout"] = scale * (.5 if i % 2 == 0 else 1.5)
            b26["validation"] = scale * .5
        trials = [dict(iterations=i) for i in (100, 200, 200, 200)]
        row = dict(grade=grade, mode=mode, a02=a02, inputs=dict(train=grade), trials=trials,
                   validation_inputs=dict(test=grade), normalizer=1., **b26)
        if not old:
            def host(data):
                return {k: dict(mse=x * 1.0001, relative_error=.0001) for k, x in data.items()}
            row.update(host=host(b26), a02_host=host(a02), a02_settings=dict(normalizer=1., trials=trials))
        rows.append(row)
    density = dict(status="endpoint", scope="output", room=[1., 0.])
    outputs = [dict(travel={"compression_density": density}) for _ in range(4)]
    result = dict(skipped=False, baseline=report.BASELINE, budget=report.BUDGET, grades=rows,
                  open_audit=audit, display_audit=dict(audit, output_endpoints=4, output_near=2, grades=outputs),
                  design=dict(law="precision", positions=[int(layout == "retrained")]),
                  placement=dict(blocked=None, next=[dict(seed=2, curvature=[8., 10., 12., 9.])]))
    if layout != "aces":
        result.update(layout=layout, view=report.VIEW)
    if layout == "retrained":
        result["placement"]["view"] = report.VIEW
    return result


class OpenDRTReportTests(TestCase):
    def setUp(self):
        self.aces, self.fixed, self.retrained = map(study, ("aces", "fixed", "retrained"))

    def compare(self):
        return report.compare(self.aces, self.fixed, self.retrained)

    def test_change_means_compare_each_grade_then_average(self):
        self.fixed["grades"].reverse()
        result = self.compare()
        self.assertAlmostEqual(result["max_host_error"], .0001)
        comparisons = result["comparisons"]
        self.assertAlmostEqual(comparisons["a02_open_vs_a02_aces"]["groups"]["display"]["mean"]["holdout"], -20.)
        self.assertEqual(comparisons["fixed_vs_b26_aces"]["groups"]["xyz"]["wins"]["holdout"], 0)
        self.assertAlmostEqual(comparisons["fixed_vs_a02_open"]["groups"]["display"]["mean"]["validation"], 25.)
        groups = comparisons["retrained_vs_fixed"]["groups"]
        self.assertAlmostEqual(groups["display"]["mean"]["holdout"], -50. / 7.)
        self.assertEqual(groups["display"]["both"], 4)
        self.assertEqual(groups["all"]["wins"]["validation"], 9)
        self.assertEqual(groups["display"]["wins"]["uniform_validation"], 0)
        summary = "\n".join(report.summary(result))
        self.assertIn("B26 retrained vs B26 fixed | -7.14% | 4/7 | -50.00% | 7/7 | 4/7", summary)
        self.assertIn("OpenDRT fixed | Display | 0 | 0 | 0 | 1 | 4 | 2", summary)
        self.assertIn("OpenDRT fixed · Density maximum × 4", summary)
        self.assertIn("B26 retrained | 21/28 | 2 | 12.000", summary)
        self.assertIn("print0 | -20.00% / -20.00% | -50.00% / -50.00% | -75.00% / -75.00%", summary)

    def test_reject_unmatched_inputs_views_fits_and_host_scores(self):
        row = self.retrained["grades"][2]
        for item, changes in [(self.fixed, dict(view="aces")), (self.fixed, dict(design={})),
                              (self.retrained, dict(budget=[2, 100])), (row, dict(validation_inputs={})),
                              (row, dict(normalizer=2.)), (row["a02_settings"], dict(start=2)),
                              (row["host"]["holdout"], dict(mse=1.)),
                              (row["a02_host"]["uniform_validation"], dict(relative_error=.01)),
                              (self.fixed["grades"][0], dict(fit=3.))]:
            with self.subTest(changes=changes), patch.dict(item, changes), self.assertRaises(ValueError):
                self.compare()

    def test_infeasible_placement_preserves_fixed_comparison(self):
        self.retrained["skipped"] = True
        with self.assertRaises(ValueError):
            self.compare()
        self.retrained["placement"].update(blocked={"curvature": "No feasible start"}, next=[])
        result = self.compare()
        self.assertIn("fixed_vs_a02_open", result["comparisons"])
        self.assertNotIn("retrained_vs_fixed", result["comparisons"])
        self.assertIn("No feasible start", "\n".join(report.summary(result)))
