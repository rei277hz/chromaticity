"""Check the 256 gate, preference order and independent B26 export decision."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_round_report as report


def trial(mean, *, worst=3., hits=0, fine=0, special=0, issues=()):
    row = dict(audit=dict(failures=list(issues), output_endpoints=hits),
               selection=dict(fine=list(range(fine)), special=list(range(special))),
               against={report.CONTINUOUS: dict(holdout=mean, worst=worst),
                        report.BASELINE: dict(holdout=100., worst=100.)})
    row["failures"] = report.failures(row)
    return row


def host(mode, scores):
    if mode == "xyz":
        return {}
    return {k: dict(mse=v, relative_error=0.) for k, v in scores.items()}


def replay(d, model, inputs, score):
    rows, checks = [], []
    for info in inputs:
        mode, name = info["mode"], info["grade"]
        controls = dict(grade=dict(exposure=.2), output=None if mode == "xyz" else dict(strength=0.))
        stats = dict.fromkeys(report.TRAIN, score)
        trials = [dict(start=i, objective=score + i, holdout=score * (1. + .05 * i), iterations=500,
                       stop="iteration limit") for i in range(4)]
        rows.append(dict(grade=name, mode=mode, normalizer=1., unit=[.5], controls=controls, start=0,
                         trials=trials, host=host(mode, stats), **stats))
        travel = dict(exposure=dict(scope="grade", status="interior", value=.2))
        if mode == "aces":
            travel["strength"] = dict(scope="output", status="default", value=0., room=[0., 1.])
        checks.append(dict(grade=name, mode=mode, travel=travel, grade_controls=controls["grade"],
                           output=controls["output"], roundtrip=dict(failures=0)))
    row = dict(view=report.VIEW, model=model, label="test", inputs=inputs, design=d.fields(), grades=rows,
               code=report.prior.A02_CODE if model == "a02" else d.key, budget=report.BUDGET)
    if model != "a02":
        row["audit"] = dict(failures=[], grades=checks, grade_endpoints=0, grade_near=0, grade_blocked=0,
                            output_endpoints=0, output_near=0, output_blocked=0, roundtrip_failures=0,
                            regional=dict(peak_curvature=12.))
    return row


def validation(row, score):
    grades = {}
    for info in row["inputs"]:
        stats = dict.fromkeys(report.TEST, score)
        item = dict(inputs=dict(info, chart_sha256="512"), validation_host=host(info["mode"], stats), **stats)
        if row["model"] != "a02":
            item["roundtrip"] = dict(failures=0, max_ratio=.1)
        grades[info["grade"]] = item
    return dict(view=report.VIEW, design=row["design"], grades=grades)


class RoundReportTests(unittest.TestCase):
    def setUp(self):
        place = report.place
        names = [*place.GRADES, *(f"display{i}" for i in range(7))]
        inputs = [dict(grade=name, mode="xyz" if name in place.GRADES else "aces", chart_sha256="256",
                       photo_count=100, recipe="photo", objective="photo", weights_sha256="w", corpus_sha256="c")
                  for name in names]
        d = place.b26_model.design_from(place.b25_model.design(), "precision")
        seeds = [dict(seed=i, steps=place.ROUND_STEPS, inputs=inputs, variant="precision", expanded=[],
                      design=d.fields(), view=report.VIEW, objective=1. + i,
                      placement=dict(iterations=300, converged=False, stop="limit")) for i in range(place.STARTS)]
        self.placement = dict(seeds=seeds, next=seeds[:1], view=report.VIEW, variant="precision",
                              blocked=None, inputs=inputs)
        self.shortlist = dict(inputs=inputs, view=report.VIEW, expanded=[], continuous=d.fields(), next=[])
        self.rows = [replay(report.prior.A02_1000, "a02", inputs, .5), replay(d, "continuous", inputs, 1.)]
        for n in (1, 2):
            v = place.Domain(d).base
            v[6] += n
            other = report.layout.updated(d, v)
            point = report.prior.coordinates(other)
            sides = dict(lower=dict(legal=True, ratio=1.1), upper=dict(legal=False, ratio=None))
            self.shortlist["next"].append(dict(design=other.fields(), v=v.tolist(), legal=True, grid=point,
                                               label="test", ratio=1., neighbors=dict.fromkeys(point, sides),
                                               fine=[], special=[]))
            self.rows.append(replay(other, "rounded", inputs, 1. + n * .005))
        self.validation = [validation(row, score) for row, score in zip(self.rows, (1., 1., 5., .1), strict=True)]

    def decide(self):
        return report.decide(self.shortlist, self.placement, self.rows + [dict(unused=True)], "B26")

    def test_gates_and_tie_order(self):
        self.assertFalse(trial(2., worst=10.)["failures"])
        self.assertTrue(trial(2.001)["failures"])
        self.assertTrue(trial(1., worst=10.001)["failures"])
        bad = dict(blocked=trial(-5., issues=["blocked"]), high=trial(4.), closest=trial(2.01))
        self.assertEqual(report.rank(bad), dict(selected=None, ranking=["closest", "high", "blocked"]))
        pool = dict(**bad, fastest=trial(0., hits=1), fine=trial(.3, fine=2), simple=trial(.5, fine=1),
                    special=trial(1., fine=1, special=1), outside=trial(1.001), a=trial(1., fine=1, special=1))
        self.assertEqual(report.rank(pool)["selected"], "a")

    def test_per_grade_weights_and_matched_omission(self):
        ref, row = deepcopy(self.rows[1]), deepcopy(self.rows[1])
        row["grades"][0]["holdout"] = 1.2
        ref["grades"][-1]["holdout"] = 100.
        row["grades"][-1]["holdout"] = 90.
        m = report.compare(row, ref, report.TRAIN)
        self.assertAlmostEqual(m["holdout"], 10. / 9.)
        self.assertAlmostEqual(m["groups"]["xyz"]["mean"]["holdout"], 10.)
        self.assertAlmostEqual(m["groups"]["display"]["mean"]["holdout"], -10. / 7.)
        self.assertEqual(m["worst_grade"], report.place.GRADES[0])
        omitted = self.decide()["continuous"]["omit_start"]
        self.assertAlmostEqual(omitted[0]["mean"], 5.)
        self.assertEqual([r["selected"] for r in omitted], [9, 0, 0, 0])
        self.assertEqual(omitted[1]["at_limit"], 9)
        self.assertEqual(omitted[1]["mean"], 0.)

    def test_only_rounded_controls_can_fail_selection(self):
        audit = self.rows[1]["audit"]
        audit["grades"][0]["travel"]["exposure"]["status"] = "blocked"
        audit.update(grade_blocked=1, failures=["blocked"])
        self.assertEqual(self.decide()["selected"], "B26-000")
        output = self.rows[2]["audit"]
        output["grades"][-1]["travel"]["strength"]["status"] = "endpoint"
        output["output_endpoints"] = 1
        self.assertEqual(self.decide()["selected"], "B26-001")
        output["output_endpoints"] = 0
        with self.assertRaisesRegex(ValueError, "counts"):
            self.decide()
        output["output_endpoints"] = 1
        audit["failures"] = []
        with self.assertRaisesRegex(ValueError, "audit"):
            self.decide()

    def test_mismatches_rejected(self):
        for changes in (dict(view="aces"), dict(budget=(4, 200)), dict(inputs=[]), dict(model="continuous")):
            with patch.dict(self.rows[-1], changes), self.assertRaises(ValueError):
                self.decide()
        with patch.dict(self.placement["seeds"][-1], steps=100), self.assertRaises(ValueError):
            self.decide()
        with patch.dict(self.rows[-1]["grades"][-1]["host"]["holdout"], mse=1.5), self.assertRaises(ValueError):
            self.decide()
        report_256 = self.decide()
        score = self.validation[-1]["grades"]["display1"]
        with patch.dict(score["inputs"], weights_sha256="other"), self.assertRaises(ValueError):
            report.validate(report_256, self.validation)

    def test_scores_cannot_reselect_and_failed_512_inverse_blocks_export(self):
        decision = self.decide()
        rows = report.validate(decision, self.validation)
        result = report.selected(decision)
        self.assertEqual(result["selected"], "B26-000")
        self.assertEqual((result["model"], result["view"]), ("B26-precision", report.VIEW))
        self.assertEqual(result["design"], self.shortlist["next"][0]["design"])
        self.assertEqual(len(result["grades"]), 9)
        self.assertAlmostEqual(rows["B26-000"]["against"][report.CONTINUOUS]["validation"], 400.)
        self.assertIn("B26-000 selected", "\n".join(report.summary(decision, rows)))
        self.validation[2]["grades"]["display1"]["roundtrip"] = dict(failures=2, max_ratio=1.1)
        rows = report.validate(decision, self.validation)
        self.assertEqual(decision["selected"], "B26-000")
        self.assertIsNone(report.selected(decision)["selected"])
        self.assertIn("display1", report.selected(decision)["reason"])
        self.assertIn("Export blocked", "\n".join(report.summary(decision, rows)))

    def test_no_eligible_design(self):
        for row in self.rows[2:]:
            row["audit"]["failures"] = ["neutral reset"]
        decision = self.decide()
        rows = report.validate(decision, self.validation)
        self.assertIsNone(decision["selected"])
        self.assertNotIn("grades", report.selected(decision))
        self.assertIn("Closest rejected", "\n".join(report.summary(decision, rows)))
