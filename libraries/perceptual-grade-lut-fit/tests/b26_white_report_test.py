"""White Contrast must justify an additional control before looking at the 512 scores."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_white_report as report


def replay(layouts, i, loss):
    entry = report.b26_white.entry(layouts, i) if i >= 24 else layouts["next"][i]
    grades, checks = [], []
    stats = dict.fromkeys(report.TRAIN, loss)
    for info in layouts["inputs"]:
        display = info["mode"] == "aces"
        controls = dict(grade=dict(white_contrast=.4) if i >= 24 else {}, output={} if display else None)
        travel = dict(white_contrast=dict(scope="grade", value=.4, status="interior", room=[.7, .3])) if i >= 24 else {}
        checks.append(dict(info, grade_controls=controls["grade"], output=controls["output"], travel=travel,
                           roundtrip=dict(failures=0)))
        trials = [dict(start=j, stop="iteration limit", iterations=500, objective=loss + j, holdout=loss + j)
                  for j in range(4)]
        host = {k: dict(mse=v, relative_error=0.) for k, v in stats.items()} if display else {}
        grades.append(dict(info, normalizer=1., controls=controls, unit=[.5], trials=trials, start=0, host=host,
                           curve=dict(slopes=[1.] * 5), **stats))
    audit = dict(grades=checks, failures=[], grade_endpoints=0, grade_near=0, grade_blocked=0, output_endpoints=0,
                 output_near=0, output_blocked=0, roundtrip_failures=0, regional=dict(peak_curvature=12.))
    return dict(index=i, entry=entry, label=entry["label"], model="rounded", design=entry["design"], view=report.VIEW,
                inputs=layouts["inputs"], budget=report.BUDGET, grades=grades, audit=audit, max_host_error=0.)


def validation(row, loss):
    grades = {}
    stats = dict.fromkeys(report.TEST, loss)
    for info in row["inputs"]:
        host = {k: dict(mse=v, relative_error=0.) for k, v in stats.items()} if info["mode"] == "aces" else {}
        grades[info["grade"]] = dict(inputs=dict(info, chart_sha256="512"), validation_host=host,
                                     validation_highlights={}, roundtrip=dict(failures=0, max_ratio=.1), **stats)
    return dict(index=row["index"], design=row["design"], view=report.VIEW, grades=grades)


class WhiteReportTests(unittest.TestCase):
    def setUp(self):
        a = report.anchors
        names = [*a.prior.place.GRADES, *(f"display{i}" for i in range(7))]
        inputs = [dict(grade=g, mode="xyz" if g in a.prior.place.GRADES else "aces") for g in names]
        items = [dict(index=i, design={"index": i}, label=f"Layout {i}", legal=True, dual=i >= 18,
                      low_ev=a.LOWS[i % 3], tone_nits=a.PEAKS[i // 3],
                      toning_nits=1000. if i // 3 in (5, 7) else a.WHITE * 2.**2.5) for i in range(24)]
        self.layouts = dict(next=items, base=1, inputs=inputs, view=report.VIEW, expanded=[])
        old = {str(i): replay(self.layouts, i, 1.) for i in a.MANDATORY}
        base = deepcopy(old["1"])
        for g in base["grades"]:
            g.update(validation=1., uniform_validation=1., inputs=dict(grade=g["grade"], mode=g["mode"], chart_sha256="512"))
        self.ref = dict(view=report.VIEW, inputs=inputs, models={a.FROZEN: base}, continuous=base, selected=a.FROZEN,
                        references={a.BASELINE: dict(base, design=a.A02_1000.fields())}, export_blocked=None)
        for row in old.values():
            row["against"] = {a.CONTINUOUS: a._compare(row, base, report.TRAIN)}
        self.old = dict(stage="confirm", inputs=inputs, view=report.VIEW, models=old, pairs=[], **a.recommend(old))
        self.original = a.validate(self.layouts, self.ref, self.old, [validation(r, 1.) for r in old.values()])
        self.new = [replay(self.layouts, i, .96 if i == 24 else .99) for i in report.INDICES]
        self.scores = [validation(r, 10. if r["index"] == 24 else .5) for r in self.new]

    def confirm(self):
        return report.confirm(self.layouts, self.ref, self.old, self.new)

    def validate(self, decision):
        return report.validate(self.layouts, self.ref, self.original, decision, self.scores)

    def test_direct_pairs_and_frozen_recommendation(self):
        decision = self.confirm()
        self.assertEqual((decision["selected"], decision["best_white"], decision["original_selected"]), ("24", "24", "15"))
        self.assertEqual(decision["best_single"], "0")
        self.assertNotIn("validation", decision["models"]["24"]["grades"][0])
        self.assertTrue(decision["models"]["24"]["entry"]["white"])
        self.assertFalse(decision["models"]["24"]["entry"]["dual"])
        result = self.validate(decision)
        self.assertEqual(result["selected"], "24")
        self.assertIsNone(result["export_blocked"])
        self.assertEqual(result["models"]["15"], self.original["models"]["15"])
        new_pairs = [p for p in result["pairs"] if p["change"] == "white"]
        self.assertEqual([int(p["reference"]) for p in new_pairs], list(range(12, 18)))
        self.assertAlmostEqual(new_pairs[0]["holdout"], -4.)
        self.assertAlmostEqual(new_pairs[0]["validation"], 900.)
        self.assertIn("Layout 24 recommended", "\n".join(report.summary(result)))

    def test_lowest_error_can_be_ineligible(self):
        self.new[0]["audit"]["failures"] = ["signed inverse"]
        result = self.validate(self.confirm())
        self.assertEqual(result["best_white"], "24")
        self.assertEqual(result["selected"], "15")
        self.assertIn("ineligible", "\n".join(report.summary(result)))
        self.assertIn("less than 2% gain vs best single", result["models"]["25"]["failures"])

    def test_limits_and_extra_output_hits(self):
        self.new[0] = replay(self.layouts, 24, .98)
        self.assertEqual(self.confirm()["selected"], "24")
        with patch.dict(self.new[0]["grades"][0], holdout=1.11), patch.dict(self.new[0]["grades"][1], holdout=.5):
            self.assertEqual(self.confirm()["selected"], "15")
        old = self.confirm()["models"]
        old["24"]["audit"]["output_endpoints"] = 1
        self.assertEqual(report.recommend(old)["selected"], "15")
        self.assertIn("more active Output endpoints vs best single", old["24"]["failures"])

    def test_prefer_half_stops_and_shared_anchors_with_equivalent_travel(self):
        self.new[3] = replay(self.layouts, 27, .97)
        decision = self.confirm()
        self.assertEqual((decision["best_white"], decision["selected"]), ("24", "27"))
        models = decision["models"]
        models["27"]["audit"]["grade_near"] = 1
        self.assertEqual(report.recommend(models)["selected"], "24")

    def test_inverse_failure_vetoes_old_or_new_winner(self):
        self.scores[0]["grades"]["display1"]["roundtrip"]["failures"] = 1
        result = self.validate(self.confirm())
        self.assertEqual(result["selected"], "24")
        self.assertIn("display1", result["export_blocked"])
        self.new[0]["audit"]["failures"] = ["blocked"]
        self.original["models"]["15"]["validation_inverse_failures"] = ["display3"]
        result = self.validate(self.confirm())
        self.assertEqual(result["selected"], "15")
        self.assertIn("display3", result["export_blocked"])

    def test_mismatched_inputs(self):
        with patch.dict(self.new[0], index=25), self.assertRaises(ValueError):
            self.confirm()
        with patch.dict(self.new[1], budget=(2, 100)), self.assertRaises(ValueError):
            self.confirm()
        decision = self.confirm()
        with patch.dict(self.scores[0], index=26), self.assertRaises(ValueError):
            self.validate(decision)
        with patch.dict(self.original["models"]["1"]["grades"][0], unit=[.9]), self.assertRaises(ValueError):
            self.validate(decision)
