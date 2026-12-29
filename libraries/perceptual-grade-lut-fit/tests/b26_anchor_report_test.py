"""Check the matched B26 screen, dual-input gate and frozen validation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_anchor_report as report


def entry(i):
    return dict(index=i, legal=True, design={"index": i}, label=f"layout {i}", dual=i >= 18,
                low_ev=report.LOWS[i % 3], tone_nits=203. * 2.**(.5 + .5 * (i // 3)) if i < 12 else 1000.,
                toning_nits=1000. if i // 3 in (5, 7) else 203. * 2.**2.5)


def host(info, stats):
    return {k: dict(mse=v, relative_error=0.) for k, v in stats.items()} if info["mode"] == "aces" else {}


def highlights():
    return {"203": dict(count=2, mass=.5, mse=1.), "1000": dict(count=0, mass=0., mse=None)}


def replay(item, inputs, budget, loss=1.):
    grades, checks = [], []
    for info in inputs:
        output = None if info["mode"] == "xyz" else {}
        controls = dict(grade=dict(exposure=.3), output=output)
        stats = dict.fromkeys(report.TRAIN, loss)
        curve = dict(peak_curvature=1., terminal_slope=1., independence=.5 if item["dual"] else None)
        trials = [dict(start=i, iterations=budget[1], stop="iteration limit", objective=loss + i, holdout=loss + i)
                  for i in range(budget[0])]
        grades.append(dict(info, start=0, normalizer=1., controls=controls, host=host(info, stats), curve=curve,
                           trials=trials, highlights=highlights(), **stats))
        travel = dict(exposure=dict(scope="grade", value=.3, status="interior"))
        checks.append(dict(info, output=output, grade_controls=controls["grade"], travel=travel,
                           roundtrip=dict(failures=0)))
    audit = dict(failures=[], grades=checks, grade_endpoints=0, grade_near=0, grade_blocked=0,
                 output_endpoints=0, output_near=0, output_blocked=0, roundtrip_failures=0,
                 regional=dict(peak_curvature=12.))
    return dict(view=report.VIEW, index=item["index"], model="rounded", design=item["design"], budget=budget,
                inputs=inputs, grades=grades, audit=audit)


def validation(row, loss):
    stats = dict.fromkeys(report.TEST, loss)
    grades = {info["grade"]: dict(inputs=dict(info, chart_sha256="512"), validation_highlights=highlights(),
                                  validation_host=host(info, stats), roundtrip=dict(failures=0, max_ratio=.1), **stats)
              for info in row["inputs"]}
    return dict(index=row["index"], grades=grades, view=report.VIEW, design=row["design"])


class AnchorReportTests(unittest.TestCase):
    def setUp(self):
        names = [*report.prior.place.GRADES, *(f"display{i}" for i in range(7))]
        inputs = [dict(grade=name, mode="xyz" if name in report.prior.place.GRADES else "aces") for name in names]
        entries = [entry(i) for i in range(24)]
        self.layouts = dict(next=entries, view=report.VIEW, inputs=inputs, base=1, expanded=[])
        self.short = [replay(e, inputs, report.SCREEN) for e in entries]
        self.long = [replay(e, inputs, report.BUDGET) for e in entries]
        base = deepcopy(self.long[1])
        for g in base["grades"]:
            g["inputs"] = dict(grade=g["grade"], mode=g["mode"], chart_sha256="512")
            g.update(validation=1., uniform_validation=1.)
        self.ref = dict(view=report.VIEW, inputs=inputs, models={report.FROZEN: base},
                        continuous=base, selected=report.FROZEN, export_blocked=None,
                        references={report.BASELINE: dict(base, design=report.A02_1000.fields())})

    def test_shortlist_balances_audit_accuracy_and_matched_pairs(self):
        for i, loss in ((5, .99), (7, .98), (10, .96), (19, .9)):
            self.short[i] = replay(entry(i), self.layouts["inputs"], report.SCREEN, loss)
        self.short[10]["audit"]["failures"] = ["bad inverse"]
        result = report.screen(self.layouts, self.ref, self.short)
        ids = [e["index"] for e in result["next"]]
        self.assertEqual(ids[:12], list(report.MANDATORY))
        self.assertTrue({5, 7, 19, 13}.issubset(ids))
        self.assertNotIn(10, ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertLessEqual(len(ids), 15)
        self.assertIn("Screen only", "\n".join(report.summary(result)))

    def test_dual_needs_two_percent_worst_and_endpoint_gates(self):
        single = self.long[1]
        dual = replay(entry(21), self.layouts["inputs"], report.BUDGET, .98)
        models = {"1": single, "21": dual}
        for row in models.values():
            row["entry"] = entry(row["index"])
            row["against"] = {report.CONTINUOUS: dict(holdout=0. if row is single else -2., worst=0.)}
        self.assertEqual(report.recommend(models), dict(selected="21", best_single="1"))
        with patch.dict(dual["audit"], output_endpoints=1):
            self.assertEqual(report.recommend(models)["selected"], "1")
        with patch.dict(dual["grades"][0], holdout=.981):
            self.assertEqual(report.recommend(models)["selected"], "1")
        with patch.dict(dual["grades"][0], holdout=1.11), patch.dict(dual["grades"][1], holdout=.6):
            self.assertEqual(report.recommend(models)["selected"], "1")
        with patch.dict(single["audit"], failures=["blocked"]):
            self.assertIsNone(report.recommend(models)["selected"])

    def test_travel_then_simplicity_inside_one_percentage_point(self):
        models = {}
        for i, score in ((1, 0.), (0, .3), (15, 1.), (17, 1.01)):
            row = self.long[i]
            row["entry"] = entry(i)
            row["against"] = {report.CONTINUOUS: dict(holdout=score, worst=score)}
            models[str(i)] = row
        self.assertEqual(report.recommend(models)["selected"], "15")
        with patch.dict(models["15"]["audit"], grade_near=1):
            self.assertEqual(report.recommend(models)["selected"], "0")
        with patch.dict(models["1"]["against"][report.CONTINUOUS], worst=10.01):
            self.assertEqual(report.recommend(models)["best_single"], "0")

    def test_512_scores_never_reselect_and_inverse_failure_blocks_export(self):
        screen = report.screen(self.layouts, self.ref, self.short)
        rows = [self.long[e["index"]] for e in screen["next"]]
        decision = report.confirm(self.layouts, self.ref, screen, rows + [dict(unused=True)])
        self.assertEqual(decision["selected"], "15")
        scores = [validation(r, 10. if r["index"] == 15 else 1.) for r in rows]
        result = report.validate(self.layouts, self.ref, deepcopy(decision), scores)
        self.assertIsNone(result["export_blocked"])
        self.assertEqual(result["selected"], "15")
        self.assertEqual(result["models"]["15"]["against"][report.FROZEN]["worst_validation"], 900.)
        self.assertEqual(result["models"]["15"]["grades"][0]["validation_highlights"], highlights())
        self.assertEqual(result["models"]["15"]["omit_start"][0]["mean"], 100.)
        self.assertIn("Layout 15 recommended", "\n".join(report.summary(result)))
        scores[3]["grades"]["display2"]["roundtrip"]["failures"] = 1
        result = report.validate(self.layouts, self.ref, decision, scores)
        self.assertEqual(result["selected"], "15")
        self.assertIn("display2", result["export_blocked"])
        pair = next(p for p in result["pairs"] if p["change"] == "half-stop" and p["candidate"] == "15")
        self.assertEqual((pair["reference"], pair["validation"]), ("16", 900.))

    def test_mismatch_refused(self):
        for change in (dict(index=1), dict(budget=(4, 500)), dict(view="aces")):
            with patch.dict(self.short[0], change), self.assertRaises(ValueError):
                report.screen(self.layouts, self.ref, self.short)
        with patch.dict(self.layouts["next"][15], low_ev=-4.), self.assertRaises(ValueError):
            report.screen(self.layouts, self.ref, self.short)
        with patch.dict(self.ref, selected="B26-004"), self.assertRaises(ValueError):
            report.screen(self.layouts, self.ref, self.short)
