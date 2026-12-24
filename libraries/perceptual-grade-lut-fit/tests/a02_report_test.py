"""A02 selection and reporting without access to private inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from color_tools.perceptual_grade_lut_fit import (
    a02_model as family, a02_report as report, alt_order_run as run, f9_collect,
    f9_layout as layout, f9_model as model, f9_round, warp_cost,
)


def _grid(code, design, kind):
    placement = dict(locations=list(design.locations), shapes=list(design.shapes), expanded=True, boundaries=[])
    pairs = [dict(index=i, lower=.98, upper=.99) for i in layout.independent(design)]
    entry = f9_round.candidate(code, "Grouped", design, placement, dict(neighbors=pairs, ratio=.97))
    return dict(entry, kind=kind)


def _study():
    # S4 coincides with the incumbent. Its ±2 comparison is also a finalist.
    ref = dict(f9_round.candidate("f9-044", "Reference", model.BASELINE), kind="benchmark")
    a02 = _grid("A02", family.A02, "incumbent")
    control = f9_round.candidate("C3", "Ablation", family.family("A02-S3"), a02["placement"])
    entries = [ref, _grid("R01", family.R01, "benchmark"), a02,
               _grid("A02-S2", family.family("A02-S2"), "variant"),
               _grid("A02-I2", family.family("A02-I2"), "variant"),
               dict(control, kind="control", grid_parent="A02")]
    selection = dict(next=entries, chart="chart", placements=[], short=[], rounds=[], rejected=[],
                     aliases={"A02-S4": "A02", "A02-S2": "A02-S2", "A02-I2": "A02-I2"})
    losses = {"f9-044": 1., "A02": .975, "A02-I2": .97, "A02-S2": .99, "C3": .6, "R01": .75}
    targets, costs = {}, {}
    for code, value in losses.items():
        stage = dict(counts={"arithmetic": 100}, setup={"counts": {}})
        costs[code] = {p: warp_cost.combine({"stage": stage}) for p in ("display", "open", "inverse")}
        for i in range(9):
            grade = targets.setdefault(str(i), dict(mode="xyz" if i < 2 else "aces", orders={}))
            order = grade["orders"][code] = {}
            for k in run.OBJECTIVES:
                scores = {p: {w: dict(loss=value if w == k else 3., mean_delta_e=1., p95_delta_e=2.)
                              for w in run.OBJECTIVES} for p in ("fit", "holdout", "validation")}
                order[k] = dict(**scores, loss=value, start=32, prefix_loss=1.,
                                settings=dict(exposure=i / 10.), unit=[.5], hits=["tone_tangent_stops"],
                                screens={"open_roundtrip": dict(passed=True, analytic_inverse=True, tested=100,
                                                                failures=0, max_error=1.e-12, tolerance=1.e-8)},
                                passed=True,
                                starts=[dict(iterations=1500, stop="limit")] * 64,
                                validation_regions={"signed_ap1": dict(contribution=value - .3),
                                                    "other": dict(contribution=.3)})
    return selection, targets, costs, "chart", "independent"


def _validation(targets, code, loss):
    for grade in targets.values():
        for w, fit in grade["orders"][code].items():
            fit["validation"][w]["loss"] = loss
            fit["validation_regions"]["signed_ap1"]["contribution"] = loss - .3


class A02ReportTest(unittest.TestCase):
    def test_shortlist_and_matched_comparisons(self):
        data = report.summarize(*_study())
        self.assertEqual(data["recommendations"], dict(best="A02-I2", simplest="A02-S2",
                                                      balanced="A02", retained="A02"))
        self.assertEqual(data["leaders"], dict(holdout="A02-I2", validation="A02-I2"))
        rows = {r["code"]: r for r in data["ranking"]}
        for code in ("C3", "R01"):
            self.assertTrue(rows[code]["safe"])
            self.assertFalse(rows[code]["eligible"])
        self.assertEqual(rows["C3"]["grid_parent"], "A02")
        self.assertEqual(rows["A02"]["ablations"]["tangent"]["code"], "A02-S2")
        changes = {(c["kind"], c["code"], c["other"]): c["holdout"] for c in data["comparisons"]}
        self.assertAlmostEqual(changes["tangent", "A02", "C3"], 100. * (.975 / .6 - 1.))
        self.assertAlmostEqual(changes["tangent", "A02", "A02-S2"], 100. * (.975 / .99 - 1.))
        self.assertAlmostEqual(changes["tangent", "C3", "A02-S2"], 100. * (.6 / .99 - 1.))
        self.assertAlmostEqual(changes["highlights", "A02-I2", "A02-S2"], 100. * (.97 / .99 - 1.))
        self.assertAlmostEqual(changes["benchmark", "A02-I2", "R01"], 100. * (.97 / .75 - 1.))
        self.assertAlmostEqual(rows["A02"]["regions"]["uniform"]["signed_pp"], -2.5)
        self.assertAlmostEqual(rows["A02"]["regions"]["uniform"]["other_change_pct"], 0.)

    def test_narrower_before_work_within_relative_one_percent(self):
        def row(code, loss, count, tangent, savings):
            return dict(code=code, eligible=True, holdout=dict(joint_change_pct=loss), constants=count,
                        tangent=tangent, mean_savings_pct=savings)

        rows = [row("best", -10., 8, 2, 4.), row("wide", -9.5, 7, 4, 5.),
                row("narrow", -9.1, 7, 3, 0.), row("far", -9.09, 7, 2, 10.)]
        self.assertEqual(report.recommend(rows)["retained"], "narrow")
        rows.append(row("cheap", -9.1, 7, 3, .1))
        self.assertEqual(report.recommend(rows)["retained"], "cheap")

    def test_holdout_fallback_and_no_sound_fit(self):
        study = _study()
        selection, targets = study[:2]
        _validation(targets, "A02-I2", 1.08)
        _validation(targets, "A02-S2", 1.02)
        _validation(targets, "A02", 1.018)
        data = report.summarize(*study)
        self.assertEqual(data["recommendations"]["retained"], "A02-I2")
        self.assertIsNone(data["recommendations"]["best"])
        self.assertEqual(data["leaders"]["validation"], "A02")
        self.assertTrue(any("0.5%" in reason for reason in report.leaders(data)["validation"]["failures"]))
        targets["0"]["orders"]["A02-I2"]["photo"]["screens"]["open_roundtrip"]["passed"] = False
        self.assertEqual(report.selected(report.summarize(*study))["code"], "A02")
        for item in selection["next"]:
            if item["code"] == "A02":
                item["neighbors"].pop()
            if item["code"] == "A02-S2":
                item["placement"]["locations"][5] = 100.
        data = report.summarize(*study)
        self.assertIsNone(report.selected(data))
        self.assertFalse(any(data["leaders"].values()))
        self.assertIn("No research fit was selected", report.markdown(data))

    def test_raw_minimum_is_diagnostic(self):
        study = _study()
        first = {"0": study[1]["0"]}
        for code in first["0"]["orders"]:
            _validation(first, code, 90. if code == "A02-S2" else 100.)
        data = report.summarize(*study)
        self.assertEqual(data["leaders"]["validation"], "A02-I2")
        self.assertEqual(data["raw_leaders"]["validation"], "A02-S2")
        self.assertEqual(report.leaders(data)["raw"]["validation"]["code"], "A02-S2")

    def test_nonfinite_reference_warning(self):
        study = _study()
        fit = study[1]["0"]["orders"]["f9-044"]["uniform"]
        fit["screens"]["open_roundtrip"].update(passed=False, failures=1, max_error=None)
        fit["passed"] = False
        text = report.markdown(report.summarize(*study))
        self.assertIn("Reference warning", text)
        self.assertIn("Nonfinite", text)

    def test_collection_and_selected_settings(self):
        selection, targets, costs, chart, validation = _study()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i, entry in enumerate(selection["next"]):
                code = entry["code"]
                single = {g: dict(mode=t["mode"], orders={code: t["orders"][code]}) for g, t in targets.items()}
                run.save(folder, dict(entry=entry, phase="final", targets=single, costs=costs[code],
                                      chart=chart, validation=validation), f"{i}.json")
            collected = f9_collect.collect(selection, folder, "final")
            data = report.summarize(selection, *collected)
            run.save(folder, data)
            selected = report.selected(run.read(folder / "result.json"))
            self.assertEqual(selected["design"], family.A02.fields())
            self.assertEqual(selected["grade_settings"]["5"]["photo"]["exposure"], .5)
            self.assertEqual(selected["units"]["7"]["uniform"], [.5])
            self.assertEqual(selected["grid"]["tone_peak"], 2.5)
            summary = report.markdown(data)
            self.assertIn("The study retained A02.", summary)
            self.assertIn("+2.5 EV (1,148.34 nits)", summary)
            self.assertNotIn("A02_FINAL", summary)

    def test_reject_unmatched_inputs(self):
        selection, targets, costs, chart, validation = _study()
        with self.assertRaisesRegex(ValueError, "chart"):
            report.summarize(selection, targets, costs, "different", validation)
        selection["next"][-1]["grid_parent"] = "A02-I2"
        with self.assertRaisesRegex(ValueError, "same-grid"):
            report.summarize(selection, targets, costs, chart, validation)
        selection["next"].pop()
        with self.assertRaisesRegex(ValueError, "Missing ±3"):
            report.summarize(selection, targets, costs, chart, validation)
