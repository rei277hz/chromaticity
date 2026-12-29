"""Synthetic matched fits for ranking, feasibility accounting and independent coordinates."""
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, b02_color, b02_model, b03_model, b03_replay, b03_report as report, control_toning,
)
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000


NINE = "B03-T4-C6-early"
EIGHT = "B03-T3-C8-early"


def _fit(metadata, loss, design):
    def scores(value):
        return {w: dict(loss=value, mean_delta_e=1., p95_delta_e=2.) for w in ("photo", "uniform")}

    stages = list(a02_validation.STAGES)
    if design != A02_1000:
        stages.append("color")
    if metadata["mode"] == "aces":
        stages.append("output")
    probes = {s: dict(passed=True, tested=10, max_error=2.e-11, failures=0, tolerance=2.e-8) for s in stages}
    control = dict(overlap=.25, leakage=.1, directness=1., consistency=.99, rms=.35, reversals=0,
                   global_overlap=.2, saturation_overlap=.18, contrast_overlap=.1,
                   dead=False, exempt=False, at_bound=False, travel=[.9, .9])
    diagnostics = dict(passed=True, controls={"shadow_color": control})
    accepted = dict(passed=True, failures={}, max_error=2.e-11)
    starts = [dict(start=i, iterations=150 if i == 0 else 4, stop="done", feasibility=accepted)
              for i in range(4)]
    profile = dict(passed=True, tone_inflections=[0, 2, 1, 0], max_curvature_jump=0.,
                   pixel_error=1.e-13, smooth=getattr(design, "color", 0) >= 7)
    sensitivity = dict(half=dict(holdout=loss, loss=loss), omit=[dict(holdout=loss) for _ in starts])
    return dict(fit=scores(loss), holdout=scores(loss), validation=scores(1. / loss), loss=loss, start=1,
                settings={"shadow_color": .5, "highlight_color": .25}, hits=[], diagnostics=diagnostics,
                profile=profile, passed=True, screens=probes, starts=starts, reset_feasibility=accepted,
                unconstrained_start=1, loss_cost=0., sensitivity=sensitivity)


def _fixture():
    entries = {report.REFERENCE: A02_1000}
    for t, c in ((4, 4), (4, 5), (3, 6)):
        design = b02_model.Design(t, c, "early")
        entries[design.key] = design
    entries.update({d.key: d for d in b03_model.candidates()})
    grades = {str(i): dict(mode="xyz" if i < 2 else "aces", validation_sha256=str(i), validation_retained=21)
              for i in range(9)}
    archive = dict(chart="train", validation_chart="test", budget=[8, 250], targets=grades,
                   models={k: dict(design=entries[k].fields()) for k in report.REFERENCES})
    choices = [dict(code=k, design=d.fields()) for k, d in entries.items()]
    placements = [dict(r, seed=report.REFERENCE, iterations=60, boundaries=[], ratio=1.)
                  for r in choices if r["code"] not in report.REFERENCES]
    selection = dict(chart="train", next=choices, placements=placements)
    rows = []
    for code, design in entries.items():
        targets = {}
        for i, (grade, meta) in enumerate(grades.items()):
            loss = (i + 1.) * {report.REFERENCE: 1., NINE: .8, EIGHT: .9}.get(code, 1.1)
            values = {w: _fit(meta, loss, design) for w in ("photo", "uniform")}
            targets[grade] = dict(meta, values=values)
        rows.append(dict(chart="train", validation_chart="test", code=code, design=design.fields(),
                         budget=list(b03_replay.BUDGET), targets=targets,
                         reset=dict(passed=True, diagnostics=values["photo"]["diagnostics"])))
    return selection, rows, archive


class ReportTests(unittest.TestCase):
    def test_all_scores_are_matched_and_validation_cannot_select(self):
        selection, rows, archive = _fixture()
        fit = next(r for r in rows if r["code"] == NINE)["targets"]["0"]["values"]["photo"]
        fit["starts"][0]["feasibility"] = dict(passed=False, failures={"hue_density": {}}, max_error=1.e-3)
        fit.update(unconstrained_start=0, loss_cost=.01)
        fit["sensitivity"]["omit"][1]["holdout"] = 1.7
        data = report.summarize(selection, rows, archive)
        self.assertEqual(len(data["ranking"]), 28)
        self.assertEqual((data["best"], data["simpler"]), (NINE, EIGHT))
        m = data["models"][NINE]
        self.assertEqual(m["control_count"], 9)
        self.assertAlmostEqual(m["scores"]["holdout"]["joint_change_pct"], -20.)
        self.assertAlmostEqual(m["scores"]["validation"]["joint_change_pct"], 25.)
        self.assertAlmostEqual(m["stability"]["half"], -20.)
        self.assertAlmostEqual(m["stability"]["omit"][1], -15.)
        self.assertEqual(m["stability"]["limit"], 18)
        self.assertEqual(m["feasibility"]["rejected"], 1)
        self.assertEqual(m["feasibility"]["changed"], 1)
        self.assertEqual(m["feasibility"]["max_loss_cost"], .01)
        self.assertEqual(m["feasibility"]["reasons"], {"hue_density": 1})
        self.assertEqual(m["shape"]["tone_inflections"], [0, 36, 18, 0])
        self.assertEqual(m["usage"]["both_up"], 18)
        self.assertAlmostEqual(m["usage"]["global_overlap"], .2)
        self.assertEqual(len(data["comparisons"]), 34)
        paired = next(p for p in data["comparisons"] if p["code"] == NINE and p["change"] == "Midtone Saturation")
        self.assertEqual(paired["reference"], "B03-T4-C5-early")
        self.assertEqual(paired["wins"], 18)
        self.assertAlmostEqual(paired["holdout_pct"], 100. * (.8 / 1.1 - 1.))
        summary = report.markdown(data)
        self.assertIn("## Matched design changes", summary)
        self.assertIn(f"## Continuous landmarks for {NINE}", summary)
        self.assertIn("## Joint placement", report.placement_markdown(selection))
        json.dumps(data, allow_nan=False)
        fit.update(passed=False)
        fit["profile"]["passed"] = False
        data = report.summarize(selection, rows, archive)
        self.assertEqual(data["models"][NINE]["passed_fits"], 17)
        self.assertEqual((data["best"], data["simpler"]), (EIGHT, EIGHT))

    def test_rejects_missing_or_mixed_results(self):
        selection, rows, archive = _fixture()
        self.assertRaises(ValueError, report.summarize, selection, rows[:-1], archive)
        self.assertRaises(ValueError, report.summarize, selection, rows, dict(archive, chart="changed"))
        mixed = rows[:-1] + [dict(rows[-1], budget=[8, 250])]
        self.assertRaises(ValueError, report.summarize, selection, mixed, archive)
        fit = rows[0]["targets"]["0"]["values"]["photo"]
        fit["starts"][1]["feasibility"] = dict(passed=False, failures={"tone": {}}, max_error=1.)
        self.assertRaises(ValueError, report.summarize, selection, rows, archive)
        selection["placements"].pop()
        self.assertRaises(ValueError, report.placement_markdown, selection)

    def test_ties_and_absent_winners(self):
        def item(change, count, quality, passed=True):
            return dict(eligible=passed, control_count=count, quality=quality,
                        scores=dict(holdout=dict(joint_change_pct=change)))

        models = dict(a=item(-5., 9, .99), b=item(-5., 8, .7), c=item(-5., 8, .8), d=item(-70., 7, 1., False))
        self.assertEqual(report.rank(models)["best"], "c")
        models["b"]["eligible"] = models["c"]["eligible"] = False
        self.assertEqual(report.rank(models)["best"], "a")
        self.assertIsNone(report.rank(models)["simpler"])
        models["a"]["eligible"] = False
        self.assertIsNone(report.rank(models)["best"])

    def test_full_precision_independent_positions(self):
        levels = (0., .11928242, .6182349187482774, .89, 1.)
        design = b03_model.Design(10, 8, "early", saturation=levels)
        items = report.landmarks(design)
        for name, v in zip(report.SATURATION_NAMES, levels, strict=True):
            row = items[name]
            self.assertEqual(row["value"], v)
            self.assertAlmostEqual(float(b02_color.position(row["brightness"], design.locations[7])), v, places=12)
            self.assertEqual(row["nits"], float(control_toning.nits(row["brightness"])))
        self.assertNotIn("ev", items["saturation_low"])
        self.assertNotIn("saturation_mid", report.landmarks(A02_1000))
        np.testing.assert_allclose(items["saturation_high"]["nits"], 1000., atol=1.e-9)
        json.dumps(items, allow_nan=False)
