"""Synthetic B04 finalists exercise the boundary between selection, replay and hue probes."""
from dataclasses import replace
import json
import unittest

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, b03_model, b04_model, b04_report as report,
)
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000


def _fit(mode, loss, design):
    def scores(value):
        return {w: dict(loss=value, mean_delta_e=1., p95_delta_e=2.) for w in ("photo", "uniform")}

    stages = list(a02_validation.STAGES)
    if design != A02_1000:
        stages.append("color")
    if mode == "aces":
        stages.append("output")
    probes = {s: dict(passed=True, tested=10, max_error=2.e-11, failures=0, tolerance=2.e-8) for s in stages}
    control = dict(overlap=.25, leakage=.1, directness=1., consistency=.99, rms=.35, reversals=0,
                   global_overlap=.2, saturation_overlap=.18, contrast_overlap=.1,
                   dead=False, exempt=False, at_bound=False, travel=[.9, .9])
    diagnostics = dict(passed=True, controls={"shadow_color": control})
    accepted = dict(passed=True, failures={}, max_error=2.e-11)
    starts = [dict(start=i, iterations=n, stop="done", feasibility=accepted) for i, n in enumerate((60, 4))]
    profile = dict(passed=True, tone_inflections=[0, 2, 1, 0], max_curvature_jump=0., min_hue_gap=.02,
                   max_curvature=loss, max_second_derivative=2. * loss,
                   pixel_error=1.e-13, smooth=getattr(design, "color", 0) >= 7)
    sensitivity = dict(omit=[dict(holdout=loss) for _ in starts])
    return dict(fit=scores(loss), holdout=scores(loss), validation=scores(1. / loss), loss=loss, start=1,
                settings={"shadow_color": .5, "highlight_color": .25}, hits=[], diagnostics=diagnostics,
                profile=profile, passed=True, screens=probes, starts=starts, reset_feasibility=accepted,
                unconstrained_start=1, loss_cost=0., sensitivity=sensitivity)


def _row(grades, code, design, ratio):
    targets = {}
    for i, (grade, meta) in enumerate(grades.items()):
        values = {w: _fit(meta["mode"], (i + 1.) * ratio, design) for w in ("photo", "uniform")}
        targets[grade] = dict(meta, values=values)
    return dict(chart="train", validation_chart="test", code=code, design=design.fields(),
                budget=list(b04_model.BUDGET), targets=targets,
                reset=dict(passed=True, diagnostics=values["photo"]["diagnostics"]))


def _fixture():
    refs = [A02_1000, b03_model.Design(9, 8), b03_model.Design(4, 6), b03_model.Design(10, 8)]
    grades = {str(i): dict(mode="xyz" if i < 2 else "aces", validation_sha256=str(i), validation_retained=21)
              for i in range(9)}
    models = dict(zip(report.REFERENCES, refs, strict=True))
    archive = dict(chart="train", validation_chart="test", budget=list(b03_model.BUDGET), targets=grades,
                   models={k: dict(design=d.fields()) for k, d in models.items()})
    grid = [b04_model.Design(f, geometry=g, saturation=(0., .25, .5, .75, 1.))
            for f in b04_model.FAMILIES for g in range(10)]
    extra = [replace(d, color=7 if r == 2 else 8, response=r, skew={4: 1., 5: -1.}.get(r, 0.))
             for d in grid[:4] for r in range(1, 7)]
    finalists = [grid[0], *extra[:5]]
    models.update({d.key: d for d in finalists})
    selection = dict(chart="train", next=[dict(code=k, design=d.fields()) for k, d in models.items()],
                     screen=[dict(code=d.key, design=d.fields(), ratio=1.) for d in grid + extra],
                     placements=[dict(code=d.key, design=d.fields(), ratio=1., boundaries=[], iterations=18)
                                 for d in finalists])
    ratios = [1., .9, .7, .9, .80, .81, .82, .83, .84, .85]
    rows = [_row(grades, c, d, ratio) for (c, d), ratio in zip(models.items(), ratios, strict=True)]
    return selection, rows, archive


class ReportTests(unittest.TestCase):
    def test_matched_comparisons_and_independent_recommendations(self):
        selection, rows, archive = _fixture()
        best, simpler, smoothest = [r["code"] for r in rows[4:7]]
        fit = rows[4]["targets"]["0"]["values"]["photo"]
        fit["starts"][0]["feasibility"] = dict(passed=False, failures={"hue_density": {}}, max_error=1.e-3)
        fit.update(unconstrained_start=0, loss_cost=.01)
        fit["sensitivity"]["omit"][1]["holdout"] = 1.7
        for target in rows[6]["targets"].values():
            for f in target["values"].values():
                f["profile"]["max_curvature"] = .1
        data = report.summarize(selection, rows, archive)
        self.assertEqual(len(data["ranking"]), 10)
        self.assertEqual((data["best"], data["simpler"], data["smoothest"]), (best, simpler, smoothest))
        self.assertEqual(data["robust"], simpler)
        m = data["models"][best]
        self.assertEqual((m["control_count"], m["panel_count"]), (8, 10))
        self.assertEqual(data["models"][simpler]["panel_count"], 9)
        self.assertEqual(data["models"][smoothest]["control_count"], 7)
        self.assertAlmostEqual(m["scores"]["holdout"]["joint_change_pct"], -20.)
        self.assertAlmostEqual(m["scores"]["validation"]["joint_change_pct"], 25.)
        self.assertAlmostEqual(m["vs_t9"]["holdout"]["joint_change_pct"], 100. * (.8 / .9 - 1.))
        self.assertAlmostEqual(m["stability"]["omit"][1], -15.)
        self.assertEqual(m["stability"]["limit"], 18)
        self.assertEqual(m["feasibility"]["reasons"], {"hue_density": 1})
        self.assertEqual(m["shape"]["tone_inflections"], [0, 36, 18, 0])
        self.assertIn(f"## Continuous landmarks for {best}", report.markdown(data))
        json.dumps(data, allow_nan=False)
        fit["passed"] = fit["profile"]["passed"] = False
        data = report.summarize(selection, rows, archive)
        self.assertEqual(data["best"], simpler)
        self.assertEqual(data["models"][best]["passed_fits"], 17)

    def test_guard_trials_cannot_change_the_winner_or_other_parameters(self):
        selection, rows, archive = _fixture()
        data = report.summarize(selection, rows, archive)
        extended = report.select_guards(data)
        self.assertEqual(len(selection["next"]), 10)
        self.assertEqual(extended["next"][:10], selection["next"])
        for i, gap in enumerate((.001, .01), 10):
            code, d, _ = b04_model.entry(extended, i)
            self.assertEqual(d.hue_gap, gap)
            self.assertEqual(replace(d, hue_gap=b04_model.HUE_GAP).fields(), rows[4]["design"])
            rows.append(_row(archive["targets"], code, d, .6))
        result = report.summarize(extended, rows, archive)
        self.assertEqual(result["best"], data["best"])
        self.assertIn("## Hue separation", report.markdown(result))
        for code in result["guards"]:
            m = result["models"][code]
            self.assertFalse(m["eligible"])
            self.assertAlmostEqual(m["vs_leader"]["holdout"]["joint_change_pct"], -25.)
        self.assertRaises(ValueError, report.select_guards, result)
        self.assertRaises(ValueError, report.summarize, dict(extended, guard_leader="wrong"), rows, archive)
        changed = replace(d, saturation=(0., .25, .53, .75, 1.))
        extended["next"][-1]["design"] = rows[-1]["design"] = changed.fields()
        self.assertRaises(ValueError, report.summarize, extended, rows, archive)

    def test_no_passing_finalist(self):
        selection, rows, archive = _fixture()
        for row in rows[4:]:
            row["reset"]["passed"] = False
        data = report.summarize(selection, rows, archive)
        self.assertTrue(all(data[k] is None for k in ("best", "simpler", "smoothest", "robust")))
        self.assertRaises(ValueError, report.select_guards, data)
        self.assertIn("No finalist", report.markdown(data))

    def test_incomplete_or_mixed_replays_are_rejected(self):
        selection, rows, archive = _fixture()
        self.assertRaises(ValueError, report.summarize, selection, rows[:-1], archive)
        self.assertRaises(ValueError, report.summarize, selection, rows, dict(archive, chart="changed"))
        self.assertRaises(ValueError, report.summarize, dict(selection, screen=selection["screen"][1:]), rows, archive)
        mixed = rows[:-1] + [dict(rows[-1], budget=[4, 150])]
        self.assertRaises(ValueError, report.summarize, selection, mixed, archive)
        fit = rows[-1]["targets"]["0"]["values"]["uniform"]
        fit["starts"][1]["feasibility"] = dict(passed=False, failures={"tone": {}}, max_error=1.)
        self.assertRaises(ValueError, report.summarize, selection, rows, archive)
