"""B11 uses paired holdout results for ranking and preserves strict replay failures."""
from dataclasses import replace
import json
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import a02_validation, b10_model, b11_grid, b11_report as report


def replay(code, d=None):
    data = dict(chart="256", validation_chart="512", code=code, budget=[4, 200], targets={},
                reset=dict(passed=True), penalty=.008, moderate=True)
    if d:
        data["design"] = d.fields()
    for i in range(9):
        mode = "aces" if i < 7 else "xyz"
        target = data["targets"][str(i)] = dict(mode=mode, validation_retained=50, validation_sha256=f"{i}", values={})
        for w in ("photo", "uniform"):
            score = {w: dict(loss=1.)}
            f = target["values"][w] = dict(passed=True, fit=score, holdout=score, validation=score)
            if not d:
                continue
            screens = {}
            for stage in (*a02_validation.STAGES, "color"):
                counts = dict(chart_failures=0, probe_failures=0, inverse_probe_failures=0, passed=True)
                screens[stage] = dict(counts, max_error=1.e-10, tolerance=1.e-6, chart=20, synthetic=5,
                                      strict=dict(counts, tolerance=2.e-8))
            screens["tone"].update(max_inverse_error=1.e-9, inverse_probe_count=30)
            screens["open_roundtrip"].update(analytic_outside_tone=True)
            if mode == "aces":
                screens["output"] = dict(passed=True)
            scopes = ("linear", "warp", "tone", "appearance", "toning", "output")
            controls = {name: dict(scope=scopes[j % 6], status="interior", near=False, chart_missing=False,
                                   old_side=None, old_limit=False, old_exhausted=False, repeat=False, problematic=False,
                                   travel=[.5, .5], stage_travel=[.5, .5], chart_travel=[.5, .5],
                                   exact=False, blocked=False)
                        for j, name in enumerate(d.names()) if d.mask(mode)[j]}
            objective = dict(loss=1., penalty_cost=.02, objective=1.02)
            trials = [dict(objective, start=j, stop="limit", iterations=200, feasibility=dict(passed=True))
                      for j in range(4)]
            f.update(objective, strict_passed=True, screens=screens, penalty_weight=.008, settings=dict(exposure=i),
                     unit=[i / 10.], starts=trials, start=0, diagnostics=dict(passed=True),
                     profile=dict(passed=True, smooth=True, max_curvature=5., tone_inflections=[0, 0, 1, 1]),
                     sensitivity=dict(omit=[dict(start=(j + 1) % 4, holdout=1.) for j in range(4)]),
                     audit=dict(base=dict(holdout=1.), controls=controls, starts=[]))
    return data


def fixture():
    d = b10_model.Design(seed=8, source_floor=.00125, kappa=(.5, .5), authority=(1.6, 1.6),
                         saturation=(.05, .50, .64, .825, 1.))
    domain = b11_grid.Grid(d)
    p = domain.nearest_legal(True)
    moved = replace(domain.model(p), seed=0)
    row = replay(moved.key, moved)
    entry = dict(b11_grid.record(p), label="Nearest fine", code=moved.key, design=moved.fields(), ratio=1.01,
                 adjusted_ratio=1., penalty=.008, neighbors=domain.neighbors(p, lambda _: 1.02))
    search = dict(chart="256", source=d.key, next=[entry], anchors=[], history=[])
    refs = [replay(code) for code in report.prior.REFERENCES]
    return search, [row], *refs, replay(d.key, d)


class ReportTests(TestCase):
    def test_strict_drift_visible_on_successful_candidate(self):
        args = fixture()
        row = args[1][0]
        f = row["targets"]["0"]["values"]["photo"]
        f["strict_passed"] = False
        f["screens"]["tone"]["max_inverse_error"] = 7.e-7
        f["screens"]["tone"]["strict"].update(passed=False, inverse_probe_failures=2)
        f["validation"] = dict(photo=dict(loss=200.))
        data = report.collect(*args)
        self.assertEqual(data["selected"], row["code"])
        model = data["models"][row["code"]]
        self.assertEqual(model["strict_passed_fits"], 17)
        self.assertEqual(model["passed_fits"], 18)
        self.assertFalse(model["strict_passed"])
        self.assertEqual(model["numerical"]["max_error"], 7.e-7)
        self.assertEqual(model["numerical"]["stages"]["tone"]["strict"]["inverse_probe_failures"], 2)
        self.assertGreater(model["validation"], 100.)
        self.assertIn("17/18", "\n".join(report.sections(data)))
        winner = report.selected(data, args[1])
        self.assertEqual(len(winner["grid"]), 15)
        self.assertEqual(winner["grade_settings"]["8"]["uniform"], dict(exposure=8))
        self.assertEqual(winner["units"]["0"]["photo"], [0.])
        json.dumps([data, winner], allow_nan=False)

    def test_failures_publish_no_winner_and_keep_reference_diagnostics(self):
        args = fixture()
        source = args[-1]["targets"]["0"]["values"]["photo"]
        source["holdout"] = dict(photo=dict(loss=.8))
        source["audit"]["base"]["holdout"] = .8
        for omitted in source["sensitivity"]["omit"]:
            omitted["holdout"] = .8
        data = report.collect(*args)
        model = data["models"][data["closest"]]
        self.assertEqual(model["reasons"], ["worst holdout pair above +20%"])
        self.assertTrue(all(model["against"][r]["accuracy_passed"] for r in report.prior.REFERENCES))
        self.assertAlmostEqual(model["worst"], 25.)
        self.assertIsNone(report.selected(data, args[1]))
        self.assertIn("No grid passed", "\n".join(report.sections(data)))

    def test_rank_prefers_simple_near_minimum_with_special_landmarks(self):
        def item(loss, fine=0, special=0, eligible=True):
            return dict(holdout=loss, selection=dict(fine=list(range(fine)), special=list(range(special))),
                        eligible=eligible, reasons=[] if eligible else ["flags"], reset=True, passed_fits=18, pressure=0)

        models = dict(fine=item(-2., 2), simple=item(-1.5), anchor=item(-1., 0, 1),
                      outside=item(-.999, 0, 2), failed=item(-10., 0, 2, False))
        outcome = report._rank(models)
        self.assertEqual(outcome["selected"], "anchor")
        self.assertEqual(outcome["best_loss"], "fine")
        self.assertEqual(outcome["ranking"], ["anchor", "simple", "fine", "outside", "failed"])

    def test_close_position_and_old_response_exhaustion_are_separate_rejections(self):
        args = fixture()
        cell = args[1][0]["targets"]["0"]["values"]["photo"]["audit"]["controls"]["warp_neutral_protection"]
        cell.update(travel=[.008, .992], near=True, status="near")
        data = report.collect(*args)
        self.assertIsNone(data["selected"])
        self.assertIn("less than 1% slider travel", data["models"][data["closest"]]["reasons"])
        cell.update(travel=[.25, .75], chart_travel=[.049, .951], old_side="low", old_exhausted=True,
                    old_limit=True, problematic=True, value=.025, unit=.25, chart_rows=20,
                    constrained=False, inward=None)
        data = report.collect(*args)
        self.assertIsNone(data["selected"])
        self.assertIn("1 exhausted control", data["models"][data["closest"]]["reasons"])
        self.assertIn("4.9000%", "\n".join(report.sections(data)))

    def test_reject_stale_grid_and_neighbor_values(self):
        args = fixture()
        entry = args[0]["next"][0]
        entry["grid"]["shadow_pivot"] += .05
        with self.assertRaises(ValueError):
            report.collect(*args)
        args = fixture()
        args[0]["next"][0]["neighbors"]["tone_shadows"]["lower"]["value"] = 0.
        with self.assertRaises(ValueError):
            report.collect(*args)
