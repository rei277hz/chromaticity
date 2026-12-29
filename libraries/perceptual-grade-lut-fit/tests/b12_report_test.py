"""The short B12 comparison separates fit quality, travel, and independent inverse probes."""
from dataclasses import replace
import json
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import a02_validation, b10_model, b12_model, b12_report as report


def _replay(d, loss, *, archived=False):
    node = isinstance(d, b12_model.Design)
    data = dict(chart="256", validation_chart="512", code=d.key if d else report.prior.A02,
                budget=[4, 200] if archived else [2, 60], penalty=.008, moderate=True, targets={},
                reset=dict(passed=True))
    if d:
        data["design"] = d.fields()
    for i in range(9):
        mode = "aces" if i < 7 else "xyz"
        target = data["targets"][str(i)] = dict(mode=mode, validation_retained=30, validation_sha256=str(i), values={})
        for w in ("photo", "uniform"):
            score = {w: dict(loss=loss)}
            fit = target["values"][w] = dict(passed=True, fit=score, holdout=score, validation=score)
            if archived:
                continue
            screens = {k: dict(passed=True, max_error=1.e-11, chart=20, synthetic=5, tolerance=2.e-8)
                       for k in (*a02_validation.STAGES, "color") if k != "compression" or not node}
            screens["open_roundtrip"].update(analytic_outside_tone=True)
            screens["tone"].update(max_inverse_error=1.e-10)
            if mode == "aces":
                screens["output"] = dict(passed=True, forward_only=node, legal=True, chart=20,
                                         gradient_finite=True, max_error=0., synthetic=7)
            scopes = ("linear", "tone", "appearance", "toning", "warp", "output")
            controls = {name: dict(scope=scopes[j % 6], value=1., unit=.5, status="interior",
                                   chart_missing=False, chart_rows=20, old_side=None, old_limit=False,
                                   old_exhausted=False, near=False, exact=False, constrained=False, blocked=False,
                                   problematic=False, repeat=False, inward=None, chart_travel=[.5, .5],
                                   travel=[.5, .5], stage_travel=[.5, .5])
                        for j, name in enumerate(d.names()) if d.mask(mode)[j]}
            scores = dict(loss=loss, objective=loss + .02, penalty_cost=.02)
            trials = [dict(scores, start=j, stop="limit", iterations=60, feasibility=dict(passed=True)) for j in (0, 1)]
            fit.update(scores, start=0, starts=trials, unit=d.origin.tolist(), screens=screens, penalty_weight=.008,
                       profile=dict(passed=True, smooth=True, max_curvature=8., tone_inflections=[0, 1, 1, 1]),
                       diagnostics=dict(passed=True), audit=dict(controls=controls, starts=[], base=dict(holdout=loss)),
                       sensitivity=dict(omit=[dict(start=1 - j, holdout=2. * loss) for j in (0, 1)]))
    return data


def _coverage(row):
    def group(n):
        return dict(total=n, unreachable=0, nonfinite=0, residual_failures=0, failures=0, strict_failures=0,
                    passed=True, strict_passed=True, max_error=.01)

    pairs = [dict(grade=g, weight=w, mode=t["mode"], partner=str((int(g) + 1) % 9),
                  groups={name: group(n) for name, n in report.GROUPS.items()})
             for g, t in row["targets"].items() for w in t["values"]]
    return dict(chart=row["chart"], code=row["code"], budget=row["budget"], passed=True,
                strict_passed=True, tolerance=1., absolute=3.e-5, relative=1.e-4, strict_tolerance=2.e-8, pairs=pairs,
                groups={name: group(n * len(pairs)) for name, n in report.GROUPS.items()})


def _fixture():
    d = b10_model.Design(seed=8, source_floor=.00125, kappa=(.5, .5), authority=(1.6, 1.6),
                         saturation=(.05, .50, .64, .825, 1.))
    fixed = replace(b12_model.Design.read(d.fields()), seed=0)
    moved = replace(fixed, seed=1, geometry_values=(.55, 1.))
    rows = [_replay(d, 1.), _replay(fixed, 1.4), _replay(moved, 1.3)]
    source, a02 = _replay(d, .8, archived=True), _replay(None, .9, archived=True)
    coverage = [_coverage(r) for r in (*rows, source)]
    domain = dict(fit=0., holdout=0., photo=0., worst=0., minimum=-.01, total=20, negative=1)
    pairs = [dict(domain, grade=g, weight=w, mode=t["mode"], fit_loss=.8, holdout_loss=.8)
             for g, t in source["targets"].items() for w in t["values"]]
    variant = dict(domain, pairs=pairs, domains=dict(aces=domain, xyz=domain))
    ablation = dict(chart="256", budget=[4, 200], code=d.key, variants={k: variant for k in report.VARIANTS})
    return rows, source, a02, coverage, ablation


def _fail_probe(c, strict_only=False):
    c["strict_passed"] = False
    if not strict_only:
        c["passed"] = False
    for record in (c, c["pairs"][0]):
        group = record["groups"]["cube"]
        group.update(strict_passed=False, strict_failures=1)
        if not strict_only:
            group.update(passed=False, failures=1, unreachable=1)


class ReportTests(TestCase):
    def test_short_holdout_ranks_even_with_deterioration_and_unstable_omissions(self):
        rows, source, a02, coverage, ablation = _fixture()
        _fail_probe(coverage[0])
        _fail_probe(coverage[2], strict_only=True)
        rows[2]["targets"]["0"]["values"]["photo"]["validation"] = dict(photo=dict(loss=200.))
        data = report.collect(rows, source, a02, coverage, ablation)
        self.assertEqual(data["selected"], "B12-001")
        self.assertEqual(data["ranking"], ["B12-001", "B12-000"])
        chosen = data["models"][data["selected"]]
        self.assertAlmostEqual(chosen["holdout"], 30.)
        self.assertAlmostEqual(chosen["against"][report.ARCHIVE]["holdout"], 62.5)
        self.assertGreater(chosen["validation"], 100.)
        self.assertAlmostEqual(chosen["omissions"][0]["mean"], 100.)
        self.assertEqual(chosen["controls"], dict(xyz=60, aces=63))
        self.assertIsNone(chosen["settings"]["8"]["uniform"]["output"])
        settings = chosen["settings"]["0"]["photo"]
        self.assertEqual(len(settings["grade"]), 60)
        self.assertIn("compression_density", settings["output"])
        self.assertNotIn("compression_density", settings["grade"])
        self.assertFalse(settings["output"]["clip_negative"])
        self.assertNotIn("output_shared_limit", settings["output"])
        self.assertFalse(data["models"][report.BASE]["eligible"])
        self.assertFalse(data["coverage"][data["selected"]]["strict_passed"])
        summary = "\n".join(report.sections(data))
        for label in ("Provisional", "A02_1000 archived", "B10-008 short", "B10-008 archived", "65³", "2 × 60",
                      "Failed (%)", "0.000020%"):
            self.assertIn(label, summary)
        json.dumps(data, allow_nan=False)

    def test_mode_and_weight_means_use_paired_raw_changes(self):
        args = _fixture()
        fit = args[0][2]["targets"]["7"]["values"]["uniform"]
        fit["holdout"] = dict(uniform=dict(loss=1.7))
        fit["audit"]["base"]["holdout"] = 1.7
        data = report.collect(*args)
        result = data["models"]["B12-001"]["against"][report.BASE]
        self.assertAlmostEqual(result["domains"]["xyz"]["uniform"]["holdout"], 50.)
        self.assertAlmostEqual(result["domains"]["xyz"]["photo"]["holdout"], 30.)
        self.assertAlmostEqual(result["domains"]["aces"]["all"]["holdout"], 30.)
        self.assertAlmostEqual(result["holdout"], 30. + 40. / 18)
        self.assertEqual(result["worst_grade"], "7")
        self.assertAlmostEqual(result["worst"], 70.)

    def test_failed_inverse_coverage_and_depleted_travel_leave_no_pick(self):
        args = _fixture()
        _fail_probe(args[3][2])
        controls = args[0][1]["targets"]["0"]["values"]["photo"]["audit"]["controls"]
        controls["warp_neutral_protection"].update(travel=[.009, .991], near=True,
                                                   old_side="low", old_limit=True, old_exhausted=True, problematic=True)
        data = report.collect(*args)
        self.assertEqual(data["models"]["B12-001"]["reasons"], ["inverse coverage failed"])
        self.assertEqual(data["models"]["B12-000"]["pressure"], 1)
        self.assertIn("1 exhausted control", data["models"]["B12-000"]["reasons"])
        self.assertIn("less than 1% slider travel", data["models"]["B12-000"]["reasons"])
        self.assertIsNone(data["selected"])
        self.assertIn("Neither B12 design passed", "\n".join(report.sections(data)))

    def test_reject_stale_charts_coverage_and_ablation(self):
        for field in ("chart", "partner", "total", "ablation", "budget", "strict", "blender", "incomplete"):
            args = _fixture()
            if field == "chart":
                args[0][2]["validation_chart"] = "other"
            elif field == "partner":
                args[3][1]["pairs"][0]["partner"] = "4"
            elif field == "total":
                args[3][3]["groups"]["cube"]["failures"] += 1
            elif field == "ablation":
                args[4]["variants"]["original"]["pairs"][0]["fit_loss"] *= 2.
            elif field == "strict":
                args[0][1]["targets"]["0"]["values"]["photo"]["screens"]["tone"]["tolerance"] = 1.e-6
            elif field == "blender":
                args[3][1]["relative"] = 1.e-3
            elif field == "incomplete":
                args[3][1]["groups"]["cube"]["total"] -= 1
                args[3][1]["pairs"][0]["groups"]["cube"]["total"] -= 1
            else:
                args[0][0]["budget"] = [4, 200]
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.collect(*args)
