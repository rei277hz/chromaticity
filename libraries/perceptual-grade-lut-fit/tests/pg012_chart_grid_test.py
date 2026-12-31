"""Feasibility, warm transfers and honest holdout ranking for the chart study."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    pg012_chart as model, pg012_chart_grid as grid, pg012_chart_place as place,
    pg012_chart_probe as probe, pg012_chart_select as choose, pg012_chart_sweep as sweep, pg012_fixtures,
    pg012_chart_replay as replay, pg012_chart_repeats as repeats, pg013_support, pg013_recheck,
    pg01_solver, pg01_reference, ok_pair,
)


class StudyTests(unittest.TestCase):
    def test_pg013_grid_and_tint(self):
        d = model.design("pg013")
        domain = place.Domain(d, 0, True)
        p = grid.nearest(d.positions, 0, domain, 0., model.spec)
        v = grid.native(p, model.spec)
        self.assertTrue(grid.legal(v, domain, 0.))
        self.assertAlmostEqual(model.spec.nits(v[3]), 203.*2.**-8.5)
        self.assertGreater(float(grid.lift_room(np.array(v), d.space)), .2)
        picks = []
        for level in (0, 1):
            snapped = grid.nearest(d.positions, level, domain, 0., model.spec)
            picks.append(grid.record(snapped, level, model.spec))
        controls = grid.shadow_alternatives(picks, domain)
        self.assertTrue(controls)
        for row in controls:
            self.assertEqual(row["positions"][14], model.spec.BLACK_START)
            self.assertEqual(row["positions"][7], model.spec.BLACK_ENDPOINT)
            self.assertTrue(grid.legal(row["positions"], domain, 0.))
            if row["prior_shadow"] == "Tone and Black":
                np.testing.assert_allclose(row["positions"][:2], d.positions[:2])
        moved = sweep.positions(d.positions, model.spec)[1]
        self.assertAlmostEqual(model.spec.nits(moved[3]), 203.*2.**-8.)
        other = model.design("pg013", moved)
        original = pg012_fixtures.mixed()
        changed = original | sweep.compensate(original, d.positions, moved, d.space)
        heights = np.linspace(moved[3], 160., 99)
        points = np.column_stack((heights, np.full_like(heights, 3.), np.full_like(heights, -1.)))
        left = model.prepare_stage(d, model.parameters(d, original))
        right = model.prepare_stage(other, model.parameters(other, changed))
        np.testing.assert_allclose(left("N", points), right("N", points), atol=1.e-10)

    def test_pg013_support_changes_only_the_two_black_positions(self):
        d = model.design("pg013")
        source = list(d.positions)
        source[7], source[14] = 50., 41.
        item = dict(positions=source, level=1)
        screen = dict(space="pg013", inputs=[], next=[item], expansion=0)
        prior = dict(space="pg013", inputs=[], selected=None, models={"grid-0": item})
        choices = pg013_support.alternatives(screen, prior)
        self.assertEqual({(r["positions"][14], r["positions"][7]) for r in choices},
                         {(35., 45.), (35., 50.), (30., 45.), (30., 50.)})
        for row in choices:
            pos = list(row["positions"])
            pos[7], pos[14] = source[7], source[14]
            np.testing.assert_allclose(pos, source, atol=1.e-12)
        self.assertFalse(pg013_support.alternatives(screen, dict(prior, selected="grid-0")))

    def test_pg013_recheck_covers_lower_half_stops_in_order(self):
        steps = [dict(positions=[i], ev=i / 2. - 9.) for i in range(6)]
        first = dict(steps[4], decision=dict(reasons=["mean regression"]))
        sweep = dict(sweep=dict(rows=steps, recommended=4), final=steps[0], recheck=first)
        rows = pg013_recheck.lower(sweep)
        self.assertEqual(rows, [steps[3], steps[2], steps[1]])
        checked = [dict(r, decision=dict(reasons=[])) for r in rows]
        checked[0]["decision"]["reasons"] = ["peak overlap"]
        self.assertEqual(pg013_recheck.choose(sweep, checked)["final"], checked[1])
        with self.assertRaisesRegex(ValueError, "intervening"):
            pg013_recheck.choose(sweep, checked[1:])
        self.assertEqual(pg013_recheck.lower(dict(sweep, recheck=None)), [])
        self.assertEqual(pg013_recheck.lower(dict(sweep, recheck=checked[1])), [])

    def test_both_peak_cases_and_boundary_retry(self):
        d = model.design("cam")
        first = [dict(seed=i, space="cam", fixed=False, expansion=0, inputs=[], objective=float(i),
                      artificial=[] if i != 3 else ["Black start minimum"]) for i in range(4)]
        result = place.choose(d, False, first, lambda n: [dict(r, artificial=[], expansion=n) for r in first])
        self.assertEqual(result["expansion"], 1)
        self.assertEqual(result["next"][0]["seed"], 0)
        self.assertEqual(result["history"], [first])

    def test_grid_projects_both_black_positions_and_measures_room(self):
        original = model.design("cam")
        domain = place.Domain(original, 0, True)
        values = list(original.positions)
        values[0] = domain.inner.bounds[0][0]
        values[9] = 0.
        values[14] = values[7]
        for i in range(3):
            p = grid.nearest(values, i, domain, 0.)
            self.assertTrue(grid.legal(grid.native(p), domain, 0.))
            self.assertTrue(p[14] < p[7] and p[9] > 0.)
        self.assertLess(float(grid.lift_room(np.array(values))), .2)
        for l in (-17., -15., -13., -11., -9.):
            p = grid.grid._move(grid.point(original.positions), (0,), (l,))
            d = model.design("cam", grid.native(p))
            room = float(grid.lift_room(np.array(d.positions)))
            for controls in ({}, pg012_fixtures.mixed()):
                if controls.get(model.TOE, 0.) > d.sliders[model.TOE][1]:
                    with self.assertRaises(ValueError):
                        model.parameters(d, controls)
                    self.assertLess(room, .2)
                    continue
                _, data = probe.edits(d, controls)
                if room >= .2:
                    self.assertEqual(data["reach"]["1"]["count"], 2)
        self.assertGreater(float(grid.lift_room(np.array(original.positions))), .2)

    def test_hard_usability_gate_and_pressure_tie(self):
        def row(loss, hits, failures=(), coarse=False):
            return dict(fine=[] if coarse else ["Black start"], refined=[], grey=False,
                        decision=dict(mean=loss, worst=loss, grade_hits=hits, blocked=0, output_hits=0,
                                      reasons=failures))
        models = {"blocked": row(-2., 0, ["Toe reach"]), "fine": row(.1, 1), "coarse": row(.85, 1, coarse=True),
                  "pressure": row(-.4, 2)}
        self.assertEqual(choose.rank(models)[0], "coarse")
        self.assertIsNone(choose.rank({"blocked": models["blocked"]})[0])

    def test_tint_transfer_preserves_falling_interval(self):
        d = model.design("cam")
        moved = sweep.positions(d.positions)[1]
        other = model.design("cam", moved)
        original = pg012_fixtures.mixed()
        changed = original | sweep.compensate(original, d.positions, moved)
        heights = np.linspace(moved[3], 160., 99)
        points = np.column_stack((heights, np.full_like(heights, 3.), np.full_like(heights, -1.)))
        left = model.prepare_stage(d, model.parameters(d, original))
        right = model.prepare_stage(other, model.parameters(other, changed))
        np.testing.assert_allclose(left("N", points), right("N", points), atol=1.e-10)
        unit = d.origin.copy()
        for k in ("toning_shadows_a", "toning_shadows_b", "toning_low_midtones_a", "toning_low_midtones_b"):
            unit[pg01_reference._INDEX[k]] = .5 + original[k] / 200.
        theta = pg01_solver.physical(unit, d.mask("aces"), d, evaluator=model)
        transfer, _ = sweep.transfer(dict(positions=d.positions, controls=model.controls(d, theta, "aces"),
                                          mode="aces", optimizer=dict(fit=dict(unit=unit.tolist()))), other)
        self.assertEqual(len(transfer), len(unit))

    def test_stop_at_first_confirmed_failure(self):
        good = dict(mean=2., worst=10.)
        bad = dict(mean=1., worst=11.)
        self.assertEqual(sweep.crossing([good, bad, good]), (0, [1]))
        self.assertEqual(sweep.crossing([good, good, bad, bad, good])[0], 1)
        self.assertEqual(sweep.crossing([good, good]), (1, []))

    def test_new_isolated_failures_after_repeat(self):
        def trial(status):
            rows = [dict(positions=[i], change=dict(mean=0., worst=1. if ok else 15.))
                    for i, ok in enumerate(status)]
            _, isolated = sweep.crossing([r["change"] for r in rows])
            return dict(rows=rows, isolated=isolated)

        initial = trial([True, False, False, False, True, False, True, False])
        self.assertEqual(initial["isolated"], [3, 5])
        recovered = trial([True, False, False, True, True, False, True, False])
        self.assertEqual(repeats.pending(initial, recovered)["isolated"], [1, 2])
        self.assertEqual(repeats.pending(dict(final=None), dict(final=None)), dict(final=None))
        with self.assertRaises(ValueError):
            repeats.pending(initial, trial([True, False]))

    def test_materialized_precision_and_control_responses(self):
        scene = np.random.default_rng(4).uniform(.001, .2, size=(128, 3))
        scene[0] = 0.
        for space in model.LABELS:
            d = model.design(space)
            values = pg012_fixtures.mixed()
            row = probe.measure(d, values, True, scene, {"holdout": np.ones(len(scene))})
            self.assertTrue(row["matched"] > 0)
            self.assertTrue(np.isfinite(row["response"]["holdout"]["unique"]).all())
            kernels = replay.compile_grades(d, len(scene), True)
            _, error, _ = ok_pair.single_precision((*kernels, None), model.parameters(d, values), scene, False)
            self.assertLess(error.max(), .001)
