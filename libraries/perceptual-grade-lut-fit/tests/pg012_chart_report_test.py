"""Audit matched reporting without reading any private study inputs."""
import unittest

from color_tools.perceptual_grade_lut_fit import pg012_chart_report as report, pg013_report as warp


class ReportTests(unittest.TestCase):
    def test_balanced_gives_equal_weight_to_both_tasks(self):
        scores = {i: 1. if i < 2 else 3. for i in range(9)}
        modes = {i: "xyz" if i < 2 else "aces" for i in scores}
        result = report.aggregate(scores, modes)
        self.assertEqual(result["Balanced"], 2.)
        self.assertAlmostEqual(result["Equal grades"], 23. / 9.)
        self.assertAlmostEqual(report.change(1.01, 1.), 1.)
        with self.assertRaises(ValueError):
            report.aggregate(scores, modes | {0: "aces"})

    def test_report_uses_each_charts_neutral_law(self):
        for space, chart in report.CHARTS.items():
            positions = [chart.neutral(1000.)] * 15
            positions[0] = chart.neutral(203. / 4.)
            results = report.landmarks(space, positions)
            self.assertAlmostEqual(results["Tone Low Midtones (EV)"], -2.)
            self.assertAlmostEqual(results["Regional peak (nits)"], 1000.)
            self.assertEqual(results["Black start (native)"], positions[-1])

    @staticmethod
    def replay(space, case):
        pos = [report.CHARTS[space].neutral(1000.)] * 15
        win = dict(positions=pos, seed=0, iterations=300, converged=False, boundaries=[])
        place = dict(space=space, fixed=case == "fixed", next=[win], seeds=[dict(artificial=[])] * 4)
        opt = dict(pilot_steps=12, pilot=dict(work=[0] * 4), fit=dict(work=[0] * 4),
                   linear=dict(fallback=dict(work=[0] * 2)))
        fits = {i: dict(mode="xyz" if i < 2 else "aces", controls=[0] * (60 if i < 2 else 63),
                        inputs=i, ungraded_mse=[1.] * 3, positions=pos, space=space, optimizer=opt,
                        steps=500, travel_status={}) for i in range(9)}
        scores = {k: dict.fromkeys(report.METRICS, 1.1 if space == "cam" else 1.) for k in report.SPLITS}
        misses = {k: dict(count=0) for k in ("0.01", "2e-08")}
        row = dict(samples=2, maximum=0., photo_p999=0., signed=dict(thresholds=misses), thresholds=misses)
        precision = {t: dict.fromkeys(fits, row) for t in ("float32", "float64")}
        split = dict(mean_overlap=.5, max_overlap=.8, mean_unique=.3, min_unique=.2)
        shadow = dict(splits=dict(independent=split), failures=[], maximum_spill_ev=0.)
        diag = dict(precision=precision, shadow=shadow, frames=["a"])
        return dict(code=space, positions=pos, placement=place, fits=fits,
                    scores=dict.fromkeys(fits, dict(scores, external="512")),
                    diagnostics=dict.fromkeys(("256", "512", "reserve"), diag))

    def test_continuous_pairing_requires_matched_inputs_and_budgets(self):
        rows = {case: {s: self.replay(s, case) for s in report.CHARTS} for case in report.CASES}
        summary = report.compare(rows)
        self.assertAlmostEqual(summary["fixed"]["change_pct"]["validation"]["mix"]["Balanced"], 10.)
        self.assertIn("+10.00%", "\n".join(report.continuous_report(rows, summary)))
        rows["free"]["cam"]["fits"][0]["inputs"] = "different"
        with self.assertRaisesRegex(ValueError, "Different targets"):
            report.compare(rows)
        rows["free"]["cam"]["fits"][0].update(inputs=0, steps=250)
        with self.assertRaisesRegex(ValueError, "confirmation budget"):
            report.compare(rows)

    def test_pg013_separates_landmark_and_warp_changes(self):
        rows = {key: self.replay("jmh", key) for key in warp.LABELS}
        for key, row in rows.items():
            variant = "jmh" if key == "baseline" else "pg013"
            row.update(code="PG 0.1.2 JMh" if key == "baseline" else "PG 0.1.3", cone_sha256="same")
            row["placement"].update(space=variant, expansion=0)
            for fit in row["fits"].values():
                keys = warp.spec.GRADE_NAMES if fit["mode"] == "xyz" else warp.spec.CONTROL_NAMES
                fit.update(space=variant, controls=dict.fromkeys(keys, 0.), losses=row["scores"][0])
        final = rows["final"]
        decision = dict(fits=final["fits"], positions=final["positions"], decision=dict(reasons=[]))
        self.assertEqual(warp.compare(rows)["final"]["scores"]["validation"]["mix"]["Balanced"], 1.)
        result = warp.freeze(final, decision)
        self.assertEqual((result["code"], result["space"], result["warp_hk"]), ("PG 0.1.3", "jmh", 50.))
        with self.assertRaisesRegex(ValueError, "rejected"):
            warp.freeze(final, dict(decision, decision=dict(reasons=["reach"])))
        with self.assertRaisesRegex(ValueError, "mismatched"):
            warp.freeze(None, decision)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            warp.compare({"baseline": rows["baseline"]})
        rows["origin"]["positions"][3] -= 1.
        warp.compare(rows)
        rows["origin"]["positions"][4] -= 1.
        with self.assertRaisesRegex(ValueError, "Only Toning Shadows"):
            warp.compare(rows)
        rows["origin"]["positions"][4] += 1.
        rows["unchanged"]["positions"][0] += 1.
        with self.assertRaisesRegex(ValueError, "keep all landmarks"):
            warp.compare(rows)
        rows["unchanged"]["positions"][0] -= 1.
        rows["free"]["fits"][0]["inputs"] = "changed"
        with self.assertRaisesRegex(ValueError, "Changed charts"):
            warp.compare(rows)

    def test_pg013_sweep_uses_only_passing_fresh_starts(self):
        steps = [dict(positions=[i], ev=i - 9., change={}) for i in range(4)]
        origin = dict(positions=[0], decision=dict(reasons=[]))
        choice = dict(selected="a", models=dict(a=origin))
        sweep = dict(rows=steps, isolated=[2], recommended=1)
        initial = dict(rows=steps, isolated=[1])
        check = dict(positions=[1], decision=dict(reasons=["peak overlap"]))
        frozen = dict(sweep=sweep, recheck=check, final=origin)
        audit = warp.sweep_audit(choice, initial, sweep, frozen)
        self.assertEqual([t["ev"] for t in audit if t["repeated"]], [-8., -7.])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            warp.sweep_audit(choice, initial, initial, frozen)
        with self.assertRaisesRegex(ValueError, "cannot justify"):
            warp.sweep_audit(choice, initial, sweep, dict(frozen, final=check))
        with self.assertRaisesRegex(ValueError, "fresh starts"):
            warp.sweep_audit(choice, initial, sweep, dict(frozen, recheck=None))
        check["decision"]["reasons"] = []
        warp.sweep_audit(choice, initial, sweep, dict(frozen, final=check))
        sweep["recommended"] = 2
        failed = dict(positions=[2], decision=dict(reasons=["mean regression"]))
        with self.assertRaisesRegex(ValueError, "half stops"):
            warp.sweep_audit(choice, initial, sweep, dict(frozen, recheck=failed))
        warp.sweep_audit(choice, initial, sweep, dict(frozen, recheck=failed, lower=[check], final=check))

    def test_no_promotion_or_cross_chart_rounding(self):
        ref = dict(placement=dict(inputs=[]), scores=dict(g=dict(holdout=dict(mix=1.))))
        decision = dict(inputs=[], models={}, selected=None)
        frozen = dict(final=None)
        self.assertIsNone(report.rounding([], ref, decision, frozen, None))
        with self.assertRaises(ValueError):
            report.rounding([], ref, decision, frozen, {})
        fit = dict(space="jmh", losses=ref["scores"]["g"])
        decision["models"]["case"] = dict(fits=dict(g=fit), decision=dict(changes=dict(g=0.)))
        with self.assertRaises(ValueError):
            report.rounding([], ref, decision, frozen, None)
        with self.assertRaises(ValueError):
            report.compare({"fixed": {}})


if __name__ == "__main__":
    unittest.main()
