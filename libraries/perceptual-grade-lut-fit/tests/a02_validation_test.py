"""The 1,000-nit change preserves the rest of A02 and has a strict numerical gate."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_model, a02_recheck, a02_validation as study, alt_order_knots, alt_order_run as run, control_toning,
    f9_checks, f9_fit, f9_model,
)
from color_tools.perceptual_grade_lut_fit.a02_final import A02_FINAL
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000, CODE, ROUNDTRIP_TOLERANCE
from color_tools.perceptual_grade_lut_fit.a02_model import A02


def _score():
    targets = {}
    for i in range(9):
        mode = "xyz" if i < 2 else "aces"
        stages = (*study.STAGES, "output") if mode == "aces" else study.STAGES
        pair = {}
        for w in run.OBJECTIVES:
            scores = {part: {key: dict(loss=i + 1., mean_delta_e=1., p95_delta_e=2.) for key in run.OBJECTIVES}
                      for part in study.CHARTS}
            checks = {k: dict(tested=100, chart=90, failures=0, passed=True, max_error=1.e-11,
                              tolerance=1.e-10 if k == "output" else ROUNDTRIP_TOLERANCE)
                      for k in stages}
            pair[w] = dict(**scores, passed=True, starts=[{}] * 64, screens=checks)
        targets[str(i)] = dict(mode=mode, validation_sha256=str(i), validation_retained=200, orders={CODE: pair})
    return dict(entry=dict(code=CODE, design=A02_1000.fields()), phase="final", targets=targets,
                costs={}, chart="256", validation="512")


class A02ValidationTest(unittest.TestCase):
    def test_fixed_highlights_and_reset(self):
        d = A02_1000
        self.assertIs(A02_FINAL, d)
        self.assertEqual(replace(d, locations=A02.locations), A02)
        self.assertEqual(a02_model.tangent_limit(d), 4)
        self.assertEqual(d.locations[5], 80.)
        self.assertEqual(d.locations[:7] + d.locations[9:], A02.locations[:7] + A02.locations[9:])
        self.assertEqual(d.order, "XTBNSCE")
        self.assertEqual(d.locations[7], d.locations[8])
        tone, toning = alt_order_knots.knots(d.locations)[:2]
        np.testing.assert_allclose(control_toning.nits([tone[-1], toning[-1]]), 1000., atol=1.e-10, rtol=0.)
        self.assertAlmostEqual(float(A02.reset[11]), 203. * 2.**2.5)
        self.assertAlmostEqual(float(d.reset[11]), 1000.)
        for mode, count in (("xyz", 62), ("aces", 66)):
            self.assertEqual(d.mask(mode).sum(), count)
            self.assertTrue(d.mask(mode)[11])
            theta = f9_model.decode(d.origin, d.mask(mode), d)
            np.testing.assert_allclose(theta, d.reset, atol=1.e-10)
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        np.testing.assert_allclose(f9_model.grade(d.reset, scene, design=d), scene, atol=1.e-10)
        with TemporaryDirectory() as tmp:
            run.save(Path(tmp), {"next": [_score()["entry"]]})
            self.assertEqual(f9_fit.design_for("final", 0, Path(tmp) / "result.json"), d)

    def test_roundtrip_tolerance(self):
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        for design, expected in ((A02, 1.e-8), (A02_FINAL, 2.e-8)):
            checks = f9_checks.screen(design, design.reset, scene, "aces", None)
            for name in study.STAGES:
                self.assertEqual(checks[name]["tolerance"], expected)
            self.assertEqual(checks["output"]["tolerance"], 1.e-10)
        errors = np.array([1.e-8, 2.e-8, np.nextafter(2.e-8, np.inf), 2.26166608e-8])
        record = f9_checks.replay._summary(scene, len(scene), errors, tolerance=checks["open_roundtrip"]["tolerance"])
        self.assertEqual(record["failing_rows"], [2, 3])

    def test_archived_scores_do_not_choose_the_preset(self):
        original = _score()["targets"]
        for row in original.values():
            row["orders"]["A02"] = row["orders"].pop(CODE)
        archive = dict(chart="256", validation_chart="512", targets=original,
                       designs={"A02": A02.fields()}, budgets={"final": [64, 1500]})
        with TemporaryDirectory() as tmp:
            score = _score()
            score["targets"]["0"]["orders"][CODE]["uniform"]["validation"]["uniform"]["loss"] = 19.
            run.save(Path(tmp), score, "0.json")
            result = study.summarize(Path(tmp), archive)
            self.assertTrue(result["passed"])
            self.assertEqual(result["mean_delta_e_squared"], dict(holdout=5., validation=6.))
            self.assertAlmostEqual(result["comparison"]["validation"]["joint_change_pct"], 100.)
            self.assertIn("Pass", study.markdown(result))
            self.assertEqual(result["stages"]["output"]["tested"], 1400)
            original["0"]["validation_sha256"] = "wrong"
            self.assertRaises(ValueError, study.summarize, Path(tmp), archive)

    def test_matched_review(self):
        score = _score()
        data = dict(targets=score["targets"], chart="256", validation_chart="512")
        codes = [CODE, "A02", *a02_model.FAMILIES]
        for row in data["targets"].values():
            row["orders"] = {code: row["orders"][CODE] for code in [*codes, "f9-044"]}
        rows = [a02_recheck.record(code, data) for code in codes]
        a02_recheck.compare(data, data, rows)
        self.assertIn("A02-S3 | 18/18", a02_recheck.markdown(rows))
        self.assertEqual(rows[1]["relative"][CODE]["validation"]["joint_change_pct"], 0.)
        self.assertRaises(ValueError, a02_recheck.markdown, rows[:-1])
        for row in data["targets"].values():
            for fit in row["orders"][CODE].values():
                fit["screens"]["open_roundtrip"]["tolerance"] = 1.e-8
        self.assertRaisesRegex(ValueError, "Stale", a02_recheck.record, CODE, data)

    def test_one_failed_probe_and_incomplete_checks(self):
        score = _score()
        fit = score["targets"]["8"]["orders"][CODE]["photo"]
        fit["passed"] = False
        fit["screens"]["hue_density"].update(passed=False, failures=1, max_error=3.e-7, worst_source="probe",
                                             worst_index=3, worst_input=[0., .1, -.1])
        with TemporaryDirectory() as tmp:
            run.save(Path(tmp), score, "0.json")
            result = study.summarize(Path(tmp))
            self.assertFalse(result["passed"])
            self.assertIn("8 / photo / hue_density", study.markdown(result))
            self.assertIn("probe 3", study.markdown(result))
            del fit["screens"]["output"]
            run.save(Path(tmp), score, "0.json")
            self.assertRaises(ValueError, study.summarize, Path(tmp))
            del score["targets"]["8"]["orders"][CODE]["photo"]
            run.save(Path(tmp), score, "0.json")
            self.assertRaises(ValueError, study.summarize, Path(tmp))
