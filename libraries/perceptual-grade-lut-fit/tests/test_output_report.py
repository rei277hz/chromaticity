import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import full, output_fit, output_report, warp


class OutputReportTests(unittest.TestCase):
    def test_slider_rounding_and_certificate(self):
        for model in output_fit.MODELS.values():
            theta = model.DEFAULTS.copy()
            theta[9:14] = [10.011, 10.017, 503.758, .2544, -.853]
            theta[60:63] = [-.151, .232, 2.569]
            if model.uses_slope:
                theta[63:66] = [1.118, 10.5, 11.5]
            if model.gamut:
                theta[-1] = .156
            rounded, adjustments = output_report.rounded_settings(model, theta)
            np.testing.assert_array_equal(rounded[9:14], [10.01, 10.1, 503.8, .254, -1.])
            np.testing.assert_array_equal(rounded[60:63], [-.15, .23, 2.57])
            if model.uses_slope:
                np.testing.assert_array_equal(rounded[63:66], [1.12, 10., 12.])
            if model.gamut:
                self.assertEqual(rounded[-1], .16)
            self.assertEqual(adjustments, {"input_midtones_nits": 10.1})
            model.to_unit(rounded)

        theta[full.WARP.start + 1] = -99.99
        rounded, adjustments = output_report.rounded_settings(model, theta)
        self.assertIn("warp_geometry_scale", adjustments)
        self.assertTrue(warp.certified(rounded[full.WARP]))

    def test_reject_duplicate_missing_and_nonfinite_starts(self):
        model = output_fit.MODELS["full-slope-rational-off"]
        records = [dict(start=index, initial_unit=point.tolist(), settings=model.DEFAULTS.tolist(),
                        reference_loss=1., jax_loss=1.) for index, point in enumerate(model.initial_points())]
        output_report.check_starts(model, records)
        for wrong in (records[:-1], records[:-1] + records[:1], records + records[:1],
                      [dict(records[0], reference_loss=np.nan), *records[1:]]):
            with self.assertRaises(ValueError):
                output_report.check_starts(model, wrong)

    def test_comparison_ranks_independent_replay_and_rounded_scores(self):
        reports = []
        for index, (variant, model) in enumerate(output_fit.MODELS.items()):
            loss = 40. - index
            records = [dict(start=start, reference_loss=loss + start) for start in range(64)]
            settings = dict(zip(model.NAMES, model.DEFAULTS.tolist(), strict=True))
            reports.append({
                "variant": variant, "target": "test", "target_sha256": "abc", "lattice": {},
                "source": "test", "fixed_settings": model.FIXED_SETTINGS, "tone": {}, "metric": {}, "ocio": {},
                "output": dict(family=model.family, gamut=model.gamut, limit_to_gamut=bool(model.gamut)),
                "best": dict(start=0, loss=loss, settings=settings, mean_delta_e=1., p95_delta_e=2., max_delta_e=3.),
                "rounded": dict(loss=100. + index, settings=settings), "reset": {},
                "off_grid": dict(uniform=dict(p95_delta_e=1.), gray_ramp=dict(p95_delta_e=2.)),
                "search": dict(control_order=list(model.NAMES), starts=records, start_count=64, design={},
                               replay_loss_quantiles=dict(median=loss + 31.5), terminations={}, converged=0,
                               cpu_usage=dict(wall_seconds=1.)),
            })
        with patch.object(output_report, "check_starts"):
            report = output_report.comparison(reports)
            self.assertEqual(report["total_starts"], 1280)
            self.assertEqual(report["continuous_winner"], reports[-1]["variant"])
            self.assertEqual(report["rounded_winner"], reports[0]["variant"])
            best = report["configurations"][0]
            self.assertEqual(best["paired_wins_over_off"], 64)
            self.assertEqual(best["median_paired_change_from_off"], -3.)
            self.assertIn("full-slope-chroma-rational-rec709", output_report.markdown(report))
            for wrong in (reports[1:], reports[1:] + reports[1:2], [dict(reports[0], target="other"), *reports[1:]]):
                with self.assertRaises(ValueError):
                    output_report.comparison(wrong)
