import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import full, output_fit, output_report, warp


class OutputReportTests(unittest.TestCase):
    def test_slider_rounding_and_certificate(self):
        for model in output_fit.MODELS.values():
            theta = model.DEFAULTS.copy()
            theta[9:14] = [10.011, 10.017, 503.758, .2544, -.853]
            theta[60:65] = [.232, 2.569, .431 if model.focus else -.151, 10.5, 11.5]
            if model.focus:
                theta[65:] = [.851, *([35.1 if model.direct else -35.1] * 6)]
            rounded, adjustments = output_report.rounded_settings(model, theta)
            np.testing.assert_array_equal(rounded[9:14], [10.01, 10.1, 503.8, .254, -1.])
            np.testing.assert_array_equal(rounded[60:65], [.23, 2.57, .43 if model.focus else -.15, 10., 12.])
            if model.focus:
                np.testing.assert_array_equal(rounded[65:], [.85, *([35. if model.direct else -35.] * 6)])
            self.assertEqual(adjustments, {"input_midtones_nits": 10.1})
            model.to_unit(rounded)

        theta[full.WARP.start + 1] = -99.99
        rounded, adjustments = output_report.rounded_settings(model, theta)
        self.assertIn("warp_geometry_scale", adjustments)
        self.assertTrue(warp.certified(rounded[full.WARP]))

    def test_rounded_pair_repairs_only_the_slope(self):
        for model in output_fit.MODELS.values():
            theta = model.DEFAULTS.copy()
            sign = 1. if model.focus else -1.
            theta[60], theta[62] = 1.49, sign * .604
            # 1.49 × 0.604 is legal and rounds down. The next legal example rounds up.
            _, repairs = output_report.rounded_settings(model, theta)
            self.assertFalse(repairs)
            theta[60], theta[62] = 1.48, sign * .608
            model.to_unit(theta)
            rounded, repairs = output_report.rounded_settings(model, theta)
            self.assertEqual(rounded[60], 1.48)
            self.assertEqual(rounded[62], sign * .6)
            self.assertEqual(repairs, {model.NAMES[62]: sign * .6})

    def test_slope_as_focus_and_extra_range_replays(self):
        slope = output_fit.MODELS[output_fit.BASELINE]
        focus = output_fit.MODELS[output_fit.FOCUS]
        scene = np.array([[.1, .25, .5], [1., .75, .25], [1., .1, 2.]])
        theta = slope.DEFAULTS.copy()
        for m in (-1., -.4, 0., .25, 1.):
            theta[62] = m
            translated = output_report.equivalent_focus(theta)
            np.testing.assert_array_equal(slope.reference_guarded_ap1(scene, theta),
                                          focus.reference_guarded_ap1(scene, translated))
            direct = output_report.equivalent_focus(theta, direct=True)
            if m < 0.:
                self.assertIsNone(direct)
            else:
                np.testing.assert_array_equal(slope.reference_guarded_ap1(scene, theta),
                                              output_fit.MODELS[output_fit.DIRECT].reference_guarded_ap1(scene, direct))
        translated[62] = .7
        data = output_report.steering_diagnostics(focus, translated, scene, np.zeros_like(scene), np.ones(3), 0.)
        self.assertEqual(data["opposite_hue_rms_ja"], 0.)
        self.assertGreater(data["removed_chroma_share_over_040"], 0.)
        self.assertGreater(data["removed_chroma_share_over_045"], 0.)
        self.assertTrue(np.isfinite(data["capped_loss_040"]))
        self.assertTrue(np.isfinite(data["capped_loss_045"]))
        self.assertTrue(np.isfinite(data["black_focus_loss"]))

    def test_reject_duplicate_missing_and_nonfinite_starts(self):
        model = output_fit.MODELS[output_fit.BASELINE]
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
                "output": dict(family=model.family, gamut=model.gamut, limit_to_gamut=False),
                "best": dict(bound_hits={}, start=0, loss=loss, settings=settings, mean_delta_e=1., p95_delta_e=2., max_delta_e=3.),
                "rounded": dict(loss=100. + index, settings=settings, adjustments={}), "reset": {},
                "steering": {key: dict(equivalent_focus_loss=loss, equivalent_direct_focus_loss=loss, slope_control=.75,
                                       capped_loss_040=loss, capped_loss_045=loss, black_focus_loss=loss,
                                       removed_chroma_share_over_045=.2,
                                       removed_chroma_share_over_040=.3, opposite_hue_rms_ja=.4)
                             for key in ("best", "rounded")},
                "off_grid": dict(uniform=dict(p95_delta_e=1.), gray_ramp=dict(p95_delta_e=2.)),
                "search": dict(control_order=list(model.NAMES), starts=records, start_count=64, design={},
                               replay_loss_quantiles=dict(median=loss + 31.5), terminations={}, converged=0,
                               cpu_usage=dict(wall_seconds=1.)),
            })
        with patch.object(output_report, "check_starts"):
            report = output_report.comparison(reports)
            self.assertEqual(report["total_starts"], 192)
            self.assertEqual(report["continuous_winner"], reports[-1]["variant"])
            self.assertEqual(report["rounded_winner"], reports[0]["variant"])
            self.assertEqual(len(report["pairs"]), 3)
            for pair in report["pairs"]:
                self.assertEqual((pair["first_wins"], pair["second_wins"], pair["ties"]), (0, 64, 0))
            self.assertEqual(report["pairs"][1]["median_paired_change"], 2.)
            self.assertIn(output_fit.FOCUS, output_report.markdown(report))
            for wrong in (reports[1:], reports[1:] + reports[1:2], [dict(reports[0], target="other"), *reports[1:]]):
                with self.assertRaises(ValueError):
                    output_report.comparison(wrong)
