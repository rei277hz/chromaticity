"""Fit-only checks for the experimental controls, matched search and reporting."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np

from color_tools.grading_image_study.chart_io import write_xyz
from color_tools.perceptual_grade_lut_fit import (
    chart_weights, control_compact as compact, control_html, control_model as model,
    control_report as report, control_scores as scores, control_warp_report,
    control_search as search, full, full_search, linear, objective, stages, xyz,
)


class ControlsTest(unittest.TestCase):
    def test_reset_extras_preserve_the_existing_fit_forward_path(self):
        scene = np.array([[0., 0., 0.], [.001, .002, .003], [.18, .12, .15],
                          [.15, -.07, .06], [10., 20., 5.]])
        for mode in ("xyz", "aces"):
            theta = model.decode(model.initial_points(mode)[3], model.BASELINE.mask(mode))
            pixels, _ = report.evaluate(theta, scene, mode)
            if mode == "aces":
                expected = objective.compiled_shape(theta[:len(full.NAMES)], scene) @ linear.REC709_TO_XYZ_D65.T
            else:
                rgb = objective.scene(theta[:len(full.NAMES)], scene, limit_to_gamut=False)
                expected = rgb @ linear.AP1_TO_XYZ_D65.T
            np.testing.assert_allclose(pixels, expected, rtol=1e-9, atol=1e-10)

    def test_both_lifts_have_smooth_joins_and_positive_slope(self):
        middle = model.MID_GRAY
        self.assertTrue(45 < middle < 55)
        ja = np.linspace(-2 * middle, 2 * middle, 10001)
        np.testing.assert_array_equal(model.lift(ja, 0., 0.), ja)
        for toe, black, join in ((.25 * middle, 0., middle / 3.), (0., .45 * middle, middle / 2.)):
            mapped = np.asarray(model.lift(ja, toe, black))
            self.assertTrue(np.all(np.diff(mapped) > 0.))
            self.assertEqual(float(model.lift(0., toe, black)), black)
            outside = np.abs(ja) >= middle
            np.testing.assert_array_equal(mapped[outside], ja[outside])
            derivative = jax.grad(lambda v: model.lift(v, toe, black))
            for point in (-middle, -join, 0., join, middle):
                self.assertAlmostEqual(float(derivative(point - 1e-7)),
                                       float(derivative(point + 1e-7)), places=6)
        self.assertAlmostEqual(float(model.lift(middle / 4., 1., 0.)), middle / 4. + 1.)

    def test_retention_blends_chroma_and_scales_the_actual_displacement(self):
        chroma = np.linspace(0., 200., 1001)
        ab = np.stack((chroma, np.zeros_like(chroma)), axis=1)
        for height in (-120., -25., 0., 25., 120.):
            ja = np.full_like(chroma, height)
            inputs = np.column_stack((ja, ab))
            settings = [1.5, .4, .3]
            original = np.asarray(stages._shoulder(ja, ab, settings))
            for retention in (0., .35, 1.):
                values = np.asarray(stages._shoulder(ja, ab, settings, retention=retention))
                self.assertTrue(np.all(np.diff(values[:, 1]) > 0.))
                np.testing.assert_allclose(values[:, 1:], retention * ab + (1. - retention) * original[:, 1:])
                np.testing.assert_array_equal(values[0], inputs[0])
                if retention == 1.:
                    np.testing.assert_array_equal(values, inputs)
                if retention == 0.:
                    np.testing.assert_array_equal(values, original)
                if abs(height) == 120.:
                    np.testing.assert_allclose(abs(values[:, 0]) - abs(height),
                                               settings[2] * (values[:, 1] - chroma), atol=1.e-11)

    def test_matched_points_constraints_and_finite_gradient(self):
        scene = np.array([[.01, .008, .005], [.18, .18, .18], [-.2, .5, 1.5],
                          [0., 0., 0.], [1., .05, .03], [24., 12., 10.]])
        self.assertEqual(len({d.key for d in model.DESIGNS}), 12)
        for mode in ("aces", "xyz"):
            first = full_search.initial_points(chart_mode=mode, count=8)
            points = model.initial_points(mode)
            np.testing.assert_array_equal(points[:, :first.shape[1]], first)
            self.assertEqual(model.BASELINE.mask(mode).sum(), first.shape[1])
            for lightness in model.LIGHTNESS:
                tasks = search.jobs(mode, lightness)
                self.assertEqual(len(tasks), 32)
                for design, i, point in tasks:
                    active = design.mask(mode)
                    np.testing.assert_array_equal(point[active], points[i, active])
                    np.testing.assert_array_equal(point[~active], model.RESET_UNIT[~active])
                    loss, gradient = model.gradient(point, scene, scene, np.ones(len(scene)), active, mode=mode)
                    self.assertTrue(np.isfinite(loss) and np.all(np.isfinite(gradient)), (design, i))
                    np.testing.assert_array_equal(np.asarray(gradient)[~active], 0.)
                fit, _ = search.prepare_worker((scene, scene, np.ones(len(scene))), mode, tasks, max_iterations=1)
                record = fit(7)
                self.assertLessEqual(record["iterations"], 1)
                self.assertTrue(np.isfinite(record["jax_loss"]))
                self.assertEqual(len(record["best_unit"]), len(model.NAMES))


class CompactTest(unittest.TestCase):
    def test_curves_are_increasing_smooth_and_preserve_signed_gray_anchors(self):
        middle = compact.MID_GRAY
        ja = np.linspace(-2 * middle, 2 * middle, 8193)
        rows = np.column_stack((ja, np.ones_like(ja), -np.ones_like(ja)))
        for i, ceiling in enumerate(compact.SCALES[:3]):
            levels = np.zeros(3)
            levels[i] = ceiling
            for link in (-.8, 0., .8):
                result = np.asarray(compact.lift(rows, *levels, link))
                outside = np.abs(ja) >= middle
                np.testing.assert_array_equal(result[outside], rows[outside])
                self.assertGreaterEqual(np.min(np.diff(result[:, 0]) / np.diff(ja)), .1 - 1e-10)
                self.assertAlmostEqual(result[len(ja) // 2, 0], ceiling)
                self.assertTrue((result[:, 1] > 0.).all())
                np.testing.assert_array_equal(result[:, 1], -result[:, 2])
            derivative = jax.grad(lambda x: compact.lift(jax.numpy.array([x, 1., 2.]), *levels, 0.)[0])
            self.assertAlmostEqual(float(derivative(0.)), .1 if i == 2 else 1.)
            for point in np.arange(-1., 1.01, .25) * middle:
                self.assertAlmostEqual(float(derivative(point - 1e-7)),
                                       float(derivative(point + 1e-7)), places=6)

    def test_layout_omits_tonal_controls_and_preserves_black_level_fit(self):
        scene = np.array([[0., 0., 0.], [.002, .004, .001], [-.001, .05, .18], [4., .01, 1.]])
        self.assertTrue(set(compact.NAMES).isdisjoint(model.TONAL))
        self.assertEqual(len(compact.DESIGNS), 16)
        for mode, count in (("xyz", 59), ("aces", 66)):
            prior = model.Design("black", False, False)
            self.assertEqual(compact.BASELINE.mask(mode).sum(), count)
            old_points = model.initial_points(mode)[[0, 1, 4]]
            points = compact.initial_points(mode)
            self.assertEqual(points.shape, (3, len(compact.NAMES)))
            first = full_search.initial_points(chart_mode=mode, count=3)
            np.testing.assert_array_equal(points[:, :full.WARP.stop], first[:, :full.WARP.stop])
            for i in range(compact.STARTS):
                old_theta = model.decode(old_points[i], prior.mask(mode))
                old_pixels, _ = report.evaluate(old_theta, scene, mode)
                theta = compact.decode(points[i], compact.BASELINE.mask(mode))
                pixels, _ = report.evaluate(theta, scene, mode, compact, **compact.BASELINE.options())
                np.testing.assert_allclose(pixels, old_pixels, rtol=1e-10, atol=1e-10)
                expected = old_theta[model.NAMES.index("black_level")]
                for variant in compact.LIGHTNESS:
                    mask = compact.Design(variant, False, False).mask(mode)
                    current = compact.decode(points[i], mask)
                    self.assertAlmostEqual(float(current[-4:-1].sum()), float(expected))

    def test_training_masks_and_warp_exposure(self):
        from color_tools.perceptual_grade_lut_fit import warp

        scene = np.array([[0., 0., 0.], [.002, .008, .004], [.04, .12, 1.], [2., 1., .1]])
        settings = warp.DEFAULTS.copy()
        settings[:30:5] = -.5
        original = np.asarray(warp.apply(scene, settings))
        ja = np.asarray(warp.apply(scene, settings, ja_only=True))
        np.testing.assert_array_equal(original[:, 0], ja[:, 0])
        np.testing.assert_array_equal(ja[:, 1:], scene[:, 1:])
        self.assertTrue(np.any(original[:, 1:] != ja[:, 1:]))
        for mode in ("xyz", "aces"):
            for lightness in compact.LIGHTNESS:
                tasks = search.jobs(mode, lightness, compact)
                self.assertEqual(len(tasks), 12)
                for design, _, point in tasks:
                    mask = design.mask(mode)
                    value, gradient = compact.gradient(point, scene, scene, np.ones(len(scene)), mask,
                                                       mode=mode, **design.options())
                    self.assertTrue(np.isfinite(value) and np.all(np.isfinite(gradient)))
                    np.testing.assert_array_equal(np.asarray(gradient)[~mask], 0.)
            fit, _ = search.prepare_worker((scene, scene, np.ones(len(scene))), mode, tasks,
                                           model=compact, max_iterations=1)
            for index in (0, 3):
                record = fit(index)
                self.assertEqual(record["settings"][full.BLACK_INDEX], 0.)
                self.assertEqual(len(record["settings"]), len(compact.NAMES))


class StudyTest(unittest.TestCase):
    def test_both_stocks_have_distinct_labels_and_matching_exposures(self):
        labels = set()
        for stock in ("5219", "8547"):
            info = report.target_info(f"ev0-rgc-{stock}", "xyz")
            labels.add(control_html._target(info))
            self.assertEqual(info, {"stock": stock, "mode": "xyz", "exposure_ev": 0})
            for down, up, ev in (("ev0", "ev0", 0), ("evm1", "evp1", -1), ("evm2", "evp2", -2)):
                name = f"{down}-rgc-{stock}-{up}-rgc-2383fix"
                info = report.target_info(name, "aces")
                labels.add(control_html._target(info))
                self.assertEqual(info, {"stock": stock, "mode": "aces", "exposure_ev": ev})
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    report.target_info(name, "xyz")
        self.assertEqual(len(labels), 8)
        self.assertIn("8547 + 2383 EV−2", labels)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            report.target_info("evm1-rgc-8547-evp2-rgc-2383fix", "aces")

    def test_small_forward_report_and_rejecting_stale_trials(self):
        for study, name in (("control", "ev0-rgc-5219"), ("compact", "ev0-rgc-8547"),
                            ("density", "ev0-rgc-8547"), ("warp-tone", "ev0-rgc-5219")):
            with self.subTest(study=study):
                self._small_forward_report(study, name, search.STUDIES[study])

    def _small_forward_report(self, study, name, model):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            grade = directory / (name + ".exr")
            pixels = np.linspace(0., .25, 16)[:, None] * xyz.WHITE
            write_xyz(grade, pixels * .9, 4)
            source = xyz.Chart(pixels, np.zeros(16, dtype=np.uint8), np.arange(16) % 2 == 0,
                               ("neutral_ramp",), 4, "chart")
            profile = {"weights_sha256": "profile", "mean_nearest_delta_e": {"fit": 1., "holdout": 1.}}
            weights = np.full(16, 1. / 8.)
            groups = scores.source_groups(source)
            parents = ["minimal-off", "independent-flat"] if study == "density" else None
            extra = model.followup(parents) if parents else {}
            options = {"followup": directory, "batches": extra} if parents else {}
            batches = {**extra, **search.batches(model)}
            designs = [d for batch in batches.values() for d in batch]
            for lightness in batches:
                tasks = search.jobs("xyz", lightness, model, groups=batches)
                records = [{"design": d.key, "start": i, "initial_unit": p.tolist(),
                            "settings": model.RESET.tolist(), "best_unit": model.RESET_UNIT.tolist(),
                            "termination": "test", "iterations": 1} for d, i, p in tasks]
                if study == "warp-tone":
                    for record, (design, _, _) in zip(records, tasks, strict=True):
                        reset = model.start(design, "xyz", model.RESET_UNIT)
                        record["best_unit"] = reset.tolist()
                        record["settings"][full.WARP] = design.warp_values(reset).tolist()
                data = {
                    "target": grade.name, "mode": "xyz", "chart_sha256": source.digest,
                    "target_sha256": sha256(grade.read_bytes()).hexdigest(),
                    "controls": search.names(model, tasks[0][0]), "seed": full_search.SEED, "start_count": model.STARTS,
                    "max_iterations": full_search.MAX_ITERATIONS, "weights_sha256": "profile",
                    "designs": {d.key: asdict(d) for d, _, _ in tasks}, "lightness": lightness,
                    "records": records, "cpu_usage": {},
                }
                path = directory / f"{name}-{lightness}.json"
                path.write_text(json.dumps(data))
            output = directory / "report"
            target = report.score_target(directory, output, grade, "xyz", source, weights, profile,
                                         groups, model, **options)
            targets = {name: target}
            ramp = target["holdout_ramp_ucs"]
            np.testing.assert_array_equal(ramp["source_y"], pixels[source.holdout, 1])
            self.assertEqual(len(ramp["fitted"]), len(designs))
            self.assertEqual(len(ramp["target"]), 8)
            self.assertEqual(len(list(output.rglob("fitted.exr"))), len(designs))
            self.assertEqual(len(list(output.rglob("residuals.npy"))), len(designs))
            summary = {
                "targets": targets, "weights": profile, "dataset": "shadow",
                "study": study, "baseline": model.BASELINE.key,
                "search": {"start_count": model.STARTS, "max_iterations": full_search.MAX_ITERATIONS},
                "designs": {d.key: asdict(d) for d in designs},
                "ranking": scores.rank(targets, model, designs), "factors": scores.comparisons(targets, model, parents),
                "contributions": scores.contributions(targets, model.BASELINE.key),
                "stock_holdout": scores.stock_errors(targets),
                "coverage": scores.coverage(source, weights, groups),
            }
            if parents:
                report.density_summary(summary, {"parents": parents, "criterion": "Test"})
                self.assertEqual(len(summary["ranking"]), 30)
                self.assertEqual(summary["finalists"]["simplest_within_5pct"], "minimal-off-simple")
                self.assertEqual(len(summary["factors"]["Link Warp axes"]["pairs"]), 8)
                self.assertEqual(len(summary["factors"]["Remove the shoulder"]["pairs"]), 1)
                moves = {m["name"]: m["samples"] for m in summary["sweeps"]["moves"]}
                self.assertEqual(len(moves), 12)
                for row in moves["Linked Radial Density"]:
                    self.assertAlmostEqual(row[0]["brightness"], moves["Linked Hue"][8][0]["brightness"])
                    self.assertAlmostEqual(row[0]["hue"], moves["Linked Hue"][8][0]["hue"])
                self.assertAlmostEqual(moves["Linked Hue"][-1][0]["hue"] - moves["Linked Hue"][0][0]["hue"], 60.)
                self.assertEqual(len(summary["sweeps"]["colors"]), 8)
                self.assertEqual(summary["ranking"][0]["omit_start_pct"], [0., 0., 0.])
            if study == "warp-tone":
                summary["search"]["fixed"] = dict(full.FIXED_SETTINGS)
                report.summarize_starts(summary)
                control_warp_report.summarize(summary)
                self.assertNotIn("tone_hk_influence", summary["search"]["fixed"])
                self.assertEqual(len(summary["driver_changes"]), 15)
                self.assertEqual(len(summary["hue_sweeps"]["moves"]), 15)
                self.assertEqual(len(target["designs"]["anchor-hk-hk"]["winner"]["switched"]), 3)
                for move in summary["hue_sweeps"]["moves"]:
                    self.assertIn(0., move["steps"])
                    for output, rate, gain, ja, brightness in map(np.array, move["samples"]):
                        self.assertAlmostEqual(output[-1] - output[0], 360., places=5)
                        self.assertTrue(np.all(rate > 0.) and np.all(gain > 0.))
                        if move["name"] != "Exposure":
                            np.testing.assert_allclose(brightness, brightness[0])
            json.dumps(summary, allow_nan=False)
            for part in scores.PARTS:
                base = summary["contributions"][part][model.BASELINE.key]
                self.assertAlmostEqual(sum(base[k] for k in ("lightness", "chroma", "hue")), 100.)
            page = control_html.page(summary)
            self.assertIn("Dark near-neutrals", page)
            self.assertIn("Held-out D65 ramp", page)
            self.assertIn("Excl. black Δ", page)
            self.assertIn(f"{model.STARTS} starts per fit", page)
            self.assertIn(f'data-base="{model.BASELINE.key}"', page)
            self.assertIn(f"{target['stock']} XYZ", page)
            self.assertNotIn("Holdout errors by film stock", page)
            if study == "warp-tone":
                self.assertIn("Switching Tone and Follow", page)
                self.assertIn("Explore the hue circle", page)
                self.assertIn("warp_midpoint_density_0", page)
            if parents:
                self.assertIn("Compare individual moves", page)
                self.assertIn("Radial Density only", page)
                self.assertIn("Training selected", page)
            if study == "compact":
                targets["ev0-rgc-5219"] = dict(target, stock="5219", name="ev0-rgc-5219.exr")
                summary.update(stock_holdout=scores.stock_errors(targets), ranking=scores.rank(targets, model))
                page = control_html.page(summary)
                self.assertIn("Holdout errors by film stock", page)
                for stock in ("5219", "8547"):
                    self.assertIn(stock + " mean", page)
                    self.assertIn(stock + " share", page)
                self.assertEqual(page.count("data-design="), len(model.DESIGNS))
            self.assertEqual(summary["ranking"][0]["mean_change_pct"]["holdout_excluding_black"], 0.)
            if study == "control":
                target["holdout_ramp_ucs"] = None
                summary["dataset"] = "original"
                self.assertNotIn("Held-out D65 ramp", control_html.page(summary))
            data["records"][0]["initial_unit"][0] = .123
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Unmatched initial"):
                report.load_records(directory, grade, "xyz", source, profile, model)
            with self.assertRaisesRegex(ValueError, "mismatched weights"):
                report.load_records(directory, grade, "xyz", source, {"weights_sha256": "old"}, model)

    def test_profiles_and_shadow_coverage(self):
        for dataset in ("ORIGINAL", "SHADOW"):
            source = xyz.load_chart(os.environ[dataset + "_CHART"])
            weights, profile = chart_weights.load_profile(os.environ[dataset + "_PROFILE"], source)
            self.assertEqual(profile["photo_count"], 26)
            groups = scores.source_groups(source)
            coverage = scores.coverage(source, weights, groups)
            for part, mask in zip(scores.PARTS, source.halves(), strict=True):
                self.assertAlmostEqual(weights[mask].sum(), 1.)
                if dataset == "SHADOW":
                    self.assertGreater(coverage[part]["effective_samples"], 1000)
                    self.assertGreater(coverage[part]["groups"]["Dark near-neutrals"]["supported"], 1000)
            if dataset == "SHADOW":
                self.assertEqual(int(groups["Exact black"].sum()), 1)
                self.assertTrue(source.holdout[groups["Exact black"]].item())
                with self.assertRaisesRegex(ValueError, "source chart"):
                    chart_weights.load_profile(os.environ["ORIGINAL_PROFILE"], source)
                scene = source.pixels[::127] @ linear.XYZ_D65_TO_AP1.T
                for mode in ("xyz", "aces"):
                    pixels, coords = report.evaluate(model.RESET, scene, mode)
                    self.assertTrue(np.isfinite(pixels).all() and np.isfinite(coords).all())

    def test_squared_error_decomposition_and_no_mass(self):
        target = np.array([[0., 3., 0.], [5., 0., 0.]])
        summary = scores.errors(target, np.array([[1., 0., 4.], [6., 0., 1.]]), np.array([1., 0.]))
        self.assertIsNone(summary(np.array([False, True])))
        stats = summary(np.array([True, True]))
        self.assertEqual(stats["loss"], 26.)
        self.assertEqual(stats["mean_dj"], 1.)
        self.assertEqual(stats["mean_dc"], 1.)
        self.assertAlmostEqual(stats["loss_fractions"]["hue"], 24. / 26.)

    def test_holdout_sensitivity_removes_only_exact_black_and_renormalizes(self):
        target = np.zeros((4, 3))
        source = xyz.Chart(target, np.zeros(4, dtype=np.uint8), np.array([False, False, True, True]),
                           ("test",), 2, "chart")
        fitted = np.array([[0., 1., 0.], [0., 2., 0.], [0., 20., 0.], [0., 3., 0.]])
        groups = {"Exact black": np.array([False, False, True, False])}
        result = scores.breakdown(source, np.array([.5, .5, .1, .9]), groups, target, fitted)
        self.assertNotIn("excluding_black", result["fit"])
        self.assertAlmostEqual(result["holdout"]["loss"], 48.1)
        self.assertAlmostEqual(result["holdout"]["excluding_black"]["loss"], 9.)

    def test_ranking_uses_equal_weight_and_selection_uses_fit_only(self):
        def record(fit, hold):
            return {"fit": {"loss": fit}, "holdout": {"loss": hold}}

        reset = record(3., .01)
        alternative = record(1., 4.)
        self.assertIs(report.select(reset, [alternative]), alternative)
        self.assertIs(report.select(reset, [record(5., .001)]), reset)
        targets = {}
        for name, base, ratio in (("a", 10., .5), ("b", 100., 1.25)):
            designs = {}
            for design in model.DESIGNS:
                row = record(1., base if design.tonal else base * ratio)
                designs[design.key] = {"winner": row, "starts": [row] * 8}
            targets[name] = {"designs": designs, "stock": name}
        ranked = scores.rank(targets)
        self.assertAlmostEqual(ranked[0]["mean_change_pct"]["holdout"], -12.5)
        self.assertEqual(ranked[0]["regressions"], ["b"])
        self.assertAlmostEqual(ranked[0]["stock_change_pct"]["a"]["holdout"], -50.)
        self.assertAlmostEqual(ranked[0]["stock_change_pct"]["b"]["holdout"], 25.)
        factors = scores.comparisons(targets)
        self.assertEqual(factors["Remove tonal chroma"]["summary"]["holdout"]["wins"], 6)
        self.assertEqual(factors["Add Toe Lift"]["summary"]["holdout"]["start_total"], 64)
        json.dumps([ranked, factors], allow_nan=False)

    def test_stock_breakdown_averages_grade_shares_and_preserves_bias_direction(self):
        def target(stock, share, bias):
            group = {"loss_share": share, "mean_delta_e": abs(bias), "mean_dj": bias, "mean_dc": -bias}
            holdout = {"groups": {"blue": group, "unsupported": None}}
            return {"stock": stock, "designs": {"test": {"winner": {"holdout": holdout}}}}

        summary = scores.stock_errors({
            "a": target("5219", .1, -1.), "b": target("5219", .3, 3.),
            "c": target("8547", .7, -4.),
        })
        self.assertEqual(summary["5219"]["test"], {
            "blue": {"loss_share": .2, "mean_delta_e": 2., "mean_dj": 1., "mean_dc": -1.},
        })
        self.assertEqual(summary["8547"]["test"]["blue"]["mean_dj"], -4.)


if __name__ == "__main__":
    unittest.main()
