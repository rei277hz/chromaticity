from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    contribution_design as design, contribution_model as model, contribution_report as report,
    contribution_scores as scores, contribution_search as search, cube, full, full_search, linear,
    metric, objective, oracle, tone, warp,
)


class ContributionTests(unittest.TestCase):
    def test_family_coverage_and_schedule(self):
        names = [name for family in design.FAMILIES.values() for name in family]
        self.assertCountEqual(names, full.NAMES)
        stages_, omitted, studies = design.experiments()
        self.assertEqual(len(stages_), 64)
        self.assertEqual(stages_[63].degrees, 65)
        self.assertEqual(omitted[design.NITS].degrees, 62)
        self.assertEqual(len(studies["Saturation"][1]), 4)
        configs = design.configurations()
        self.assertEqual(len(configs), 97)
        self.assertEqual(len(configs), len({c.key for c in configs}))
        tasks = list(search.jobs(configs))
        self.assertEqual(len(tasks), 4 * (len(configs) - 1) + 1)
        self.assertEqual([c for c, _ in tasks[:len(configs)]], configs)
        self.assertEqual([label for c, label in tasks if c == stages_[63]], list(design.STARTS))
        self.assertEqual(studies["Exposure and tone (common scale)"][1][0].degrees,
                         omitted[design.EXPOSURE].degrees - 1)
        self.assertEqual(studies["Hue exposure and slope (tied exposures)"][1][3].degrees, 60)
        self.assertEqual(studies["Source white and Adaptance (gate 1)"][1][0],
                         studies["Source white and Adaptance"][1][0])
        self.assertFalse(studies["Source white and Adaptance (gate 1)"][1][3].contains(
            studies["Source white and Adaptance (gate 0.25)"][1][3]))

    def test_feasible_starts_native_freezes_and_derivatives(self):
        sequence = full_search.initial_points()
        stage_rows, omitted, studies = design.experiments()
        for config in (stage_rows[1], stage_rows[2], stage_rows[32], omitted[design.RADIAL],
                       omitted[design.SPREAD], studies["Hue exposure and slope (tied exposures)"][1][3],
                       studies["Exposure and tone (common scale)"][1][0],
                       studies["Source white and Adaptance (gate 1)"][1][3]):
            params = model.policy(config)
            starts = model.projected_starts(config, sequence)
            self.assertEqual(len({tuple(z) for _, z in starts.values()}), 4)
            for _, z in starts.values():
                theta = np.asarray(model.native_settings(z, *params))
                native_warp = model.warp_from_unit(z, *params[:3], np)
                self.assertTrue(warp.certified(native_warp))
                np.testing.assert_allclose(theta[full.WARP], native_warp, atol=1e-13)
                full.to_unit(theta)
                active, fixed, _, _ = params
                np.testing.assert_array_equal(theta[~active], fixed[~active])
                if config.tied_exposure:
                    np.testing.assert_array_equal(theta[model.WARP_STOPS], theta[model.WARP_STOPS[0]])
            _, z = starts["local"]
            derivative = jax.grad(lambda u: model.decode(u, *params).sum())(z)
            np.testing.assert_array_equal(np.asarray(derivative)[~params[0]], 0.)
        # A warm start collapses to reset when only Warp is adjustable.
        self.assertNotEqual(model.projected_starts(stage_rows[2], sequence)["warm"][0], 1)

    def test_constrained_tone_shape_preserves_two_degrees(self):
        rng = np.random.default_rng(67)
        corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        for z in np.vstack([corners, rng.random((16, 2))]):
            nits = np.asarray(model._shape_nits(z))
            self.assertTrue((np.diff(tone.input_nits(nits)) > 0.).all())
            bound = slice(tone.BLACK_INDEX)
            self.assertTrue((nits >= tone.LOWER[bound]).all() and (nits <= tone.UPPER[bound]).all())
            self.assertAlmostEqual(np.log(nits / tone.DEFAULTS[bound]).mean(), 0., places=12)
            np.testing.assert_allclose(model._shape_nits(model._shape_unit(nits)), nits, rtol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(jax.jacfwd(model._shape_nits)(np.array([.3, .6]))), 2)

    def test_full_mask_reproduces_fit_objective_and_masked_gradient(self):
        scene = linear.cineon_to_ap1(cube.coordinates(3))
        target = oracle.replay(model.REFERENCE, scene)[1]
        weights = np.arange(1., len(scene) + 1)
        z = full_search.initial_points()[2]
        params = model.policy(design.Configuration())
        native_warp = model.warp_from_unit(z, *params[:3], np)
        value, grad = model.value_gradient(z, scene, target, weights, *params, native_warp)
        ordinary, ordinary_grad = objective.unit_value_gradient(z, scene, target, weights)
        np.testing.assert_allclose(value, ordinary, atol=1e-9)
        np.testing.assert_allclose(grad, ordinary_grad, rtol=1e-7, atol=1e-6)
        params = model.policy(design.Configuration(design.ALL - {design.SPREAD, design.SLOPE}))
        native_warp = model.warp_from_unit(z, *params[:3], np)
        native_warp[0] += .05
        value, grad = model.value_gradient(z, scene, target, weights, *params, native_warp)
        theta = np.array(model.native_settings(z, *params), copy=True)
        theta[full.WARP] = native_warp
        np.testing.assert_allclose(value, objective.loss(theta, scene, target, weights), atol=1e-8)
        np.testing.assert_array_equal(np.asarray(grad)[~params[0]], 0.)

    def test_encoded_tetrahedral_interpolation_and_sampling(self):
        points, ramp = scores.off_grid(33)
        self.assertEqual(len(points), 32**3)
        self.assertEqual(len(np.unique((points * 32).astype(int), axis=0)), len(points))
        self.assertTrue(np.all(points * 32 != np.floor(points * 32)))
        np.testing.assert_array_equal(points, scores.off_grid(33)[0])
        self.assertTrue(np.all(ramp * 32 != np.floor(ramp * 32)))
        # Only the 111 corner contributes to the second channel in every tetrahedron.
        grid = cube.coordinates(2)
        rows = np.column_stack((grid[:, 0], grid.prod(axis=1), grid[:, 2]))
        xyz = np.array([[.8, .5, .2], [.3, .1, .7], [.25, .25, .25], [1., 1., 1.]])
        expected_codes = np.column_stack((xyz[:, 0], xyz.min(axis=1), xyz[:, 2]))
        np.testing.assert_allclose(scores.target_at(rows, xyz), metric.reference_ucs(expected_codes**2.4))

    def test_shared_credit_and_start_sensitivity(self):
        # Each of two stages can supply all seven units of improvement on its own.
        losses = {0: 10., 1: 3., 2: 3., 3: 3.}
        np.testing.assert_equal(report.shapley(losses), [3.5, 3.5])
        self.assertAlmostEqual(sum(report.shapley(losses)), losses[0] - losses[3])
        configs = {i: design.Configuration(frozenset(list(design.FAMILIES)[:i])) for i in range(4)}
        best = {c.key: {"reference_loss": losses[i]} for i, c in configs.items()}
        alternate = {**best, configs[0].key: {"reference_loss": 11.}}
        result = report.comparisons(("a", "b"), configs, best, losses[3], {"local": alternate})
        self.assertEqual(result["interactions"][0]["joint_excess"], 7.)
        self.assertEqual(result["marginals"][0]["leave_one_start_out"]["local"], 8.)
        self.assertEqual(result["marginals"][1]["cost"], 0.)
        records = {"fit": [{"start": s, "reference_loss": v} for s, v in zip(design.STARTS, (3, 2, 1, 4))],
                   "locked": [{"start": None, "reference_loss": 7}]}
        self.assertEqual(report.winners(records, "local")["fit"]["start"], "warm")
        self.assertIsNone(report.winners(records, "reset")["locked"]["start"])

    def test_warp_radial_spread_alone_is_not_isotropic(self):
        theta = model.REFERENCE.copy()
        both = theta.copy()
        radial = theta.copy()
        for family in (design.RADIAL, "Warp Perpendicular Spread"):
            idx = [full.NAMES.index(name) for name in design.FAMILIES[family]]
            both[idx] = 5.
            if family == design.RADIAL:
                radial[idx] = 5.
        # The first chart ray lies between sector anchors.
        opened = np.array([[40., 10., 10.*np.sqrt(3.)], [40., 0., -10.]])
        expected = opened * [1., 1.05, 1.05]
        np.testing.assert_allclose(warp.reference_apply(opened, both[full.WARP]), expected, atol=1e-12)
        self.assertGreater(np.linalg.norm(warp.reference_apply(opened, radial[full.WARP])[0] - expected[0]), .01)

    def test_report_rejects_legacy_control_schema(self):
        path = Path("unused.cube")
        order = list(full.NAMES)
        for fits in ({}, {"control_order": order},
                     {"control_order": [*order, "saturation_gain"], "fixed_settings": full.FIXED_SETTINGS},
                     {"control_order": order[::-1], "fixed_settings": full.FIXED_SETTINGS},
                     {"control_order": order, "fixed_settings": {**full.FIXED_SETTINGS, "input_white_nits": 200.}}):
            with self.subTest(fits=fits), self.assertRaisesRegex(ValueError, "control order or fixed settings"):
                report.report(path, fits)

    def test_historical_comparison_requires_matching_provenance(self):
        provenance = {"target_sha256": "target", "profile": {"weights_sha256": "profile"},
                      "ocio": {"version": "2.5.0"}, "metric": "squared UCS", "off_grid": {"seed": 7}}
        baseline = {**provenance, "report_sha256": "report", "full": {"loss": 10., "regions": {"J<25": 3.}},
                    "gain_locked": {"loss": 11.}}
        current = {"scores": {"regions": {"J<25": {"count": 48, "p95_delta_e": 4.}}}}
        comparison = report.compare_history(provenance, current, baseline)
        self.assertEqual(comparison["regional_p95"]["J<25"],
                         {"count": 48, "historical_p95_delta_e": 3., "p95_delta_e": 4., "change": 1.})
        self.assertEqual(comparison["gain_locked"]["loss"], 11.)
        for key in provenance:
            mismatch = report.compare_history(provenance, current, {**baseline, key: "different"})
            self.assertEqual(mismatch, {"report_sha256": "report", "mismatched_provenance": [key]})

    def test_report_includes_all_masks_ranks_and_unavailable_frozen_recipes(self):
        records = {}
        for config in design.configurations():
            fixed = model.policy(config)[1].tolist()
            labels = design.STARTS if config.degrees else (None,)
            records[config.key] = [{"start": label, "settings": fixed,
                                    "reference_loss": 100. - config.degrees + i / 10}
                                   for i, label in enumerate(labels)]
        target = np.array([[25., 2., 0.], [50., -15., 2.]])
        summary = scores.summarize(target, target)
        off_grid = {"uniform": summary, "gray_ramp": summary, "gray_by_lightness": [summary] * 4,
                    "regions": {name: scores.summarize(target[mask], target[mask])
                                for name, mask in scores.regions(target).items()}}
        def freeze(settings, config, *_):
            if design.RADIAL not in config.families:
                return {"loss": None, "reason": "uncertified Warp after freezing"}
            return {"loss": 105.}

        profile = report.load_worker_profile(None)[1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.cube"
            path.write_bytes(b"test scoring data")
            data = {"target_sha256": sha256(path.read_bytes()).hexdigest(), "profile": profile,
                    "control_order": list(full.NAMES), "fixed_settings": full.FIXED_SETTINGS,
                    "workers": [[0]], "elapsed_seconds": 1., "records": records}
            with (patch.object(report.optimizer, "inputs", return_value=(target, target)),
                  patch.object(scores, "scorer", return_value=lambda _: off_grid),
                  patch.object(report, "freeze_loss", side_effect=freeze)):
                result = report.report(path, data)
        self.assertEqual(len(result["stage_coalitions"]), 64)
        self.assertEqual(len(result["family_knockouts"]), len(design.FAMILIES))
        self.assertEqual(len(result["leave_one_start_out"]), 4)
        self.assertEqual(len(result["substitutions"]["Saturation"]["marginals"]), 4)
        self.assertAlmostEqual(sum(row["shapley"] for row in result["stages"]), len(full.NAMES))
        self.assertIn("uncertified", report.markdown(result))
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
