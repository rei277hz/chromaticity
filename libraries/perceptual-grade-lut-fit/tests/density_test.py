"""Fit-only Density, shoulder, print response and three-start search checks."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_compact as compact, control_density as density, control_report as report,
    control_scores as scores, control_search as search, control_trials as trials, full, tone, warp,
)


def magnitude(rows):
    return np.sqrt(rows[..., 0]**2 + tone.HK * np.linalg.norm(rows[..., 1:], axis=-1))


class DensityTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[0., 0., 0.], [-70., 0., 0.], [90., 0., 0.], [0., 3., -14.],
                              [-50., 3., 40.], [50., 3., 40.], [2., 18., -5.], [150., -12., 3.]])
        self.scene = np.array([[0., 0., 0.], [.002, .008, .004], [-.04, .12, 1.], [2., 1., .1]])

    def test_training_selection_equal_weight_and_simpler_near_tie(self):
        grades = {name: {d.key: base for d in density.DESIGNS}
                  for name, base in (("easy", 1.), ("hard", 100.))}
        grades["easy"].update({"minimal-slope": .8, "minimal-off": .81, "density-slope": .6})
        grades["hard"]["blend-flat"] = 70.
        chosen = trials.select_parents(grades)
        self.assertEqual(chosen["parents"], ["minimal-off", "density-slope"])
        grades["hard"]["minimal-off"] = 102.
        self.assertEqual(trials.select_parents(grades)["parents"][0], "minimal-slope")

    def test_overlap_counts_shared_effect_without_requiring_independent_columns(self):
        alternatives = np.array([[1., -2.], [0., 0.], [0., 0.]])
        self.assertEqual(scores.projected_share(np.array([1., 0., 0.]), alternatives), 1.)
        self.assertEqual(scores.projected_share(np.array([1., 1., 0.]), alternatives), .5)
        self.assertIsNone(scores.projected_share(np.zeros(3), alternatives))
        for mode in ("xyz", "aces"):
            design = density.Design("independent", "slope", True, True)
            point = density.start(design, mode, density.initial_points(mode)[-1])
            theta = density.decode(point, design.mask(mode))
            measures = report.overlap(theta, design, self.scene, mode, np.ones(len(self.scene)))
            self.assertEqual(len(measures["vertical_from_radial"]), 6)
            self.assertTrue(0. <= measures["slope_from_radial"] <= measures["slope_from_warp"] + 1.e-9)

    def test_signed_rotation_skips_gray_and_wraps(self):
        def colors(degrees):
            h = np.deg2rad(degrees)
            return np.column_stack((np.zeros(3), 2. * np.cos(h), 2. * np.sin(h)))

        before = colors([359., 4., 10.])
        before[-1] = 0.
        angles = scores.hue_difference(before, colors([1., 359., 190.]))
        stats = scores.hue_stats(angles, np.array([.4, .2, .4]))
        self.assertAlmostEqual(stats["mean_deg"], -1. / 3.)
        self.assertAlmostEqual(stats["mean_abs_deg"], 3.)
        self.assertAlmostEqual(stats["mass"], .6)
        design = density.Design("minimal", "print", True)
        theta = density.RESET.copy()
        weights = np.ones(len(self.scene))
        self.assertEqual(report.print_shift(theta, self.scene, design, weights)["mean_abs_deg"], 0.)
        theta[-1] = 1.
        self.assertGreater(report.print_shift(theta, self.scene, design, weights)["mean_abs_deg"], 0.)

    def test_vertical_density_sign_blend_and_hue(self):
        ctrl = warp.DEFAULTS.copy()
        ctrl[:30:5] = -.5
        moved = np.asarray(density.warp_density(self.rows, ctrl, 0., radial=False, density=True))
        np.testing.assert_allclose(magnitude(moved), magnitude(self.rows), rtol=1e-12)
        np.testing.assert_array_equal(moved[:3], self.rows[:3])
        np.testing.assert_allclose(moved[3], self.rows[3])
        np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(self.rows[:, 0]))
        self.assertTrue((abs(moved[4:, 0]) < abs(self.rows[4:, 0])).all())
        self.assertTrue((np.linalg.norm(moved[4:, 1:], axis=1) >
                         np.linalg.norm(self.rows[4:, 1:], axis=1)).all())
        np.testing.assert_allclose(moved[:, 1] * self.rows[:, 2], moved[:, 2] * self.rows[:, 1])
        for mix, expected in ((0., warp.apply(self.rows, ctrl)), (1., moved)):
            result = density.warp_density(self.rows, ctrl, mix, radial=False, density=False)
            np.testing.assert_allclose(result, expected, rtol=1e-12)
        # A continuous hue ramp across the wrap has no discontinuity in either endpoint.
        ctrl[:30:5] = np.linspace(-.5, .5, 6)
        for angle in [0., 30., 330.]:
            h = np.deg2rad(angle + np.array([-1e-7, 1e-7]))
            points = np.column_stack(([50., 50.], 40. * np.cos(h), 40. * np.sin(h)))
            x, y = density.warp_density(points, ctrl, .5, radial=False, density=False)
            np.testing.assert_allclose(x, y, atol=1.e-6)

    def test_radial_and_auto_shoulder_conserve_brightness(self):
        ctrl = warp.DEFAULTS.copy()
        ctrl[1:30:5] = 100.
        ctrl[3:30:5] = 100.
        mapped = np.asarray(density.warp_density(self.rows, ctrl, 0., radial=True, density=False))
        np.testing.assert_allclose(magnitude(mapped), magnitude(self.rows))
        np.testing.assert_allclose(mapped[4:, 1:] / mapped[4:, :1],
                                   2. * self.rows[4:, 1:] / self.rows[4:, :1])
        for knee in (0., .65, .95):
            ja = np.full(501, 50.)
            radius = np.linspace(0., 400., len(ja))
            ab = np.column_stack((radius, np.zeros_like(radius)))
            flat = np.asarray(density.compress(ja, ab, [2., knee, 0.], False))
            auto = np.asarray(density.compress(ja, ab, [2., knee, 0.], True))
            np.testing.assert_array_equal(flat[:, 0], ja)
            np.testing.assert_allclose(magnitude(auto), magnitude(np.column_stack((ja, ab))))
            self.assertTrue(np.all(np.diff(auto[:, 1]) > 0.))
            self.assertTrue(np.all(auto[:, 1] <= radius + 1e-10))
            self.assertTrue(np.all(auto[:, 0] >= ja - 1e-10))
            np.testing.assert_array_equal(auto[flat[:, 1] == radius], flat[flat[:, 1] == radius])

    def test_tone_elasticity_and_print_response(self):
        theta = tone.DEFAULTS.copy()
        theta[1] *= .6
        output, slope = tone.apply(self.rows, theta, with_slope=True)
        height = magnitude(self.rows[1:])
        curve = lambda x: tone._curve(x, jnp.stack(tone.input_nits(theta)), 0., theta[-1])
        step = 1.e-5
        estimate = (np.log(curve(height * np.exp(step))) - np.log(curve(height * np.exp(-step)))) / (2 * step)
        np.testing.assert_allclose(slope[1:], estimate, atol=1.e-7)
        np.testing.assert_array_equal(tone.apply(self.rows, tone.DEFAULTS, with_slope=True)[1], 1.)
        for k in (-1., 0., 1.):
            result = np.asarray(density.follow_contrast(output, slope, k))
            np.testing.assert_allclose(magnitude(result), magnitude(np.asarray(output)))
            np.testing.assert_allclose(result[:3], output[:3])
        gray = np.repeat(np.array([[-1.], [0.], [.18], [4.]]), 3, axis=1)
        np.testing.assert_array_equal(density.print_rgb(gray, 1.), gray)
        np.testing.assert_array_equal(density.print_rgb(self.scene, 0.), self.scene)
        rgb = np.asarray(density.print_rgb(self.scene, 1.))
        np.testing.assert_array_equal(np.sign(rgb), np.sign(self.scene))
        np.testing.assert_array_equal(np.max(np.abs(rgb), axis=1), np.max(np.abs(self.scene), axis=1))
        np.testing.assert_allclose(rgb[-1], [2., 1.5, .3 / 1.1])

    def test_baseline_matches_merged_and_gradients_are_finite(self):
        self.assertEqual(len(set(density.DESIGNS)), 16)
        parents = ["minimal-off", "independent-flat"]
        second = density.followup(parents)
        self.assertEqual(sum(map(len, second.values())), 14)
        for mode, n in (("xyz", 58), ("aces", 65)):
            self.assertEqual(density.BASELINE.mask(mode).sum(), n)
            self.assertEqual(density.Design("minimal", "off", True).mask(mode).sum(), n - 22)
            prior = compact.Design("merged", False, False)
            for i, point in enumerate(density.initial_points(mode)):
                old = compact.decode(compact.initial_points(mode)[i], prior.mask(mode))
                current = density.decode(point, density.BASELINE.mask(mode))
                expected = compact.render(old, self.scene, mode=mode, **prior.options())
                for followup in (False, True):
                    actual = density.render(current, self.scene, mode=mode, second=followup,
                                            **density.BASELINE.options())
                    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10)
            for groups, followup in ((density.BATCHES, False), (second, True)):
                for batch in groups:
                    tasks = search.jobs(mode, batch, density, groups=groups)
                    for design, _, z in tasks:
                        self.assertTrue(warp.certified(design.warp_values(z)))
                        mask = design.mask(mode)
                        theta = density.decode(z, mask)
                        np.testing.assert_allclose(theta[full.WARP], design.warp_values(z), atol=1.e-12)
                        loss, gradient = density.gradient(z, self.scene, self.scene, np.ones(len(self.scene)),
                                                          mask, mode=mode, second=followup, **design.options())
                        self.assertTrue(np.isfinite(loss) and np.isfinite(gradient).all(), design)
                        np.testing.assert_array_equal(np.asarray(gradient)[~mask], 0.)
                train = (self.scene, self.scene, np.ones(len(self.scene)))
                fit, _ = search.prepare_worker(train, mode, tasks, model=density, max_iterations=2,
                                               second=followup)
                for i in (0, len(tasks) - 1):
                    record = fit(i)
                    self.assertTrue(warp.certified(np.asarray(record["settings"])[full.WARP]))
                    self.assertTrue(np.isfinite(record["jax_loss"]))


if __name__ == "__main__":
    unittest.main()
