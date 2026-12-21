"""Checks for the eight-grade Warp and Tone study."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_density as density, control_search as search, control_warp_report as report,
    control_warp_tone as study, full, tone, warp,
)


def sample(values, geometry, hue):
    position = ((hue - 30.) % 360.) / 60.
    i = np.floor(position).astype(int)
    shift, gain = study.interpolate(values[:-1].reshape(6, 5), i, (i + 1) % 6, position - i, geometry)
    return np.asarray(shift), np.asarray(gain)


class WarpToneTest(unittest.TestCase):
    def setUp(self):
        self.scene = np.array([[0., 0., 0.], [.18, .18, .18], [.001, .003, .002],
                               [-.04, .1, .8], [2., 1., .07], [-.2, -.1, -.1]])
        self.points = np.array([[0., 0., 0.], [0., -18., 9.], [-25., 3., -8.], [25., 3., -8.],
                                [50., 0., 0.], [42., 3., -11.], [42., 20., -31.]])

    def test_recommendation_uses_relative_band_and_grade_guard(self):
        def row(key, pct):
            return dict(design=key, mean_change_pct={"holdout": pct}, regressions=[])

        rows = [row("anchor-hk-ja", -10.), row("midpoint-ja-hk", -9.1), row("matrix-hk-hk", 0.)]
        self.assertEqual(report.decision(rows), "midpoint-ja-hk")
        rows[1]["mean_change_pct"]["holdout"] = -9.05
        self.assertEqual(report.decision(rows), "anchor-hk-ja")
        rows[1]["mean_change_pct"]["holdout"] = -9.7
        rows[1]["regressions"] = ["5219"]
        self.assertEqual(report.decision(rows), "anchor-hk-ja")
        rows[0]["regressions"] = ["8547"]
        self.assertEqual(report.decision(rows), "matrix-hk-hk")

    def test_ja_ray_limit_and_follow(self):
        controls = tone.DEFAULTS.copy()
        controls[1] *= .6
        rows = self.points
        for ja_driver in (False, True):
            reset, slope = tone.apply(rows, tone.DEFAULTS, ja_driver=ja_driver, with_slope=True)
            np.testing.assert_allclose(reset, rows)
            np.testing.assert_array_equal(slope, 1.)
        changed, elasticity = tone.apply(rows, controls, ja_driver=True, with_slope=True)
        curve = lambda x: tone._curve(x, jnp.stack(tone.input_nits(controls)), 0., controls[-1])
        x = np.abs(rows[:, 0])
        step = 1.e-6
        expected_zero = float(curve(jnp.array([step]))[0] / step)
        np.testing.assert_allclose(changed[:2], rows[:2] * expected_zero, rtol=1.e-6)
        np.testing.assert_array_equal(elasticity[:2], 1.)
        np.testing.assert_allclose(changed[2:], rows[2:] * (curve(x[2:]) / x[2:])[:, None])
        numerical = (np.log(curve(x[2:] * np.exp(step))) - np.log(curve(x[2:] * np.exp(-step)))) / (2 * step)
        np.testing.assert_allclose(elasticity[2:], numerical, atol=1.e-7)
        np.testing.assert_allclose(changed[4], tone.apply(rows, controls)[4])
        self.assertEqual(changed[-1, 0], changed[-2, 0])
        grad = jax.grad(lambda c: tone.apply(rows, c, ja_driver=True, black_j=0.).sum())(controls)
        self.assertTrue(np.isfinite(grad).all())
        fixed = density.follow_contrast(changed, elasticity, .8, fixed_ja=True)
        np.testing.assert_array_equal(fixed[:, 0], changed[:, 0])
        np.testing.assert_array_equal(fixed[4], changed[4])
        np.testing.assert_allclose(fixed[:, 1:] * changed[:, :1],
                                   changed[:, 1:] * fixed[:, :1] *
                                   jnp.exp2(.8 * (elasticity - 1.) / (elasticity + 1.))[:, None])

    def test_secondary_controls_and_circular_admission(self):
        for geometry in ("anchor", "midpoint"):
            design = study.Design(geometry, False, False)
            base = warp.DEFAULTS.copy()
            changes = base.copy()
            changes[3], changes[4] = (.5, 1.) if geometry == "anchor" else (1., 90.)
            shift, gain = sample(changes, geometry, warp.ANCHOR_DEGREES)
            np.testing.assert_allclose(shift, 0.)
            np.testing.assert_allclose(gain, 1.)
            shift, gain = sample(changes, geometry, np.array([0., 30., 60.]))
            if geometry == "anchor":
                np.testing.assert_allclose(gain, np.exp2([-.5, 0., .5]))
                self.assertLess(shift[0], 0.)
                self.assertGreater(shift[2], 0.)
            else:
                np.testing.assert_allclose(gain, [1., 1., 2.])
                np.testing.assert_allclose(shift, [0., 0., 27.])
            hue = np.linspace(0., 360., 7201)
            values = base.copy()
            values[2:-1:5] = 135.
            self.assertTrue(design.certified(values))
            np.testing.assert_allclose(sample(values, geometry, hue)[0], 135.)
            values[2] = -165.
            self.assertFalse(design.certified(values))
            values[2] = -125.
            self.assertFalse(design.certified(values))
            values[2:-1:5] = [160., 115., 155., 179., -170., -176.]
            values[1:-1:5] = [-95., 150.] * 3
            values[3:-1:5] = [.5, -.5] * 3
            values[4:-1:5] = [2., -2.] * 3 if geometry == "anchor" else [90., -90.] * 3
            self.assertTrue(design.certified(values))
            shift, gain = sample(values, geometry, hue)
            destination = np.unwrap(shift + hue, period=360.)
            self.assertTrue(np.all(np.diff(destination) > 0.))
            self.assertAlmostEqual(destination[-1] - destination[0], 360.)
            self.assertTrue((gain > 0.).all())
            self.assertAlmostEqual(gain[-1], gain[0])
            check = values.copy()
            check[3:-1:5] = 0.
            np.testing.assert_allclose(sample(check, geometry, hue)[0], shift)
            check = values.copy()
            check[4:-1:5] = 0.
            np.testing.assert_allclose(sample(check, geometry, hue)[1], gain)

    def test_slopes_at_knots_and_across_wrap(self):
        # Cross zero in both input and output, with unequal spacings and gains.
        base = warp.DEFAULTS.copy()
        base[1:-1:5] = [-50., 50., 10., -30., 70., 20.]
        base[2:-1:5] = [160., 115., 155., 179., -170., -176.]
        for geometry in ("anchor", "midpoint"):
            values = base.copy()
            values[3:-1:5] = [.25, -.25] * 3
            values[4:-1:5] = [1., -1.] * 3 if geometry == "anchor" else [50., -50.] * 3
            knots = np.arange(0., 360., 30.)
            step = 1.e-5

            def mapping(h):
                shift, gain = sample(values, geometry, h)
                return np.stack((np.unwrap(h + shift, period=360.), np.log2(gain)))

            center = mapping(knots)
            left = (center - mapping(knots - step)) / step
            right = (mapping(knots + step) - center) / step
            np.testing.assert_allclose(left, right, atol=2.e-5)
            # At 30° the two destination gaps are 36° and 15°.
            slope = 2. * 36. * 15. / ((36. + 15.) * 60.)
            multiplier = 2. if geometry == "anchor" else 1.
            self.assertAlmostEqual(right[0, 1], multiplier * slope, places=5)
            balance_slope = 8. * .25 / 60. if geometry == "anchor" else 0.
            self.assertAlmostEqual(right[1, 1], balance_slope, places=5)

        base = warp.DEFAULTS.copy()
        base[2:-1:5] = 120.
        base[4 * 5 + 4] = 50.
        shift, _ = sample(base, "midpoint", np.array([270., 300., 330.]))
        np.testing.assert_allclose(shift, [120., 135., 120.])

    def test_forward_replay_gradients_and_solver(self):
        self.assertEqual(len(study.DESIGNS), 12)
        parent = density.Design("independent", "slope", follow=True)
        for mode, count in (("xyz", 59), ("aces", 66)):
            for geometry in study.BATCHES:
                tasks = search.jobs(mode, geometry, study)
                self.assertEqual(len(tasks), 12)
                for design, index, z in tasks:
                    active = design.mask(mode)
                    self.assertEqual(active.sum(), count)
                    self.assertEqual(len(set(design.names())), len(study.NAMES))
                    self.assertTrue(design.certified(design.warp_values(z)))
                    theta = study.decode(z, active, geometry=geometry)
                    np.testing.assert_allclose(theta[full.WARP], design.warp_values(z), atol=1.e-12)
                    if index == 0:
                        np.testing.assert_allclose(theta, study.RESET, atol=1.e-12)
                    actual = study.render(theta, self.scene, mode=mode, **design.options())
                    if design == study.BASELINE or index == 0:
                        expected = density.render(theta, self.scene, mode=mode, second=True, **parent.options())
                        np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10)
                    loss, grad = study.gradient(z, self.scene, self.scene, np.ones(len(self.scene)), active,
                                                mode=mode, **design.options())
                    self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all(), (design, index))
                    np.testing.assert_array_equal(np.asarray(grad)[~active], 0.)
                training = (self.scene, self.scene, np.ones(len(self.scene)))
                fit, _ = search.prepare_worker(training, mode, tasks, model=study, max_iterations=2)
                for i in (0, 1, 2, 3, 11):
                    record = fit(i)
                    design = tasks[i][0]
                    self.assertTrue(design.certified(np.asarray(record["settings"])[full.WARP]))
                    _, coords = study.render(np.asarray(record["settings"]), self.scene, mode=mode,
                                             **design.options())
                    replay = np.mean(np.sum((coords - self.scene)**2, axis=-1))
                    self.assertAlmostEqual(record["jax_loss"], float(replay), places=6)


if __name__ == "__main__":
    unittest.main()
