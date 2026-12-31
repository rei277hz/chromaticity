"""Check the study wrapper against the unmodified PG models and signed Warp invariants."""
from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_density as wd, jmh_density_calibrate as fit
from color_tools.perceptual_grade_lut_fit import jmh_density_report as report


COEFFICIENTS = dict(current=(0., 0.), linear=(55., 0.), quadratic=(0., 1.2), combined=(28., .6))
COLORS = np.array([[0., 0., 0.], [.2, .2, .2], [1., .13, .05], [-.08, .06, .7],
                   [4.3, .001, 1.2], [-.6, -.2, .04], [.005, .03, .02]])


def design(name):
    return wd.design({"coefficients": COEFFICIENTS}, name)


def invariant(q, pair):
    m = np.hypot(q[..., 1], q[..., 2])
    a, b = pair
    return q[..., 0]**2 + a * m + b * m**2


class DensityTest(unittest.TestCase):
    def test_signed_ray_and_reset(self):
        q = jnp.array([[0., 0., 0.], [0., 5., 12.], [60., 0., 0.],
                       [-42., 5., 12.], [42., 5., 12.], [1.e-9, 0., -1.e-8]])
        for pair in COEFFICIENTS.values():
            np.testing.assert_array_equal(wd.compensate(q, q, pair), q)
            for amount in (.05, 2.5):
                factor = jnp.array([1., amount, amount])
                result = wd.compensate(q, q * factor, pair)
                np.testing.assert_allclose(invariant(result, pair), invariant(q, pair), rtol=1.e-13)
                np.testing.assert_allclose(wd.compensate(result, result / factor, pair), q, rtol=1.e-13)
                np.testing.assert_array_equal(result[jnp.array([0, 2])], q[jnp.array([0, 2])])
                if any(pair):
                    np.testing.assert_allclose(result[1], q[1], atol=1.e-13)
                    self.assertAlmostEqual(float(result[3, 0]), -float(result[4, 0]))
                    self.assertEqual(float(result[4, 0]) < 42., amount > 1.)
                    self.assertAlmostEqual(float(result[4, 1] / result[4, 0]), amount * 5 / 42.)

        def at(g):
            return wd.compensate(q, q * jnp.array([1., g, g]), (28., .6))
        derivative = np.asarray(jax.jacfwd(at)(1.))
        self.assertTrue(np.isfinite(derivative).all())
        self.assertLess(derivative[4, 0], 0.)
        np.testing.assert_allclose(derivative, (at(1.00001) - at(.99999)) / .00002, atol=1.e-8)

    def test_extreme_density_hue_and_seams(self):
        # Include both sides of all six primary and midpoint boundaries and the hue wrap.
        angles = np.deg2rad((np.arange(12)[:, None] * 30 + [-1.e-8, 0., 1.e-8]).ravel())
        q = np.stack([np.column_stack((np.full_like(angles, j), 38 * np.cos(angles), 38 * np.sin(angles)))
                      for j in (-52., 0., 52.)]).reshape(-1, 3)
        controls = {}
        for i in range(6):
            controls[wd.spec.warp_name("radial_density", i)] = (-95., 150.)[i % 2]
            controls[wd.spec.warp_name("midpoint_density", i)] = (-1., 1.)[i % 2]
            controls[wd.spec.warp_name("radial_hue_offset", i)] = (8., -6.)[i % 2]
            controls[wd.spec.warp_name("midpoint_hue", i)] = (15., -20.)[i % 2]
        stage = wd.model.prepare_stage(wd.ref.parameters(controls), wd.ref.DESIGN)
        for pair in COEFFICIENTS.values():
            moved = wd.compensate(q, stage("X", q, inverse=False), pair)
            back = wd.compensate(moved, stage("X", moved, inverse=True), pair)
            np.testing.assert_allclose(back, q, rtol=1.e-10, atol=1.e-9)
            self.assertLess(np.abs(np.diff(moved.reshape(-1, 3, 3), axis=1)).max(), 1.e-5)

    def test_density_only_path_and_full_grade(self):
        self.assertEqual(len(set(fit.PROBES)), 48)
        all_controls = dict(warp_radial_hue_offset_red=-6., warp_radial_density_red=75.,
                            warp_midpoint_density_cyan_blue=-.6, toe_lift_ev=.3, exposure=.1)
        t = wd.ref.parameters(all_controls)
        baseline = wd.model.grade(t, COLORS, design=wd.ref.DESIGN)
        for name, pair in COEFFICIENTS.items():
            d = design(name)
            full = jax.jit(partial(wd.grade, design=d))
            for key, amount in fit.PROBES:
                theta = wd.ref.parameters({key: amount})
                np.testing.assert_allclose(wd.edit(COLORS, theta, jnp.asarray(pair)),
                                           full(theta, COLORS), atol=2.e-11, rtol=1.e-10)
            np.testing.assert_allclose(full(wd.ref.parameters(), COLORS), COLORS, atol=1.e-11)
            edited = full(t, COLORS)
            if name == "current":
                np.testing.assert_allclose(edited, baseline, atol=2.e-11)
            np.testing.assert_allclose(wd.grade(t, edited, design=d, inverse=True), COLORS, atol=2.e-9)
            with self.assertRaises(ValueError):
                wd.grade(t, COLORS, design=d, display=True, inverse=True)

    def test_shortlist_prefers_equivalent_simpler_candidates(self):
        scores = {k: dict(mix=v) for k, v in zip(wd.VARIANTS, [1., .501, .6, .5], strict=True)}
        self.assertEqual(fit.shortlist(COEFFICIENTS, scores), ["linear", "current", "combined"])
        duplicate = dict(COEFFICIENTS, combined=COEFFICIENTS["linear"])
        self.assertEqual(fit.shortlist(duplicate, scores), ["linear", "current", "quadratic"])
        with self.assertRaises(ValueError):
            wd.design({"coefficients": {"linear": (-1., 0.)}}, "linear")

    def test_conditional_refits_and_paired_aggregation(self):
        def record(loss, fallback=None):
            return dict(linear=dict(fallback=fallback), losses=dict(holdout=dict(mix=loss)))
        fits = dict(current={"g1": record(1., {}), "g2": record(8.)},
                    linear={"g1": record(3.), "g2": record(4.)})
        with self.assertRaisesRegex(ValueError, "Unequal"):
            report.matched_fits(fits, dict(current={}, linear={}))
        update = {"g1": dict(record(2.), improved=True)}
        checked = report.matched_fits(fits, dict(current={}, linear=update))
        s = report.scores(checked["linear"], checked["current"], "holdout")
        self.assertEqual(s["mean"], 3.)
        self.assertEqual(s["mean_percent"], 25.)
        self.assertEqual(s["worst"], "g1")
        self.assertEqual(fits["linear"]["g1"]["losses"]["holdout"]["mix"], 3.)
