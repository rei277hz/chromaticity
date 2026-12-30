"""Independent Oklab conversion and RGB cone checks for the LUT-fit study."""
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, appearance, linear, ok_space as ok, pg01_spec as spec,
)


# CSS Color 4 reference OKLab_to_XYZ. The implementation starts with the
# opposite transform, so an erroneous matrix or transposition is detectable.
_LAB_LMS = np.array([
    [1., .3963377773761749, .2158037573099136],
    [1., -.1055613458156586, -.0638541728258133],
    [1., -.0894841775298119, -1.2914855480194092],
])
_LMS_XYZ = np.array([
    [1.2268798758459243, -.5578149944602171, .2813910456659647],
    [-.0405757452148008, 1.1122868032803170, -.0717110580655164],
    [-.0763729366746601, -.4214933324022432, 1.5869240198367816],
])


def _xyz(lab):
    return (lab @ _LAB_LMS.T)**3 @ _LMS_XYZ.T


class OklabTests(unittest.TestCase):
    def test_signed_native_metrics_and_open_grading_coordinates(self):
        lab = np.array([[.2, -.01, .07], [-.3, .34, 0.], [0., .075, .1],
                        [.75, .4, -.3], [2., -4., -3.], [-3., 2., 4.]])
        xyz = _xyz(lab)
        ap1 = xyz @ linear.XYZ_D65_TO_AP1.T
        np.testing.assert_allclose(ok.coordinates(xyz, "oklch"), lab, atol=1.e-12)
        c = np.linalg.norm(lab[:, 1:], axis=1)
        t = (c / .34)**.87
        light = np.sign(lab[:, 0]) * abs(lab[:, 0])**.73
        unit = lab[:, 1:] / c[:, None]
        metric = np.column_stack((light, unit * (t / (1. + t))[:, None]))
        np.testing.assert_allclose(ok.coordinates(xyz, "oklch-plus"), metric, atol=2.e-10)
        radii = np.where(t <= 1., t / (1. + t), (1. + t) / 4.)
        opened = np.column_stack((light, unit * radii[:, None]))
        self.assertGreater(radii.max(), 1.)
        for space, expected in zip(ok.SPACES, (lab, opened), strict=True):
            scale = ok.calibration(space)["chroma_scale"]
            points = expected * [100., scale, scale]
            np.testing.assert_allclose(ok.enter(ap1, space), points, rtol=1.e-11, atol=3.e-8)
            np.testing.assert_allclose(ok.leave(points, space), ap1, rtol=2.e-13, atol=1.e-11)

    def test_white_bar_calibration_and_odd_neutral_scale(self):
        bars = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]])
        xyz = bars @ linear.REC709_TO_XYZ_D65.T * ((.75 + .099) / 1.099)**(1. / .45)
        current = appearance.encode(xyz, linear.WHITE_XYZ).q[:, 1:]
        target = np.median(np.linalg.norm(current, axis=1))
        levels = np.array([-1.e4, -203., -1.e-6, 0., 1.e-6, 18., 203., 1.e4])
        grays = levels[:, None] / spec.REFERENCE * np.ones(3)
        for space in ok.SPACES:
            bars = ok.enter(xyz @ linear.XYZ_D65_TO_AP1.T, space)
            self.assertAlmostEqual(np.median(np.linalg.norm(bars[:, 1:], axis=1)), target, places=10)
            height = ok.neutral(levels, space)
            self.assertTrue(np.all(np.diff(height) > 0.))
            self.assertEqual(height[-2], 100.)
            self.assertEqual(height[1], -100.)
            np.testing.assert_allclose(ok.nits(height, space), levels, rtol=2.e-14)
            neutral = ok.enter(grays, space)
            np.testing.assert_array_equal(neutral[:, 1:], 0.)
            np.testing.assert_allclose(neutral[:, 0], height, rtol=2.e-14)
            np.testing.assert_allclose(ok.leave(neutral, space), grays, rtol=2.e-14)
        with self.assertRaises(ValueError):
            ok.calibration("cam")

    def test_differentiability_of_join_and_finite_zero_gradients(self):
        def grade_radius(c):
            return ok._chroma(c, opened=True, xp=jnp)

        for c in (.34 - 1.e-9, .34, .34 + 1.e-9):
            self.assertAlmostEqual(jax.grad(grade_radius)(c), .87 / (4. * .34), places=7)
        scene = jnp.array([[0., 0., 0.], [1., 1., 1.], [-1., 0., 2.], [.2, .1, .01]])
        for space in ok.SPACES:
            def objective(rgb):
                coords = ok.coordinates(rgb @ linear.AP1_TO_XYZ_D65.T, space)
                points = ok.enter(rgb, space)
                heights = ok.neutral(rgb[..., 1], space)
                return (coords.sum() + ok.leave(points, space).sum() + ok.nits(heights, space).sum()
                        + ok.capacity(rgb[..., 0], heights, "ap1", space).sum())

            derivative = jax.jit(jax.grad(objective))(scene)
            self.assertTrue(np.isfinite(derivative).all())

    def test_first_exit_including_rec709_blue_reentry(self):
        # Check the analytic roots against independent polynomial roots.
        # At Rec.709 blue the red channel has already gone negative once.
        lab = np.asarray(ok.coordinates(linear.REC709_TO_XYZ_D65.T, "oklch"))
        blue = np.arctan2(lab[2, 2], lab[2, 1])
        angles = np.r_[np.deg2rad(np.arange(0., 360., 5.)), blue]
        for gamut in ap1_guard.GAMUTS:
            m = ap1_guard.gamut_matrix(gamut) @ _LMS_XYZ
            expected = []
            for angle in angles:
                d = _LAB_LMS @ [0., np.cos(angle), np.sin(angle)]
                polynomials = m @ np.stack((d**3, 3. * d**2, 3. * d, np.ones(3)), axis=1)
                roots = np.concatenate([np.roots(row) for row in polynomials])
                expected.append(min(roots.real[np.isreal(roots) & (roots.real > 0.)]))
            exact = 1. / ok._reciprocal(angles, gamut)
            np.testing.assert_allclose(exact, expected, rtol=2.e-11)
            if gamut == "rec709":
                self.assertLess(exact[-1], .95 * np.linalg.norm(lab[2, 1:]) / lab[2, 0])
            conservative = ok._lookup(np.rad2deg(angles), gamut, np)
            self.assertTrue(np.all(conservative <= exact))

    def test_capacity_is_signed_symmetric_monotone_and_inside_all_cones(self):
        hue = np.linspace(-360., 720., 2161)
        angle = np.deg2rad(hue)
        light = np.array([0., .1, 5., 100., 150., 500.])[:, None]
        for space in ok.SPACES:
            for gamut in ap1_guard.GAMUTS:
                c = np.asarray(ok.capacity(hue, light, gamut, space))
                np.testing.assert_array_equal(c, ok.capacity(hue, -light, gamut, space))
                np.testing.assert_array_equal(c[0], 0.)
                self.assertTrue(np.all(np.diff(c, axis=0) > 0.))
                np.testing.assert_allclose(c[:, 720:], c[:, :-720], rtol=1.e-12)
                points = np.stack((np.broadcast_to(light, c.shape), c * np.cos(angle), c * np.sin(angle)), -1)
                rgb = ok.leave(points, space) @ (ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65).T
                self.assertGreaterEqual(rgb.min(), -1.e-10)

    def test_audit_is_finite_and_reports_conservative_bias(self):
        report = ok.audit()
        json.dumps(report, allow_nan=False)
        for row in report["gamuts"].values():
            self.assertLessEqual(row["max_overestimate"], 1.e-10)
            self.assertLess(row["p99_loss"], .002)
        for space, row in report["spaces"].items():
            self.assertGreater(row["min_log_slope"], 0.)
            self.assertEqual(row["opened_samples"] > 0, space == "oklch-plus")
