"""Gamut compression is an Output-only change. Test it independently of all render inputs."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import linear, pg013_reference as standard
from color_tools.perceptual_grade_lut_fit.pg013_repair import model as m, study


class SceneCompressionTest(unittest.TestCase):
    def test_reach_and_protection(self):
        for p in m.POWERS.values():
            for k in (0., .8, .99):
                r = np.array([0., k, k+.001, 1., 1.2, 1.5, 10., 1.e12])
                np.testing.assert_array_equal(m.shoulder(r, 1., k, 0., p), r)
                for s in (.1, .5, .95):
                    reach = 1. + .2*s/(1.-s)
                    self.assertAlmostEqual(float(m.shoulder(reach, 1., k, s, p)), 1.)
                    a = 1. - ((1.-k)/(reach-k))**p
                    x = np.maximum(r-k, 0.)
                    target = np.minimum(r, k) + x/(1. + a*(x/(1.-k))**p)**(1./p)
                    np.testing.assert_allclose(m.shoulder(r, 1., k, s, p), target, rtol=1.e-12)
                f = np.asarray(m.shoulder(r, 1., k, 1., p))
                np.testing.assert_array_equal(f[:2], r[:2])
                self.assertTrue(np.array_equal(np.diff(f) > 0., np.diff(r) > 0.) and f[-1] <= 1.)
                self.assertAlmostEqual(f[-1], 1.)

    def test_boundary_match_and_density(self):
        for g in study.GAMUTS:
            j = np.array([24., 55., 100., -46., m.spec.neutral(10000.)])
            h = np.array([5., 150., 303., 333., 40.])
            unit = np.stack([np.cos(np.deg2rad(h)), np.sin(np.deg2rad(h))], axis=1)
            b = np.asarray(m.pg.capacity(h, j, g))
            q = np.column_stack((j, b[:, None] * unit))
            for d in study.DENSITIES:
                expected = np.asarray(m.pg.compress(q, m.HIGH_KNEE, d, 1., g))
                for k, p in ((.8, 2.), (m.MATCHED_12, 1.2)):
                    out = np.asarray(m.compress(q, k, d, 1., g, power=p))
                    np.testing.assert_allclose(out, expected, atol=1.e-11)
                    np.testing.assert_array_equal(np.sign(out[:, 0]), np.sign(j))
                    np.testing.assert_allclose(out[:, 1:], unit * (1.-m.EDGE_LOSS) *
                                               np.asarray(m.pg.capacity(h, out[:, 0], g))[:, None], atol=1.e-11)
                    np.testing.assert_array_equal(m.compress(q, k, d, 0., g, power=p), q)
            zero = [[0., 20., -4.], [0., 0., 0.]]
            np.testing.assert_array_equal(m.compress(zero, .8, -.4, 1., g, power=2.), np.zeros((2, 3)))

    def test_api_parity_and_isolation(self):
        pixels = np.array([[1., -.09, .01], [-.1, .1, .2], [.1, .1, .1], [0., 0., 0.]])
        xyz = pixels @ linear.AP1_TO_XYZ_D65.T
        edits = dict(toe_lift_ev=.25, warp_radial_density_red=50., toning_shadows_a=.5)
        expected = standard.evaluate_ap1(pixels, edits)
        for name in (m.HIGH, m.P12, m.P2):
            api = m.evaluator(name)
            self.assertEqual(api.spec.MODEL, name)
            np.testing.assert_allclose(api.evaluate_ap1(pixels, edits), expected, atol=1.e-12)
            np.testing.assert_allclose(api.evaluate_ap1(expected, edits, inverse=True), pixels, atol=2.e-8)
            controls = dict(compression_density=-.4)
            if name != m.HIGH:
                controls.update(protection=.72, compression_reach=.75)
                for settings in ({"protection": 1.}, {"compression_reach": -.1}, {"compression_strength": 1.}):
                    with self.assertRaises(ValueError):
                        api.parameters(settings)
            actual = api.slider_values(api.parameters(controls))
            for k, v in controls.items():
                self.assertAlmostEqual(actual[k], v)
            stack = api.evaluate_stack(pixels, [], space="ACEScg", gamut="rec709", output=controls)
            self.assertGreater(np.max(abs(stack-pixels)), .01)
            result = m.request(model=name, stage="output", values=xyz, gamut="rec709", controls=controls)
            np.testing.assert_allclose(result["values"], stack @ linear.AP1_TO_XYZ_D65.T, atol=1.e-11)
            with self.assertRaisesRegex(ValueError, "forward only"):
                api.evaluate_ap1(pixels, inverse=True, gamut="ap1")
        settings = dict(compression_knee=m.HIGH_KNEE, compression_strength=1.)
        np.testing.assert_array_equal(m.evaluator(m.HIGH).evaluate_stack(pixels, [], space="ACEScg", gamut="ap1"),
                                      standard.evaluate_stack(pixels, [], space="ACEScg", gamut="ap1", output=settings))
        self.assertEqual(standard.Settings().compression_strength, 0.)
