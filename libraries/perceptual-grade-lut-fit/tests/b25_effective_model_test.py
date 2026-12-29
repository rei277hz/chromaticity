"""Effective A02 saturation and frozen intervention contracts."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_effective_model as model
from color_tools.perceptual_grade_lut_fit import control_appearance as app, f9_model, stages


def settings():
    theta = model.DESIGN.reset.copy()
    theta[app.CONTRAST:app.SLOPE + 1] = 1.9, -.84, .69, .104, .41
    theta[app.FOLLOW] = .58
    theta[10] *= .5
    theta[f9_model._ANCHORS[:, 0]] = np.linspace(-.12, .1, 6)
    return theta


class EffectiveModelTests(unittest.TestCase):
    def test_native_and_ablated_traces_match_open_xyz(self):
        scene = np.array([[0., 0., 0.], [.1, .2, .8], [-.9, -.7, -.5], [.2, -.4, 1.5], [45., 11., 2.]])
        theta = settings()
        for key in (None, "gain", "contrast", "slope", "compression", "follow", "global"):
            with self.subTest(key=key):
                controls = theta if key is None else model.ablate(theta, key)
                before, contrast, saturated, compressed = model.trace(controls, scene)
                expected = f9_model.render(controls, scene, mode="xyz", design=model.DESIGN)[1]
                np.testing.assert_allclose(model.finish(controls, compressed), expected, atol=1.e-9, rtol=1.e-10)
                np.testing.assert_allclose(contrast[:, 1:] * 2.**float(controls[app.PIVOT]), saturated[:, 1:])
                if key == "global":
                    np.testing.assert_allclose(compressed, before, atol=1.e-12)
                if key == "slope":
                    np.testing.assert_allclose(compressed[:, 0], before[:, 0], atol=1.e-12)
                if key == "contrast":
                    np.testing.assert_allclose(contrast, before, atol=1.e-12)
                if key == "follow":
                    self.assertGreater(np.max(np.abs(before - model.trace(theta, scene)[0])), 1.e-4)

    def test_onset_inverts_both_contrast_branches(self):
        theta = settings()
        for knee, stops in ((0., -.9), (.104, -.84), (.5, 0.), (.8, -.5)):
            theta[app.KNEE], theta[app.PIVOT] = knee, stops
            q = model.onset(theta)
            radius = stages.chroma_slope.raw_saturation(q)
            rows = np.array([[100., radius * 100., 0.], [-10., 0., -radius * 10.]])
            _, added, compressed = model.global_stages(theta, rows)
            np.testing.assert_allclose(model.saturation(np.asarray(added)), knee, atol=1.e-13)
            np.testing.assert_allclose(compressed, added, atol=1.e-12)
            if q > 0.:
                _, added, compressed = model.global_stages(theta, rows * [1., 1.1, 1.1])
                self.assertTrue(np.all(np.linalg.norm(compressed[:, 1:], axis=1) <
                                       np.linalg.norm(added[:, 1:], axis=1)))

    def test_projection_weights_ties_and_monotonicity(self):
        x = [.5, .1, .4, .4, .9, .99, 0., 1.]
        y = [.2, .1, .2, .6, .8, 1., 0., 1.]
        w = [2., 1., 1., 3., 1., 0., 1., 1.]
        p = model.project(x, y, w)
        np.testing.assert_allclose(p["input"], [0., .1, .4, .5, .9, 1.])
        np.testing.assert_allclose(p["output"], [0., .1, .4, .4, .8, 1.])
        self.assertEqual(p, model.project(x[::-1], y[::-1], w[::-1]))
        with self.assertRaises(ValueError):
            model.project([.5], [.2], [0.])
        with self.assertRaises(ValueError):
            model.project([.5], [np.nan], [1.])

    def test_substitutions_preserve_signed_lightness_hue_and_rim(self):
        rows = np.array([[0., 0., 0.], [0., 2., 3.], [41., 0., 0.], [-18., 3., -4.],
                         [110., -22., 20.], [-200., 4., 40.]])
        after = np.asarray(model.global_stages(settings(), rows)[-1])
        projection = dict(input=[0., .5, 1.], output=[0., .7, 1.])
        for curve in (None, projection):
            target = (model.saturation(after) if curve is None else
                      np.interp(model.saturation(rows), curve["input"], curve["output"]))
            for fixed in (False, True):
                moved = model.substitute(rows, after, curve, fixed_ja=fixed)
                np.testing.assert_allclose(model.saturation(moved), target, atol=1.e-12)
                np.testing.assert_array_equal(moved[:, 0], (rows if fixed else after)[:, 0])
                np.testing.assert_array_equal(moved[:3], after[:3])
                np.testing.assert_allclose(moved[:, 1] * rows[:, 2], moved[:, 2] * rows[:, 1])
                self.assertTrue(np.all(np.sum(moved[:, 1:] * rows[:, 1:], axis=1) >= 0.))

    def test_projection_preserves_the_finite_chroma_limit_near_zero_lightness(self):
        rows = np.array([[1.e-17, -3., 4.], [-1.e-15, -4., 3.], [0., 0., 1.]])
        np.testing.assert_array_equal(model.saturation(rows), 1.)
        projection = dict(input=[0., .5, 1.], output=[0., .875, 1.])
        # Slope 1/4 at q = 1 gives an asymptotic chroma gain of 2.
        moved = model.substitute(rows, rows, projection, fixed_ja=True)
        np.testing.assert_allclose(moved[:2, 1:], 2. * rows[:2, 1:])
        np.testing.assert_array_equal(moved[2], rows[2])
