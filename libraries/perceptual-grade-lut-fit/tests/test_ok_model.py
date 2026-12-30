"""Parity, placement derivatives and analytical inverse for the grading-space study."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_color, ok_model as model, ok_space, pg01_fixtures as fixtures,
    pg01_model as pg, pg01_reference as ref, pg01_spec as spec,
)


SPACES = ("cam", *ok_space.SPACES, "jmh")
MIXED = fixtures.mixed() | fixtures.OUTPUT
SCENE = np.array([
    [0., 0., 0.], [.1, .1, .1], [1., 1., 1.], [-.5, -.5, -.5],
    [.3, .8, .05], [0., -.15, .2], [-.8, .2, 1.1], [-1., -2., 4.],
    [.01, .2, .01], [.05, .001, .002], [3., 1., 14.], [24., 15., 6.],
])


class StudyModelTests(unittest.TestCase):
    def test_frozen_cam_reproduces_pg(self):
        d = model.design("cam")
        np.testing.assert_allclose(d.origin, ref.DESIGN.origin, atol=1.e-12)
        theta = model.parameters(d, MIXED)
        np.testing.assert_allclose(theta, ref.parameters(MIXED), atol=1.e-12)
        for options in ({}, dict(display=True), dict(inverse=True)):
            expected = pg.grade(theta, SCENE, design=ref.DESIGN, **options)
            actual = model.grade(theta, SCENE, design=d, **options)
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-12)

    def test_neutral_equivalent_landmarks(self):
        base = b02_color.height(jnp.array(spec.SATURATION[:4]), spec.REGIONAL_PEAK)
        for space in SPACES:
            v = np.asarray(model.design(space).layout)
            levels = model.nits(v[:8], space)
            np.testing.assert_allclose(levels, [*spec.TONE_NITS, *spec.TONING_NITS[:3],
                                                spec.TONING_NITS[-1], spec.nits(spec.BLACK_ENDPOINT)])
            self.assertEqual(v[8], spec.SATURATION_PIVOT)
            regional = b02_color.height(v[9:13], v[13])
            np.testing.assert_allclose(model.nits(regional, space), model.nits(base, "cam"), atol=1.e-9)
            self.assertAlmostEqual(float(model.nits(v[13], space)), spec.REGIONAL_PEAK_NITS)

    def test_control_domains_and_export(self):
        for space in SPACES:
            layout = np.array(model.design(space).layout)
            layout[[0, 2, 7, 8]] *= [.92, 1.15, 1.08, 1.1]
            d = model.design(space, layout)
            self.assertEqual(set(d.limits), set(spec.CONTROL_NAMES))
            self.assertAlmostEqual(d.limits["merged_black_level"][1], layout[7] * (1. - np.sqrt(.1)))
            self.assertAlmostEqual(d.limits["input_highlights_ev"][1], np.log2(10000. / d.reset[11]))
            for mode, count in (("xyz", 61), ("aces", 64)):
                active = d.mask(mode)
                self.assertEqual(active.sum(), count)
                np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            theta = model.parameters(d, MIXED)
            result = model.controls(d, theta, "aces")
            sliders = result["grade"] | result["output"]
            self.assertEqual(set(sliders), set(MIXED))
            np.testing.assert_allclose([sliders[k] for k in MIXED], list(MIXED.values()), atol=1.e-11)
            with self.assertRaises(ValueError):
                model.parameters(d, dict(merged_black_level=d.limits["merged_black_level"][1] + .1))
            with self.assertRaises(ValueError):
                model.parameters(d, dict(input_low_midtones_ev=d.limits["input_low_midtones_ev"][1],
                                         input_midtones_ev=d.limits["input_midtones_ev"][0]))
            with self.assertRaises(ValueError):
                model.parameters(d, dict(warp_radial_hue_offset_red=60.))

    def test_native_signed_lightness_and_zero_plane(self):
        points = jnp.array([[0., 0., 0.], [0., 12., -2.], [-35., 2., 5.], [35., 5., 2.]])
        for space in (*ok_space.SPACES, "jmh"):
            d = model.design(space)
            theta = jnp.asarray(model.parameters(d, MIXED))
            curve = model._curve(theta, jnp.array([0., *d.layout[:2], 100., d.layout[2]]), space)
            moved = model._native_tone(points, curve, False)
            np.testing.assert_allclose(moved[1], points[1] * curve[-1][0])
            np.testing.assert_allclose(moved[2, 0], -moved[3, 0])
            np.testing.assert_allclose(model._native_tone(moved, curve, True), points, atol=1.e-11)
            warped = model._native_warp(theta, points, False)
            np.testing.assert_array_equal(warped[:, 0], points[:, 0])
            np.testing.assert_allclose(model._native_warp(theta, warped, True), points, atol=1.e-11)

    def test_signed_stack_and_forward_only_output(self):
        for space in SPACES:
            d = model.design(space)
            theta = model.parameters(d, MIXED)
            np.testing.assert_allclose(model.grade(d.reset, SCENE, design=d), SCENE, atol=1.e-10)
            graded = model.grade(theta, SCENE, design=d)
            restored = model.grade(theta, graded, design=d, inverse=True)
            np.testing.assert_allclose(restored, SCENE, rtol=2.e-8, atol=2.e-8)
            with self.assertRaises(ValueError):
                model.grade(theta, SCENE, design=d, inverse=True, display=True)

    def test_signed_lms_near_zero_separates_chart_inverse_from_ap1_conditioning(self):
        # This stress probe puts a graded cone response near zero amid large
        # opposing RGB channels. Check the stage inverse before quantizing AP1.
        d = model.design("oklch")
        theta = model.parameters(d, MIXED | dict(input_low_midtones_ev=-.25, input_midtones_ev=.25))
        scene = np.array([[-16., 1., -.001]])
        with patch.object(ok_space, "leave", lambda points, space: points):
            chart = model.grade(theta, scene, design=d)
        with patch.object(ok_space, "enter", lambda points, space: points):
            restored = model.grade(theta, chart, design=d, inverse=True)
        np.testing.assert_allclose(restored, scene, rtol=1.e-11, atol=1.e-11)
        ap1 = np.asarray(ok_space.leave(chart, d.space))
        lms = ap1 @ ok_space._AP1_LMS.T
        print("Signed stress probe AP1", ap1, "and cone responses", lms,
              "cube-root sensitivity", 1. / (3. * np.cbrt(lms)**2))
        self.assertLess(np.min(abs(lms)), 1.e-9 * np.max(abs(lms)))

    def test_traced_layout_and_slider_gradients(self):
        for space in SPACES:
            d = model.design(space)
            theta = model.parameters(d, MIXED)
            trial = np.asarray(d.layout) * .99
            changed = model.design(space, trial)

            def objective(values, layout):
                rgb = model.grade(values, SCENE, design=d, display=True, layout=layout)
                return jnp.sum(rgb**2), rgb

            (_, traced), (sliders, layout) = jax.jit(jax.value_and_grad(
                objective, (0, 1), has_aux=True))(theta, trial)
            np.testing.assert_allclose(traced, model.grade(theta, SCENE, design=changed, display=True),
                                       rtol=1.e-9, atol=1.e-10)
            self.assertTrue(np.isfinite(sliders).all() and np.isfinite(layout).all())
            self.assertEqual(layout.shape, (14,))
            self.assertTrue(np.any(layout[:3]) and np.any(layout[3:7]) and np.any(layout[7:9]))


if __name__ == "__main__":
    unittest.main()
