"""Numerical and physical contracts for the hue-dependent H–K experiment."""
import unittest

import numpy as np

from color_tools.color_core import aces2, modcam16
from color_tools.perceptual_grade_lut_fit import (
    jmh_density, pg012_model as model, pg012_reference as ref, pg012_tone as previous,
    pg_hk as hk, pg_hk_edits as design,
)


class HkTest(unittest.TestCase):
    def test_reference_weights(self):
        h = np.arange(8192) * (2*np.pi / 8192)
        harmonics = h[:, None] * np.arange(1, 4)
        norm = 1. / (191.63428819274904 + np.cos(harmonics) @ aces2.MNORM_COS
                     + np.sin(harmonics) @ aces2.MNORM_SIN)
        for law, expected in zip(hk.LAWS, (np.ones_like(h), norm/norm.mean(), modcam16.eccentricity(h)), strict=True):
            actual = hk.weight(np.cos(h), np.sin(h), law)
            self.assertGreater(float(actual.min()), 0.)
            self.assertAlmostEqual(float(actual.mean()), 1., places=12)
            np.testing.assert_allclose(actual, expected, rtol=2.e-6, atol=1.e-7)
            np.testing.assert_allclose(hk.weight(np.cos(h-2*np.pi), np.sin(h-2*np.pi), law),
                                       actual, rtol=1.e-12)
        with self.assertRaises(ValueError):
            hk.weight(1., 0., "invalid")

    def test_warp_hue_energy_and_signed_inverse(self):
        angles = np.radians([359.99, 0., .01, 30., 60., 150., 330.])
        q = np.stack(([-15., 0., 25., 45., 80., 120., -2.],
                      43.*np.cos(angles), 43.*np.sin(angles)), axis=1)
        q = np.r_[q, [[0., 0., 0.], [1., 0., 0.]]]
        for controls in (dict(warp_radial_hue_offset_red=-20.),
                         dict(warp_radial_hue_offset_red=25., warp_radial_density_red=70.,
                              warp_midpoint_hue_magenta_red=-36., warp_midpoint_density_magenta_red=.4)):
            step = model.prepare_stage(ref.parameters(controls), ref.DESIGN)
            for law in hk.LAWS:
                raw = step("X", q, inverse=False)
                changed = np.asarray(hk.warp(q, raw, law))
                np.testing.assert_allclose(hk.height(changed, law), hk.height(q, law), atol=1.e-10)
                np.testing.assert_allclose(np.cross(changed, raw), 0., atol=1.e-8)
                np.testing.assert_array_equal(np.sign(changed[:, 0]), np.sign(q[:, 0]))
                if len(controls) == 1 and law != "flat":
                    self.assertGreater(abs(changed[3, 0] - q[3, 0]), .01)
                recovered = hk.warp(changed, step("X", changed, inverse=True), law)
                np.testing.assert_allclose(recovered, q, atol=1.e-9)
                curve = hk.curve(ref.parameters(dict(midtone_contrast=.9)))
                mapped = hk.map_tone(changed, curve, law)
                target = previous.remap(hk.height(q, law), curve, "jmh", "jmh")
                np.testing.assert_allclose(hk.height(mapped, law), target, atol=1.e-10)
                np.testing.assert_allclose(hk.map_tone(mapped, curve, law, inverse=True), changed, atol=1.e-9)

    def test_edit_rendering_and_existing_flat_laws(self):
        pixels = np.r_[np.random.default_rng(42).uniform(-.15, 2., (40, 3)),
                       [[0., 0., 0.], [.18, .18, .18], [1., 1., 1.]]]
        for edit in design.edits():
            for value in edit["amounts"]:
                settings = {edit["key"]: value}
                theta = ref.parameters(settings)
                rendered = np.asarray(hk.isolated(pixels, theta, edit["group"] == "Tone"))
                for law, image in zip(hk.LAWS, rendered, strict=True):
                    np.testing.assert_allclose(image, hk.evaluate_ap1(pixels, settings, law=law),
                                               atol=1.e-9, rtol=1.e-9)
                    np.testing.assert_allclose(image[-3:], rendered[0, -3:], atol=1.e-10)
                if edit["group"] == "Tone":
                    expected = previous.render(pixels, hk.curve(theta), "jmh", previous.HK_VARIANT)
                else:
                    expected = jmh_density.edit(pixels, theta, np.array([55., 0.]))
                np.testing.assert_allclose(rendered[0], expected, atol=1.e-10)

    def test_complete_grade(self):
        pixels = np.r_[np.random.default_rng(9).uniform(-.2, 2., (256, 3)), [[0., 0., 0.]]]
        mixed = dict(exposure=.3, input_highlights_ev=-.25, midtone_contrast=.7,
                     white_contrast=-.4, toe_lift_ev=.6, warp_radial_density_red=65.,
                     warp_radial_hue_offset_red=10., warp_midpoint_density_red_yellow=-.25,
                     shadow_saturation=.4, toning_white_a=1., saturation_stops=.25)
        for law in hk.LAWS:
            np.testing.assert_allclose(hk.evaluate_ap1(pixels, law=law), pixels, atol=1.e-10)
            edited = hk.evaluate_ap1(pixels, mixed, law=law)
            back = hk.evaluate_ap1(edited, mixed, inverse=True, law=law)
            np.testing.assert_allclose(back, pixels, rtol=2.e-8, atol=2.e-8)
        controls = dict(saturation_stops=.3, shadow_saturation=.4, compression_strength=.65)
        np.testing.assert_allclose(hk.evaluate_ap1(pixels, controls, law="hellwig", gamut="ap1"),
                                   ref.evaluate_ap1(pixels, controls, gamut="ap1"), atol=1.e-9)
        out = dict(gamut="rec709", clip_negative=True)
        np.testing.assert_allclose(hk.evaluate_ap1(pixels[0], controls, **out),
                                   ref.evaluate_ap1(pixels[0], controls, **out), atol=1.e-9)
        with self.assertRaises(ValueError):
            hk.evaluate_ap1(pixels, inverse=True, gamut="ap1")
