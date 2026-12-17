"""Horizontal Output gamut limiting and strict inverse-domain contracts."""
import unittest

import numpy as np

from color_tools.color_core import linear
from color_tools.perceptual_grade_reference.appearance import (
    CAT16, cone_wire, response_constants, response_from_ja_ab, state_from_response,
)
from color_tools.perceptual_grade_reference.model import Model, Settings
from color_tools.perceptual_grade_reference.output import (
    OutputDomainError, _CLIPPED_WHITE, _TO_RGB, output_xyz,
)


def _wire_from_xyz(values):
    fl, _ = response_constants(203.)
    white = np.asarray(linear.xyz(linear.D65))
    cone_white = CAT16 @ white
    values = np.asarray(values, dtype=np.float64)
    cones = values[..., 1, None] + ((values - values[..., 1, None] * white)
                                    @ CAT16.T) / cone_white
    return cone_wire(cones, fl)


def _xyz_from_rgb(rgb, gamut):
    return np.asarray(rgb) @ np.linalg.inv(_TO_RGB[gamut]).T


class OutputTests(unittest.TestCase):
    def test_settings_select_one_horizontal_limiter(self):
        defaults = Settings()
        self.assertTrue(defaults.limit_to_gamut)
        self.assertEqual(defaults.gamut, "ap1")
        for gamut in ("ap1", "rec2020", "rec709"):
            self.assertEqual(Settings(gamut=gamut).gamut, gamut)
        for settings in ({"gamut": "p3"}, {"limit_to_gamut": 1}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                Settings(**settings)

    def test_limited_interior_roundtrips_for_each_target_cube(self):
        rgb = np.array([[420., 310., 190.], [130., 245., 330.]])
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                xyz = _xyz_from_rgb(rgb, gamut)
                wire = _wire_from_xyz(xyz)
                limited = output_xyz(wire, gamut, True)
                mapped_rgb = limited @ _TO_RGB[gamut].T
                self.assertTrue(np.all((mapped_rgb > 0.) & (mapped_rgb < 1024.)), mapped_rgb)
                restored = output_xyz(limited, gamut, True, inverse=True)
                np.testing.assert_allclose(restored, wire, rtol=3.e-9, atol=3.e-9)

    def test_clipping_preserves_lightness_and_hue_and_rejects_inverse(self):
        _, aw = response_constants(203.)
        angles = np.deg2rad(np.arange(30, 360, 60))
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        heights = np.full(len(angles), 80.)
        wire = response_from_ja_ab(heights, 300. * directions, aw)
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                xyz = output_xyz(wire, gamut)
                state = state_from_response(_wire_from_xyz(xyz), aw)
                radius = np.linalg.norm(state.q[:, 1:], axis=1)
                self.assertTrue(np.all((radius > 0.) & (radius < 300.)))
                np.testing.assert_allclose(state.ja, heights, atol=1.e-10, rtol=0.)
                np.testing.assert_allclose(state.q[:, 1:], radius[:, None] * directions, atol=1.e-10)
                for point in xyz:
                    with self.assertRaises(OutputDomainError):
                        output_xyz(point, gamut, inverse=True)
                result = Model(Settings(gamut=gamut)).inverse_xyz(xyz)
                self.assertTrue(np.all(result.status == "invalid"))

    def test_unlimited_output_preserves_signed_response_and_inverts(self):
        wire = np.array([[32., 18., -7.], [-45., -12., 8.], [120., 3., -5.]])
        xyz = output_xyz(wire, "rec2020", False)
        restored = output_xyz(xyz, "rec2020", False, inverse=True)
        np.testing.assert_allclose(restored, wire, rtol=2.e-12, atol=2.e-12)

    def test_black_and_shared_cube_white_endpoints_are_not_invertible(self):
        black = np.zeros((1, 3))
        white = _CLIPPED_WHITE[None, :]
        for xyz in (black, white):
            with self.subTest(xyz=xyz), self.assertRaises(OutputDomainError):
                output_xyz(xyz, "rec709", True, inverse=True)

    def test_rgb_adapter_and_limiter_gamut_are_independent(self):
        source = np.array([[.25, .31, .21]])
        xyz = Model(space="ACEScg").forward_xyz(source)
        model = Model(Settings(gamut="rec2020"), "Linear Rec.709")
        result = model.forward_xyz(source)
        np.testing.assert_allclose(result, xyz, rtol=2.e-12, atol=2.e-12)

