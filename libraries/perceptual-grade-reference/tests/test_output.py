"""Horizontal Output gamut limiting and strict inverse-domain contracts."""
import unittest

import numpy as np

from color_tools.color_core import linear
from color_tools.color_core.output_capacity import lookup_capacity
from color_tools.perceptual_grade_reference.appearance import (
    CAT16, cone_wire, response_constants, response_from_ja_ab, state_from_response,
)
from color_tools.perceptual_grade_reference.model import Model, Settings
from color_tools.perceptual_grade_reference.output import (
    OutputDomainError, OutputSettings, _CLIPPED_WHITE, _TO_RGB, _WHITE_J, _atlas, output_xyz,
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
        defaults = OutputSettings()
        self.assertTrue(defaults.limit_to_gamut)
        self.assertEqual(defaults.gamut, "ap1")
        self.assertEqual(defaults.thresholds, (.8, .8, .8))
        self.assertEqual(defaults.limits, (1., 1., 1.))
        for gamut in ("ap1", "rec2020", "rec709"):
            self.assertEqual(OutputSettings(gamut=gamut).gamut, gamut)
        for settings in ({"gamut": "p3"}, {"limit_to_gamut": 1},
                         {"cyan_threshold": 1.01}, {"magenta_limit": .99},
                         {"roll_off": 4.01}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                OutputSettings(**settings)

    def test_limited_interior_roundtrips_for_each_target_cube(self):
        rgb = np.array([[420., 310., 190.], [130., 245., 330.]])
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                xyz = _xyz_from_rgb(rgb, gamut)
                wire = _wire_from_xyz(xyz)
                settings = OutputSettings(gamut=gamut)
                limited = output_xyz(wire, settings)
                mapped_rgb = limited @ _TO_RGB[gamut].T
                self.assertTrue(np.all((mapped_rgb > 0.) & (mapped_rgb < 1024.)), mapped_rgb)
                restored = output_xyz(limited, settings, inverse=True)
                np.testing.assert_allclose(restored, wire, rtol=3.e-9, atol=3.e-9)

    def test_clipping_preserves_lightness_and_hue_and_rejects_inverse(self):
        _, aw = response_constants(203.)
        angles = np.deg2rad(np.arange(30, 360, 60))
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        heights = np.full(len(angles), 80.)
        wire = response_from_ja_ab(heights, 300. * directions, aw)
        for gamut in ("ap1", "rec2020", "rec709"):
            with self.subTest(gamut=gamut):
                xyz = output_xyz(wire, OutputSettings(gamut=gamut))
                state = state_from_response(_wire_from_xyz(xyz), aw)
                radius = np.linalg.norm(state.q[:, 1:], axis=1)
                self.assertTrue(np.all((radius > 0.) & (radius < 300.)))
                np.testing.assert_allclose(state.ja, heights, atol=1.e-10, rtol=0.)
                np.testing.assert_allclose(state.q[:, 1:], radius[:, None] * directions, atol=1.e-10)
                for point in xyz:
                    with self.assertRaises(OutputDomainError):
                        output_xyz(point, OutputSettings(gamut=gamut), inverse=True)
                result = Model(Settings(output=OutputSettings(gamut=gamut))).inverse_xyz(xyz)
                self.assertTrue(np.all(result.status == "invalid"))

    def test_unlimited_output_preserves_signed_response_and_inverts(self):
        wire = np.array([[32., 18., -7.], [-45., -12., 8.], [120., 3., -5.]])
        settings = OutputSettings(gamut="rec2020", limit_to_gamut=False)
        xyz = output_xyz(wire, settings)
        restored = output_xyz(xyz, settings, inverse=True)
        np.testing.assert_allclose(restored, wire, rtol=2.e-12, atol=2.e-12)

    def test_black_and_shared_cube_white_endpoints_are_not_invertible(self):
        black = np.zeros((1, 3))
        white = _CLIPPED_WHITE[None, :]
        for xyz in (black, white):
            with self.subTest(xyz=xyz), self.assertRaises(OutputDomainError):
                output_xyz(xyz, OutputSettings(gamut="rec709"), inverse=True)

    def test_rgb_adapter_and_limiter_gamut_are_independent(self):
        source = np.array([[.25, .31, .21]])
        xyz = Model(space="ACEScg").forward_xyz(source)
        model = Model(Settings(output=OutputSettings(gamut="rec2020")), "Linear Rec.709")
        result = model.forward_xyz(source)
        np.testing.assert_allclose(result, xyz, rtol=2.e-12, atol=2.e-12)

    def test_aces_shoulder_compresses_before_the_hard_boundary_and_inverts(self):
        controls = OutputSettings(
            cyan_threshold=.4, magenta_threshold=.4, yellow_threshold=.4,
            cyan_limit=1.5, magenta_limit=1.5, yellow_limit=1.5, roll_off=1.2)
        ja = np.array([60., 80.])
        angles = np.deg2rad([30., 210.])
        direction = np.column_stack((np.cos(angles), np.sin(angles)))
        _, aw = response_constants(203.)
        capacity = ja * lookup_capacity(_atlas("ap1"), ja, angles, _WHITE_J)
        wire = response_from_ja_ab(ja, 1.1 * capacity[:, None] * direction, aw)
        compressed = output_xyz(wire, controls)
        restored = output_xyz(compressed, controls, inverse=True)
        np.testing.assert_allclose(restored, wire, rtol=2.e-7, atol=2.e-7)
        source_state = state_from_response(wire, aw)
        compressed_state = state_from_response(_wire_from_xyz(compressed), aw)
        np.testing.assert_allclose(compressed_state.ja, source_state.ja, rtol=1.e-9)
        source_chroma = np.linalg.norm(source_state.q[:, 1:], axis=-1)
        compressed_chroma = np.linalg.norm(compressed_state.q[:, 1:], axis=-1)
        self.assertTrue(np.all(compressed_chroma < source_chroma))
        self.assertTrue(np.all(compressed_chroma > .4 * capacity))

    def test_disabled_limit_bypasses_compression_and_clipping(self):
        settings = OutputSettings(limit_to_gamut=False, cyan_limit=2., magenta_limit=2.,
                                  yellow_limit=2., cyan_threshold=.1,
                                  magenta_threshold=.1, yellow_threshold=.1)
        wire = np.array([[50., 20., -10.]])
        xyz = output_xyz(wire, settings)
        np.testing.assert_allclose(output_xyz(xyz, settings, inverse=True), wire,
                                   rtol=2.e-12, atol=2.e-12)

