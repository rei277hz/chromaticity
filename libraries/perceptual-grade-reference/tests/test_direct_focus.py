"""Direct Focus output model and admissible inverse domain."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_reference.appearance import CAT16, cone_wire, response_constants
from color_tools.perceptual_grade_reference.model import Model, Settings
from color_tools.perceptual_grade_reference.output_direct import (
    DirectFocusDomainError,
    DirectFocusDensityOutputSettings,
    DirectFocusOutputSettings,
    direct_focus_output,
    _CLIPPED_WHITE,
)
from color_tools.perceptual_grade_reference.cli import main as run_cli
from color_tools.color_core.linear import xyz


def _wire_from_xyz(values):
    fl, _ = response_constants(203.)
    white = np.asarray(xyz((.3127, .329)))
    cone_white = CAT16 @ white
    values = np.asarray(values, dtype=np.float64)
    cones = values[..., 1, None] + (values - values[..., 1, None] * white) @ CAT16.T / cone_white
    return cone_wire(cones, fl)


class DirectFocusOutputTests(unittest.TestCase):
    def test_density_settings_bound_the_steering_and_match_default_direct_focus(self):
        density = DirectFocusDensityOutputSettings(amount=1., limit_to_gamut=False)
        direct = DirectFocusOutputSettings(amount=1., limit_to_gamut=False)
        self.assertEqual(density.maximum_slope, .4)
        wire = np.array([[32., 18., -7.], [75., 42., 13.], [-56., -24., 31.]])
        np.testing.assert_array_equal(
            direct_focus_output(wire, density),
            direct_focus_output(wire, direct),
        )
        for knee in (0., .4, .9, 1., 1.5, 2.):
            for focus_density in (0., .4, 1.):
                with self.subTest(knee=knee, focus_density=focus_density):
                    settings = DirectFocusDensityOutputSettings(
                        amount=.8, knee=knee, focus_density=focus_density,
                        handles=(5., 35., 65., 90., 70., 20.), limit_to_gamut=False,
                    )
                    self.assertGreaterEqual(settings.maximum_slope, 0.)
                    self.assertLessEqual(settings.maximum_slope, 1.)
                    self.assertLessEqual(settings.maximum_slope * knee, .9000000001)
                    output = direct_focus_output(wire, settings)
                    restored = direct_focus_output(output, settings, inverse=True)
                    np.testing.assert_allclose(restored, wire, rtol=2.e-11, atol=2.e-11)

    def test_density_settings_reject_invalid_controls_and_competing_variants(self):
        for value in (-.01, 1.01, np.nan, np.inf):
            with self.subTest(focus_density=value), self.assertRaises(ValueError):
                DirectFocusDensityOutputSettings(focus_density=value)
        with self.assertRaises(ValueError):
            Settings(output_direct_focus={}, output_direct_focus_density={})

    def test_density_variant_round_trips_limited_interiors_in_each_gamut(self):
        rgb = np.array([[.22, .24, .18], [.28, .31, .27], [.35, .36, .33]])
        wire_model = Model(Settings(), "ACEScg")
        source_xyz = rgb @ wire_model.rgb_to_xyz.T
        wire = _wire_from_xyz(source_xyz)
        for gamut in range(3):
            settings = DirectFocusDensityOutputSettings(
                amount=.8, knee=.01, focus_density=.8, gamut=gamut,
            )
            stage_output = direct_focus_output(wire, settings)
            self.assertFalse(np.allclose(stage_output, source_xyz))
            restored = direct_focus_output(stage_output, settings, inverse=True)
            np.testing.assert_allclose(restored, wire, rtol=3.e-9, atol=3.e-9)
            model = Model(Settings(output_direct_focus_density=settings,
                                   output_density={"amount": 0.}), "ACEScg", hk_guard=False)
            forward = model.forward_xyz(source_xyz)
            inverse = model.inverse_xyz(forward)
            self.assertTrue(np.all(inverse.status == "root"), inverse.status)
            np.testing.assert_allclose(inverse.value, source_xyz, rtol=3.e-8, atol=3.e-8)

    def test_unlimited_output_is_invertible_on_the_open_response_domain(self):
        settings = DirectFocusOutputSettings(
            amount=1.3, knee=.3, shadow=30., highlight=900.,
            maximum_slope=.35, distance=.8,
            handles=(5., 35., 65., 90., 70., 20.), limit_to_gamut=False,
        )
        wire = np.array([
            [12., 8., -4.],
            [48., 36., 21.],
            [-24., -10., 6.],
            [150., 72., -36.],
        ])
        xyz_values = direct_focus_output(wire, settings)
        restored = direct_focus_output(xyz_values, settings, inverse=True)
        np.testing.assert_allclose(restored, wire, rtol=2.e-11, atol=2.e-11)

    def test_gamut_limited_interior_and_model_roundtrip(self):
        settings = DirectFocusOutputSettings(amount=.8, limit_to_gamut=True, gamut=0)
        adapter = Model(Settings(), "ACEScg")
        rgb = np.array([[.22, .24, .18], [.28, .31, .27], [.35, .36, .33]])
        source_xyz = rgb @ adapter.rgb_to_xyz.T
        wire = _wire_from_xyz(source_xyz)
        output = direct_focus_output(wire, settings)
        restored = direct_focus_output(output, settings, inverse=True)
        np.testing.assert_allclose(restored, wire, rtol=3.e-9, atol=3.e-9)

        model_settings = Settings(
            output_direct_focus=settings,
            output_density={"amount": 0.},
        )
        model = Model(model_settings, "ACEScg", hk_guard=False)
        forward = model.forward_xyz(source_xyz)
        inverse = model.inverse_xyz(forward)
        self.assertTrue(np.all(inverse.status == "root"), inverse.status)
        np.testing.assert_allclose(inverse.value, source_xyz, rtol=3.e-8, atol=3.e-8)

    def test_limiter_clips_and_rejects_cube_boundary_and_clipped_white(self):
        settings = DirectFocusOutputSettings(amount=0., limit_to_gamut=True, gamut=2)
        white = np.asarray(xyz((.3127, .329)))
        # Forward maps nonpositive lightness to black and over-white neutrals
        # to the shared cube-white endpoint, which has no unique inverse.
        over_white = _wire_from_xyz((1025. * white)[None, :])
        clipped = direct_focus_output(over_white, settings)
        with self.assertRaises(DirectFocusDomainError):
            direct_focus_output(clipped, settings, inverse=True)

        adapter = Model(Settings(), "Linear Rec.709")
        rec709 = adapter.xyz_to_rgb
        boundary = np.array([[0., .25, .25]]) @ np.linalg.inv(rec709).T
        with self.assertRaises(DirectFocusDomainError):
            direct_focus_output(boundary, settings, inverse=True)

        model = Model(Settings(output_direct_focus=settings,
                               output_density={"amount": 0.}), hk_guard=False)
        rejected = model.inverse_xyz(clipped)
        self.assertEqual(rejected.status.item(), "invalid")
        self.assertTrue(np.isnan(rejected.value).all())

    def test_inverse_rejects_atlas_limited_chromatic_target(self):
        settings = DirectFocusOutputSettings(amount=0., limit_to_gamut=True, gamut=2)
        adapter = Model(Settings(output_direct_focus=settings,
                                 output_density={"amount": 0.}),
                        "Linear Rec.709", hk_guard=False)
        outside_rgb = np.array([[-.1, .3, .2]])
        source_xyz = outside_rgb @ adapter.rgb_to_xyz.T
        wire = _wire_from_xyz(source_xyz)

        limited_xyz = direct_focus_output(wire, settings)
        limited_rgb = limited_xyz @ adapter.xyz_to_rgb.T
        self.assertTrue(np.all((limited_rgb > 0.) & (limited_rgb < 1024.)), limited_rgb)
        with self.assertRaises(DirectFocusDomainError):
            direct_focus_output(limited_xyz, settings, inverse=True)

        rejected = adapter.inverse_xyz(limited_xyz)
        self.assertEqual(rejected.status.item(), "invalid")
        self.assertTrue(np.isnan(rejected.value).all())

    def test_inverse_rejects_rational_shoulder_asymptote(self):
        settings = DirectFocusOutputSettings(
            amount=4., knee=.1, limit_to_gamut=False,
        )
        from color_tools.perceptual_grade_reference.appearance import response_from_ja_ab
        _, aw = response_constants(203.)
        response = response_from_ja_ab(np.array([40.]), np.array([[300., 0.]]), aw)
        xyz_values = direct_focus_output(response, DirectFocusOutputSettings(
            amount=0., limit_to_gamut=False,
        ))
        with self.assertRaises(DirectFocusDomainError):
            direct_focus_output(xyz_values, settings, inverse=True)

    def test_gamut_selector_is_an_integer_enum(self):
        with self.assertRaises(ValueError):
            DirectFocusOutputSettings(gamut=1.0)
        with self.assertRaises(ValueError):
            DirectFocusOutputSettings(gamut=True)

    def test_cli_encodes_invalid_scalar_and_batch_results_as_null(self):
        model = Model(Settings(), "Linear Rec.709")
        rgb = (_CLIPPED_WHITE @ model.xyz_to_rgb.T).tolist()
        request = {
            "operation": "inverse",
            "values": rgb,
            "hk_guard": False,
            "output_density": {"amount": 0.},
            "output_direct_focus": {"amount": 0., "gamut": 2},
        }
        for values in (rgb, [rgb, rgb]):
            with self.subTest(batch=len(values) == 2):
                request["values"] = values
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO(json.dumps(request))), patch("sys.stdout", output):
                    run_cli()
                result = json.loads(output.getvalue())
                rows = result["value"] if len(values) == 2 else [result["value"]]
                residuals = result["residual"] if len(values) == 2 else [result["residual"]]
                statuses = result["status"] if len(values) == 2 else [result["status"]]
                self.assertTrue(all(row == [None, None, None] for row in rows))
                self.assertTrue(all(value is None for value in residuals))
                self.assertTrue(all(status == "invalid" for status in statuses))

    def test_cli_accepts_density_output_settings(self):
        values = [[.25, .3, .2]]
        request = {
            "operation": "forward",
            "values": values,
            "hk_guard": False,
            "output_density": {"amount": 0.},
            "output_direct_focus_density": {
                "amount": .7, "knee": .01, "focus_density": .8,
                "handles": [20., 30., 45., 60., 55., 35.],
                "limit_to_gamut": True, "gamut": 2,
            },
        }
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(request))), patch("sys.stdout", output):
            run_cli()
        result = np.asarray(json.loads(output.getvalue())["value"])
        expected = Model(
            Settings(output_density={"amount": 0.},
                     output_direct_focus_density=request["output_direct_focus_density"]),
            "Linear Rec.709", hk_guard=False,
        ).forward(values)
        self.assertFalse(np.allclose(result, values))
        np.testing.assert_allclose(result, expected, rtol=2.e-12, atol=2.e-12)


if __name__ == "__main__":
    unittest.main()
