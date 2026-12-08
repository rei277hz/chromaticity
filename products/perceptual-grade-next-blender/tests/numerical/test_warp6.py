"""Certified-domain and forward/inverse checks for the six-anchor Warp."""

from dataclasses import replace
import math
import unittest

import numpy as np

from color_tools.kernel.warp6 import (
    ANCHOR_DEGREES,
    FIELD_RANGES,
    Warp6Settings,
    _radial_gaps,
    _sector_for_output,
    apply_state,
    certificate,
    project,
    project_pair,
)


class Warp6Tests(unittest.TestCase):
    def test_large_analytic_box_is_certified(self):
        rng = np.random.default_rng(20261206)
        for _ in range(64):
            settings = Warp6Settings(
                exposure_stops=tuple(rng.uniform(-.5, .5, 6)),
                radial_spread=tuple(rng.uniform(-10., 10., 6)),
                radial_hue_offset=tuple(rng.uniform(-12.0, 12.0, 6)),
                perpendicular_spread=tuple(rng.uniform(-10., 10., 6)),
                perpendicular_hue_offset=tuple(rng.uniform(-12.0, 12.0, 6)),
            )
            with self.subTest(settings=settings):
                self.assertTrue(certificate(settings))

    def test_settings_use_blender_rna_binary32_values(self):
        value = 0.123456789
        settings = Warp6Settings(exposure_stops=(value,) * 6)
        self.assertEqual(settings.exposure_stops, (float(np.float32(value)),) * 6)
        projected = project(
            Warp6Settings(), active_field="radial_spread", active_index=0,
            requested=value,
        )
        self.assertEqual(projected.radial_spread[0], float(np.float32(value)))
        self.assertTrue(certificate(projected))

    def test_animation_projection_preserves_independent_exposure(self):
        settings = Warp6Settings(
            exposure_stops=(.5, -.375, .25, -.125, .0625, -.25),
            radial_spread=(150., -100., 150., -100., 150., -100.),
            radial_hue_offset=(180., -180., 180., -180., 180., -180.),
            perpendicular_spread=(90., -90., 90., -90., 90., -90.),
            perpendicular_hue_offset=(90., -90., 90., -90., 90., -90.),
        )
        projected = project(settings)
        self.assertTrue(certificate(projected))
        self.assertEqual(projected.exposure_stops, settings.exposure_stops)

    def test_inverse_round_trip_in_the_analytic_box(self):
        rng = np.random.default_rng(20261207)
        states = rng.normal(size=(512, 3))
        states[:, 0] *= 120.
        states[:, 1:] *= 80.
        states = np.concatenate((states, np.array(((0., 0., 0.),
                                                   (0., 1.e-10, -1.e-10),
                                                   (100., 0., 0.)))), axis=0)
        for _ in range(24):
            settings = Warp6Settings(
                exposure_stops=tuple(rng.uniform(-.5, .5, 6)),
                radial_spread=tuple(rng.uniform(-10., 10., 6)),
                radial_hue_offset=tuple(rng.uniform(-12.0, 12.0, 6)),
                perpendicular_spread=tuple(rng.uniform(-10., 10., 6)),
                perpendicular_hue_offset=tuple(rng.uniform(-12.0, 12.0, 6)),
            )
            restored = apply_state(apply_state(states, settings), settings, invert=True)
            with self.subTest(settings=settings):
                np.testing.assert_allclose(restored, states, rtol=2.e-6, atol=2.e-6)

    def test_analytic_box_boundary_is_certified_and_round_trips(self):
        settings = Warp6Settings(
            exposure_stops=(.5, -.5, .5, -.5, .5, -.5),
            radial_spread=(10., -10., 10., -10., 10., -10.),
            radial_hue_offset=(12.0, -12.0, 12.0, -12.0, 12.0, -12.0),
            perpendicular_spread=(-10., 10., -10., 10., -10., 10.),
            perpendicular_hue_offset=(-12.0, 12.0, -12.0, 12.0, -12.0, 12.0),
        )
        self.assertTrue(certificate(settings))
        states = np.asarray(((0., 1., 0.), (40., -2., 3.), (-20., 5., -4.)))
        restored = apply_state(apply_state(states, settings), settings, invert=True)
        np.testing.assert_allclose(restored, states, rtol=2.e-6, atol=2.e-6)

    def test_output_sector_selection_uses_wrapped_radial_hue_gaps(self):
        settings = Warp6Settings(
            radial_hue_offset=(180., -180., 180., -180., 180., -180.),
        )
        self.assertEqual(_radial_gaps(settings), (60.,) * 6)
        sector, position, gap = _sector_for_output(math.radians(-60.), settings)
        self.assertEqual(sector, 1)
        self.assertAlmostEqual(position, 30.)
        self.assertEqual(gap, 60.)

    def test_image_warp_matches_uniform_rotation_and_gain(self):
        stops = .25
        degrees = 35.
        settings = Warp6Settings(
            radial_hue_offset=(degrees,) * 6,
            perpendicular_hue_offset=(degrees,) * 6,
            exposure_stops=(stops,) * 6,
        )
        rng = np.random.default_rng(42)
        states = rng.normal(size=(11, 15, 3))[:, ::2, :]
        states[0, 0] = 0.
        states[1, 0] = (1., 0., 0.)
        cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        rotation = np.array(((1., 0., 0.), (0., cosine, -sine), (0., sine, cosine)))
        chroma4 = (states[..., 1] ** 2 + states[..., 2] ** 2) ** 2
        total = chroma4 + (settings.exposure_half_saturation * states[..., 0]) ** 4
        weight = np.divide(chroma4, total, out=np.zeros_like(total), where=total > 0.)
        expected = (states @ rotation.T) * np.exp2(stops * weight)[..., None]
        np.testing.assert_allclose(apply_state(states, settings), expected, atol=1.e-14)
        np.testing.assert_allclose(apply_state(states[2, 1], settings), expected[2, 1], atol=1.e-14)
        self.assertEqual(apply_state(states[:0], settings).shape, (0, 8, 3))

    def test_exposure_and_pivot_bounds(self):
        self.assertEqual(Warp6Settings().exposure_half_saturation, .25)
        for half in (.05, .25, 1.):
            self.assertFalse(Warp6Settings(exposure_half_saturation=half).active)
        for stops in (-.5001, .5001):
            with self.assertRaises(ValueError):
                Warp6Settings(exposure_stops=(stops,) * 6)
        for half in (.049, 1.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                Warp6Settings(exposure_half_saturation=half)

    def test_exposure_weight_at_extreme_chart_magnitudes(self):
        settings = Warp6Settings(exposure_stops=(-.5,) * 6, exposure_half_saturation=1.)
        # C exceeds float64's maximum for the first sample. The coordinates
        # and the correct gain, 2 ** (-.5 * 4/5), are all representable.
        values = np.array([[1.4e308] * 3, [1.e-300] * 3])
        scaled = apply_state(values, settings)
        np.testing.assert_allclose(scaled / values, np.exp2(-.4), rtol=2.e-15)
        np.testing.assert_allclose(apply_state(scaled, settings, invert=True) / values,
                                   1., rtol=3.e-15)

    def test_hue_compensation_depends_only_on_geometry(self):
        base = Warp6Settings(radial_hue_offset=(-30.,) * 6)
        singular = replace(base, radial_spread=(0.,) * 5 + (-100.,))

        def projections(settings):
            return (
                project(settings, active_field="radial_hue_offset", active_index=0, requested=70.),
                project_pair(settings, active_fields=("radial_spread", "radial_hue_offset"),
                             active_index=5, requested=(2., 30.)),
                project(replace(settings, radial_spread=singular.radial_spread)),
            )

        expected = projections(base)
        for half in (.05, .25, 1.):
            for sign in (-1., 1.):
                exposure = (sign * .5, -sign * .5) * 3
                fields = dict(exposure_stops=exposure, exposure_half_saturation=half)
                with self.subTest(half=half, sign=sign):
                    self.assertFalse(certificate(replace(singular, **fields)))
                    edited = replace(base, **fields)
                    self.assertEqual(projections(edited),
                                     tuple(replace(item, **fields) for item in expected))
                    self.assertTrue(all(certificate(item) for item in expected))

    def test_projection_preserves_a_certified_active_radial_hue_handle(self):
        requested = 30.
        projected = project(
            Warp6Settings(), active_field="radial_hue_offset",
            active_index=0, requested=requested,
        )
        self.assertTrue(certificate(projected))
        self.assertEqual(projected.radial_hue_offset[0], requested)

    def test_hue_projection_preserves_large_edits_with_coupled_compensation(self):
        radial_only_ring = Warp6Settings(radial_hue_offset=(70.,) * 6)
        self.assertFalse(certificate(radial_only_ring))

        compensated = project(
            Warp6Settings(), active_field="radial_hue_offset",
            active_index=0, requested=70.,
        )
        self.assertTrue(certificate(compensated))
        self.assertEqual(compensated.radial_hue_offset[0], 70.)
        self.assertNotEqual(compensated.perpendicular_hue_offset, (0.,) * 6)
        states = np.asarray(((0., 1., 0.), (40., -2., 3.), (-20., 5., -4.)))
        restored = apply_state(apply_state(states, compensated), compensated, invert=True)
        np.testing.assert_allclose(restored, states, rtol=2.e-6, atol=2.e-6)

        settings = Warp6Settings()
        radial = project(
            settings, active_field="radial_hue_offset",
            active_index=0, requested=10.,
        )
        self.assertTrue(certificate(radial))
        self.assertEqual(radial.radial_hue_offset[0], 10.)
        self.assertEqual(radial.perpendicular_hue_offset,
                         settings.perpendicular_hue_offset)

        perpendicular = project(
            Warp6Settings(), active_field="perpendicular_hue_offset",
            active_index=0, requested=90.,
        )
        self.assertTrue(certificate(perpendicular))
        self.assertEqual(perpendicular.perpendicular_hue_offset[0], 90.)
        self.assertNotEqual(perpendicular.radial_hue_offset, (0.,) * 6)

    def test_all_projected_values_stay_inside_the_authored_control_bounds(self):
        candidate = Warp6Settings(
            exposure_stops=(.5, -.5, .5, -.5, .5, -.5),
            radial_spread=(150., -100., 150., -100., 150., -100.),
            radial_hue_offset=(180., -180., 180., -180., 180., -180.),
            perpendicular_spread=(90., -90., 90., -90., 90., -90.),
            perpendicular_hue_offset=(90., -90., 90., -90., 90., -90.),
        )
        projected = project(candidate)
        self.assertTrue(certificate(projected))
        for field, (low, high) in FIELD_RANGES.items():
            with self.subTest(field=field):
                self.assertTrue(all(low <= value <= high for value in projected.field(field)))

    def test_anchor_contract_is_fixed(self):
        self.assertEqual(ANCHOR_DEGREES, (30., 90., 150., 210., 270., 330.))

    def test_pair_rebalances_neighbors_across_the_wheel_seam(self):
        baseline = Warp6Settings(radial_hue_offset=(-30.,) * 6)
        self.assertTrue(certificate(baseline))
        direct = Warp6Settings(radial_spread=(0.,) * 5 + (2.,),
                               radial_hue_offset=(-30.,) * 5 + (30.,))
        self.assertFalse(certificate(direct))
        projected = project_pair(
            baseline, active_fields=("radial_spread", "radial_hue_offset"),
            active_index=5, requested=(2., 30.),
        )
        self.assertTrue(certificate(projected))
        self.assertEqual((projected.radial_spread[5], projected.radial_hue_offset[5]),
                         (2., 30.))
        self.assertGreater(projected.radial_hue_offset[0], -30.)
        self.assertEqual(projected.perpendicular_hue_offset, baseline.perpendicular_hue_offset)
        self.assertEqual(projected.perpendicular_spread, baseline.perpendicular_spread)

    def test_pair_can_rotate_the_other_hue_family_to_preserve_both_coordinates(self):
        baseline = Warp6Settings(exposure_stops=(.5, 0., -.5, .25, 0., -.25))
        for family, other, angle in (("radial", "perpendicular", 90.),
                                     ("perpendicular", "radial", -90.)):
            with self.subTest(family=family):
                spread = family + "_spread"
                hue = family + "_hue_offset"
                projected = project_pair(
                    baseline, active_fields=(spread, hue),
                    active_index=4, requested=(10., angle),
                )
                self.assertTrue(certificate(projected))
                self.assertEqual((projected.field(spread)[4], projected.field(hue)[4]),
                                 (10., angle))
                self.assertNotEqual(projected.field(other + "_hue_offset")[4], 0.)
                self.assertEqual(projected.exposure_stops, baseline.exposure_stops)


if __name__ == "__main__":
    unittest.main()
