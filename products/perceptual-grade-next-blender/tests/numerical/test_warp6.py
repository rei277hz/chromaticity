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
                exposure_bend=tuple(rng.uniform(.35, 1., 6)),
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
            exposure_bend=(.35, .4, .5, .6, .8, 1.),
            radial_spread=(150., -100., 150., -100., 150., -100.),
            radial_hue_offset=(180., -180., 180., -180., 180., -180.),
            perpendicular_spread=(150., -95., 150., -95., 150., -95.),
            perpendicular_hue_offset=(90., -90., 90., -90., 90., -90.),
        )
        projected = project(settings)
        self.assertTrue(certificate(projected))
        self.assertEqual(projected.exposure_stops, settings.exposure_stops)
        self.assertEqual(projected.exposure_bend, settings.exposure_bend)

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
                exposure_bend=tuple(rng.uniform(.35, 1., 6)),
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
        chroma_squared = states[..., 1] ** 2 + states[..., 2] ** 2
        total = chroma_squared + (settings.half_influence_saturation * states[..., 0]) ** 2
        weight = np.divide(chroma_squared, total, out=np.zeros_like(total), where=total > 0.)
        expected = (states @ rotation.T) * np.exp2(stops * weight)[..., None]
        np.testing.assert_allclose(apply_state(states, settings), expected, atol=1.e-14)
        np.testing.assert_allclose(apply_state(states[2, 1], settings), expected[2, 1], atol=1.e-14)
        self.assertEqual(apply_state(states[:0], settings).shape, (0, 8, 3))

    def test_exposure_and_pivot_bounds(self):
        self.assertEqual(Warp6Settings().half_influence_saturation, .25)
        self.assertEqual(Warp6Settings().exposure_bend, (.5,) * 6)
        for half in (.05, .25, 1.):
            self.assertFalse(Warp6Settings(half_influence_saturation=half).active)
        for bend in (.35, .5, 1.):
            settings = Warp6Settings(exposure_bend=(bend,) * 6)
            self.assertFalse(settings.active)
            self.assertEqual(settings.exposure_bend, (bend,) * 6)
        minimum = Warp6Settings(exposure_bend=(float(np.float32(.35)),) * 6)
        self.assertEqual(minimum.exposure_bend, (.35,) * 6)
        self.assertEqual(replace(minimum), minimum)
        for bend in (.349, 1.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                Warp6Settings(exposure_bend=(bend,) * 6)
        for stops in (-.5001, .5001):
            with self.assertRaises(ValueError):
                Warp6Settings(exposure_stops=(stops,) * 6)
        for half in (.049, 1.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                Warp6Settings(half_influence_saturation=half)

    def test_bend_preserves_neutrals_and_high_saturation(self):
        neutral = np.array(((100., 0., 0.), (-1., 0., 0.), (0., 0., 0.)))
        saturated = np.array(((0., -2., 1.), (1.e-12, 1., 0.)))
        for radius in (.35, .5, 1.):
            settings = Warp6Settings(exposure_stops=(.5,) * 6, exposure_bend=(radius,) * 6)
            np.testing.assert_array_equal(apply_state(neutral, settings), neutral)
            np.testing.assert_allclose(apply_state(saturated, settings), saturated * 2.**.5,
                                       rtol=1.e-14, atol=1.e-14)

    def test_bend_overshoot_and_reversal_on_input_saturation_before_spread(self):
        geometry = Warp6Settings(radial_spread=(75.,) * 6, perpendicular_spread=(75.,) * 6)
        for radius, saturation, weight in (
                (.35, .5, .8 + 1.2 * 100. * 49. / 149.**2),
                (.5, .5, .8),
                (1., .5, .16),
                (1., 1., -1. / 17.)):
            settings = replace(geometry, exposure_stops=(.5,) * 6, exposure_bend=(radius,) * 6)
            states = np.array(((1., saturation, 0.), (-1., saturation, 0.)))
            expected = apply_state(states, geometry) * 2.**(.5 * weight)
            np.testing.assert_allclose(apply_state(states, settings), expected, rtol=1.e-14)
            np.testing.assert_allclose(apply_state(expected, settings, invert=True), states,
                                       rtol=2.e-6, atol=2.e-6)

    def test_bend_and_stops_interpolate_independently_across_the_seam(self):
        settings = Warp6Settings(exposure_stops=(.5,) * 5 + (-.25,),
                                 exposure_bend=(1.,) * 5 + (.5,))
        # At 0 degrees the interpolated radius is .75 and exposure is .125 stops.
        state = np.array((1., .75, 0.))
        expected = state * 2.**(.125 * (.9 - .5))
        np.testing.assert_allclose(apply_state(state, settings), expected, rtol=1.e-14)

    def test_spread_endpoints_and_certificate(self):
        for field, values in (("radial_spread", (-100., 150.)),
                              ("perpendicular_spread", (-95., 150.)),
                              ("perpendicular_hue_offset", (-90., 90.))):
            self.assertEqual(FIELD_RANGES[field], values)
            for value in (values[0] - .01, values[1] + .01):
                with self.assertRaises(ValueError):
                    Warp6Settings(**{field: (value,) * 6})
        for radial, tangent in ((150., 150.), (-95., -95.)):
            settings = Warp6Settings(radial_spread=(radial,) * 6,
                                     perpendicular_spread=(tangent,) * 6)
            self.assertTrue(certificate(settings))
            states = np.asarray(((4., 2., -3.), (-20., 5., -4.)))
            restored = apply_state(apply_state(states, settings), settings, invert=True)
            np.testing.assert_allclose(restored, states, rtol=2.e-6, atol=2.e-6)

    def test_opposite_stops_cancel_at_seam_on_source_saturation(self):
        geometry = Warp6Settings(radial_spread=(75.,) * 6, perpendicular_spread=(75.,) * 6)
        settings = replace(geometry, exposure_stops=(-.5, .5, -.5, .5, -.5, .5))
        for angle in (0., 15., 30.):
            fraction = (angle + 30.) / 60.
            stops = .5 - fraction
            for saturation in (.125, .25, 1.):
                direction = np.deg2rad(angle)
                state = np.array((1., saturation * np.cos(direction), saturation * np.sin(direction)))
                weight = saturation ** 2 / (saturation ** 2 + settings.half_influence_saturation ** 2)
                expected = apply_state(state, geometry) * np.exp2(stops * weight)
                np.testing.assert_allclose(apply_state(state, settings), expected, atol=2.e-15)

    def test_exposure_weight_at_extreme_chart_magnitudes(self):
        settings = Warp6Settings(exposure_stops=(-.5,) * 6, half_influence_saturation=1.)
        # C exceeds float64's maximum for the first sample. The coordinates
        # and the correct gain, 2 ** (-.5 * 2/3), are all representable.
        values = np.array([[1.4e308] * 3, [1.e-300] * 3])
        scaled = apply_state(values, settings)
        np.testing.assert_allclose(scaled / values, np.exp2(-1./3.), rtol=2.e-15)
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
                fields = dict(exposure_stops=exposure, half_influence_saturation=half)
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

    def test_perpendicular_skew_changes_only_the_selected_tangent(self):
        base = Warp6Settings(exposure_stops=(.5, 0., -.5, .25, 0., -.25))
        for sign in (-1., 1.):
            for index in range(6):
                settings = project(base, active_field="perpendicular_hue_offset",
                                   active_index=index, requested=sign * 90.)
                with self.subTest(index=index, sign=sign):
                    self.assertTrue(certificate(settings))
                    self.assertGreater(sign * settings.perpendicular_hue_offset[index], 0.)
                    self.assertLessEqual(abs(settings.perpendicular_hue_offset[index]), 90.)
                    self.assertEqual(settings.radial_hue_offset, base.radial_hue_offset)
                    self.assertEqual(settings.radial_spread, base.radial_spread)
                    for other in set(range(6)) - {index}:
                        for field in FIELD_RANGES:
                            self.assertEqual(settings.field(field)[other], base.field(field)[other])
                    self.assertEqual(settings.exposure_stops, base.exposure_stops)
                    states = np.array(((0., 1., 0.), (40., -2., 3.), (-20., 5., -4.)))
                    restored = apply_state(apply_state(states, settings), settings, invert=True)
                    np.testing.assert_allclose(restored, states, rtol=2.e-6, atol=2.e-6)

    def test_perpendicular_sliders_reach_the_first_certification_boundary(self):
        cases = (("perpendicular_spread", 70., "perpendicular_hue_offset"),
                 ("perpendicular_hue_offset", 88., "perpendicular_spread"))
        for fixed, fixed_value, slider in cases:
            with self.subTest(slider=slider):
                base = Warp6Settings().replace_field(fixed, (fixed_value,) + (0.,) * 5)
                self.assertTrue(certificate(base))
                self.assertFalse(certificate(base.replace_field(slider, (90.,) + (0.,) * 5)))
                moved = project(base, active_field=slider, active_index=0, requested=90.)
                self.assertTrue(certificate(moved))
                self.assertEqual(moved.replace_field(slider, (0.,) + moved.field(slider)[1:]), base)
                value = moved.field(slider)[0]
                self.assertGreater(value, 0.)
                self.assertLess(value, 90.)
                just_beyond = moved.replace_field(slider, (value + .01,) + moved.field(slider)[1:])
                self.assertFalse(certificate(just_beyond))

    def test_radial_neighbor_push_is_damped_by_selected_spoke_radius(self):
        for spread in (-100., -75., 0., 50.):
            damping = min(1., max(0., 1. + spread / 100.))
            for index, sign in ((0, 1.), (0, -1.), (5, 1.), (5, -1.)):
                radial_spreads = [0.] * 6
                radial_spreads[index] = spread
                base = Warp6Settings(radial_spread=tuple(radial_spreads))
                edited = project(base, active_field="radial_hue_offset", active_index=index,
                                 requested=sign * 160.)
                self.assertTrue(certificate(edited))
                neighbor = (index + int(sign)) % 6
                selected_motion = abs(edited.radial_hue_offset[index] -
                                       base.radial_hue_offset[index])
                neighbor_motion = sign * (edited.radial_hue_offset[neighbor] -
                                          base.radial_hue_offset[neighbor])
                with self.subTest(spread=spread, index=index, sign=sign):
                    self.assertGreaterEqual(neighbor_motion, 0.)
                    self.assertLessEqual(neighbor_motion, damping * selected_motion + 1.e-4)
                    if spread == -100.:
                        self.assertEqual(neighbor_motion, 0.)
                    if spread == -75.:
                        self.assertGreater(neighbor_motion, 0.)

    def test_pure_spread_edits_preserve_every_hue(self):
        base = Warp6Settings(radial_hue_offset=(8.,) * 6,
                             perpendicular_hue_offset=(-5.,) * 6)
        for field in ("radial_spread", "perpendicular_spread"):
            for endpoint in FIELD_RANGES[field]:
                settings = project(base, active_field=field, active_index=1, requested=endpoint)
                with self.subTest(field=field, endpoint=endpoint):
                    self.assertTrue(certificate(settings))
                    self.assertEqual(settings.radial_hue_offset, base.radial_hue_offset)
                    self.assertEqual(settings.perpendicular_hue_offset, base.perpendicular_hue_offset)
                    for index in (0, 2, 3, 4, 5):
                        self.assertEqual(settings.radial_spread[index], base.radial_spread[index])
                        self.assertEqual(settings.perpendicular_spread[index], base.perpendicular_spread[index])

    def test_all_projected_values_stay_inside_the_authored_control_bounds(self):
        candidate = Warp6Settings(
            exposure_stops=(.5, -.5, .5, -.5, .5, -.5),
            radial_spread=(150., -100., 150., -100., 150., -100.),
            radial_hue_offset=(180., -180., 180., -180., 180., -180.),
            perpendicular_spread=(150., -95., 150., -95., 150., -95.),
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

    def test_radial_handle_follows_safe_spread_at_angular_limit(self):
        baseline = Warp6Settings()
        for sign in (-1., 1.):
            projected = project_pair(
                baseline, active_fields=("radial_spread", "radial_hue_offset"),
                active_index=2, requested=(10., sign * 90.),
            )
            with self.subTest(sign=sign):
                self.assertTrue(certificate(projected))
                self.assertGreater(sign * projected.radial_hue_offset[2], 0.)
                self.assertLess(sign * projected.radial_hue_offset[2], 90.)
                self.assertEqual(projected.radial_spread[2], 10.)
                self.assertEqual(projected.perpendicular_hue_offset, baseline.perpendicular_hue_offset)
                self.assertEqual(projected.perpendicular_spread, baseline.perpendicular_spread)
                self.assertEqual(projected.radial_spread[:2] + projected.radial_spread[3:], (0.,) * 5)

    def test_crowded_hues_push_only_the_immediate_neighbor_and_clamp_locally(self):
        base = Warp6Settings()
        for index in range(6):
            for sign in (-1., 1.):
                changed_counts = []
                for degrees in (0., 20., 50., 85., 110., 160.):
                    edited = project(base, active_field="radial_hue_offset",
                                     active_index=index, requested=degrees * sign)
                    self.assertTrue(certificate(edited))
                    order = [(index + int(sign) * step) % 6 for step in range(1, 6)]
                    moved = [i for i in order
                             if edited.radial_hue_offset[i] != base.radial_hue_offset[i]]
                    self.assertTrue(set(moved).issubset(set(order[:1])))
                    self.assertTrue(all(sign * (edited.radial_hue_offset[i] -
                                                base.radial_hue_offset[i]) > 0. for i in moved))
                    allowed = {index, (index - 1) % 6, (index + 1) % 6}
                    for anchor in set(range(6)) - allowed:
                        for field in FIELD_RANGES:
                            self.assertEqual(edited.field(field)[anchor], base.field(field)[anchor])
                    for i in moved:
                        hues = list(edited.radial_hue_offset)
                        hues[i] = base.radial_hue_offset[i]
                        self.assertFalse(certificate(replace(edited, radial_hue_offset=tuple(hues))))
                    for field in ("radial_spread", "perpendicular_spread", "perpendicular_hue_offset"):
                        self.assertEqual(edited.field(field), base.field(field))
                    changed_counts.append(len(moved))
                self.assertEqual(changed_counts[0], 0)
                self.assertEqual(max(changed_counts), 1)
                self.assertLess(edited.radial_hue_offset[index] * sign, 160.)
                self.assertLessEqual(len({i for i in range(6)
                                          if any(edited.field(field)[i] != base.field(field)[i]
                                                 for field in FIELD_RANGES)}), 3)


if __name__ == "__main__":
    unittest.main()
