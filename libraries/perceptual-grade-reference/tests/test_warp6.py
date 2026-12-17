"""Exposure contracts for the reference model's six-anchor Warp."""
import unittest

import numpy as np

from color_tools.color_core.scaled import Scalar
from color_tools.perceptual_grade_reference import BakeStack, Settings, Stack, Warp6, Warp6Settings
from color_tools.perceptual_grade_reference.responses import State, signed_hk
from tests.support import cone_reference as cone, oracle


class Warp6Tests(unittest.TestCase):
    def test_exposure_bend_bounds_reset_and_zero_exposure(self):
        self.assertEqual(Warp6Settings().exposure_bend, (.5,) * 6)
        for invalid in ((.5,) * 5, (.5,) * 7, (.34,) * 6, (1.01,) * 6,
                        (.5,) * 5 + (np.nan,), (np.inf,) * 6):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Warp6Settings(exposure_bend=invalid)
        settings = Warp6Settings(exposure_bend=(.35, 1.) * 3)
        self.assertFalse(settings.active)
        points = np.array([[20., 10., 2.], [-10., 3., 1.], [0., 3., 4.]])
        mapped, gain = Warp6(settings).map(points)
        np.testing.assert_array_equal(gain, np.ones(len(points)))
        np.testing.assert_allclose(mapped, points, atol=1.e-14)

    def test_bend_overshoot_reset_reversal_and_asymptote(self):
        # At S=.5 the low endpoint multiplies the base stop fraction by
        # an additive 0.3 * 4 * 100/149 * 49/149. At S=1, r=1 removes a full stop fraction.
        points = np.array([[20., 0., 10.], [-20., 0., 10.], [20., 0., 20.],
                           [0., 0., 10.], [10., 0., 0.]])
        for radius, at_half, at_one in (
                (.35, .8 + .3 * 4 * 100 * 49 / 149**2, 16/17 + .3 * 4 * 400 * 49 / 449**2),
                (.50, .8, 16/17),
                (1., .16, -1/17)):
            with self.subTest(radius=radius):
                warp = Warp6(Warp6Settings(exposure_stops=(.5,) * 6,
                                            exposure_bend=(radius,) * 6))
                mapped, gains = warp.map(points)
                weights = np.array([at_half, at_half, at_one, 1., 0.])
                np.testing.assert_allclose(gains, np.exp2(.5 * weights), rtol=1.e-14)
                np.testing.assert_allclose(warp.inverse(mapped), points, atol=1.e-12)

    def test_bend_and_stops_interpolate_before_curve_evaluation_at_seam(self):
        warp = Warp6(Warp6Settings(exposure_stops=(.5, 0., 0., 0., 0., .25),
                                    exposure_bend=(1., .5, .5, .5, .5, .4),
                                    radial_spread=(10.,) * 6,
                                    perpendicular_spread=(10.,) * 6))
        # At 0° the two neighbors give e=.375 and r=.7. The bend
        # reaches its maximum magnitude at the input saturation of .7.
        point = np.array([10., 7., 0.])
        mapped, gain = warp.map(point)
        expected = np.exp2(.375 * (.49 / (.49 + .25**2) - .4))
        self.assertAlmostEqual(float(gain), expected, places=14)
        np.testing.assert_allclose(mapped, [10. * expected, 7.7 * expected, 0.], atol=1.e-14)
        np.testing.assert_allclose(warp.inverse(mapped), point, atol=1.e-12)

    def test_default_and_valid_half_influence_saturation(self):
        stops = (.5,) * 6
        omitted = Settings(warp={"exposure_stops": stops})
        explicit = Settings(warp={"exposure_stops": stops, "half_influence_saturation": .25})
        self.assertEqual(omitted.warp, explicit.warp)
        for half in (.05, .25, 1.):
            self.assertFalse(Warp6Settings(half_influence_saturation=half).active)
        for half in (.049, 1.001, np.nan, np.inf):
            with self.subTest(half=half), self.assertRaises(ValueError):
                Warp6Settings(half_influence_saturation=half)

    def test_neutral_is_fixed_in_both_directions(self):
        points = np.array([[0., 0., 0.], [-23., 0., 0.], [90., 0., 0.]])
        for stops in ((.5,) * 6, (.5, 0., 0., 0., 0., 0.)):
            warp = Warp6(Warp6Settings(exposure_stops=stops))
            for inverse in (False, True):
                with self.subTest(stops=stops, inverse=inverse):
                    mapped, gains = warp.map(points, inverse)
                    np.testing.assert_array_equal(mapped, points)
                    np.testing.assert_array_equal(gains, np.ones(len(points)))

    def test_inclusive_stop_bounds_apply_to_each_anchor(self):
        for sign in (-1., 1.):
            endpoint = .5 * sign
            for anchor in range(6):
                row = [0.] * 6
                row[anchor] = endpoint
                self.assertEqual(Warp6Settings(exposure_stops=row).exposure_stops[anchor], endpoint)
                row[anchor] = np.nextafter(endpoint, sign)
                with self.subTest(anchor=anchor, sign=sign), self.assertRaises(ValueError):
                    Settings(warp={"exposure_stops": row})

    def test_spread_limits_and_certification(self):
        for radial, tangent in ((150., 150.), (-95., -95.)):
            warp = Warp6(Warp6Settings(radial_spread=(radial,) * 6,
                                       perpendicular_spread=(tangent,) * 6))
            point = np.array([-20., 0., 5.])
            np.testing.assert_allclose(warp.forward(point), [-20., 0., 5. * (1. + radial / 100.)],
                                       atol=1.e-13)
            np.testing.assert_allclose(warp.inverse(warp.forward(point)), point, atol=1.e-12)
        for field, low in (("radial_spread", -100.), ("perpendicular_spread", -95.)):
            for value in (low - .1, 150.1):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Warp6Settings(**{field: (value,) * 6})
        # A collapsed radial spoke is legal to author but fails the certificate.
        with self.assertRaises(ValueError):
            Warp6(Warp6Settings(radial_spread=(-100.,) * 6))

    def test_opposing_stops_cancel_at_sector_midpoints_including_the_seam(self):
        warp = Warp6(Warp6Settings(exposure_stops=(.5, -.5) * 3,
                                    exposure_bend=(.35, 1.) * 3))
        angles = np.deg2rad(np.arange(0., 360., 60.))
        for radius in (.1, 5., 100.):
            points = np.column_stack((np.full(6, 20.), radius * np.cos(angles),
                                      radius * np.sin(angles)))
            mapped, gains = warp.map(points)
            np.testing.assert_allclose(gains, 1., atol=2.e-15, rtol=0.)
            np.testing.assert_allclose(mapped, points, rtol=2.e-15, atol=1.e-14)

    def test_float64_gain_at_extreme_chart_scales(self):
        warp = Warp6(Warp6Settings(exposure_stops=(-.5,) * 6, half_influence_saturation=1.))
        points = np.array([[1.4e308] * 3, [1e-300] * 3])
        with np.errstate(over="raise", invalid="raise"):
            mapped, gains = warp.map(points)
            restored = warp.inverse(mapped)
        np.testing.assert_allclose(gains, np.exp2(-1. / 3.), rtol=1e-14)
        np.testing.assert_allclose(mapped / points, gains[:, None] * np.ones(3), rtol=1e-14)
        np.testing.assert_allclose(restored / points, 1., rtol=1e-14)

    def test_signed_energy_survives_warp_and_inverse(self):
        warp = Warp6(Warp6Settings(exposure_stops=(.5,) * 6))
        energy = np.array([-1e-29, 0., 1e-29])
        height = np.sign(energy) * np.sqrt(abs(energy))
        q = np.column_stack((signed_hk(height, 1.), np.zeros(3), np.ones(3)))
        state = State(q, energy)
        mapped = warp.apply_state(state)
        np.testing.assert_allclose(mapped.energy, energy * 2., rtol=1e-14, atol=0.)
        np.testing.assert_allclose(warp.apply_state(mapped, inverse=True).energy,
                                   energy, rtol=1e-14, atol=0.)

    def test_stack_uses_each_entrys_exposure_pivot_in_both_directions(self):
        stops = (.5, -.125, .5, -.25, -.5, .125)
        settings = [Settings(warp=dict(exposure_stops=stops, half_influence_saturation=half,
                                       exposure_bend=(bend,) * 6), limit_to_gamut=False)
                    for half, bend in ((.05, .35), (1., 1.))]
        points = np.array([[.22, .18, .17], [.18, .22, .2], [.21, .21, .21]])
        directions = ("FORWARD", "INVERSE")
        first = Stack(settings, directions).apply_native(points)
        self.assertGreater(np.max(np.abs(first[:2] - points[:2])), 1e-4)
        np.testing.assert_allclose(first[2], points[2], atol=1e-12)
        np.testing.assert_allclose(BakeStack(settings, directions).bake_native(points), first,
                                   rtol=1e-12)
        restored = BakeStack(settings[::-1], directions).bake_native(first)
        np.testing.assert_allclose(restored, points, rtol=1e-8, atol=1e-10)

    def test_exposure_uses_source_saturation_in_stops(self):
        for half in (.05, .25, 1.):
            heights = np.array([20., -20., 20., 0.])
            chromas = np.array([10. * half, 20. * half, 40. * half, 10.])
            points = np.column_stack((heights, np.zeros(4), chromas))
            weights = np.array([.2, .5, .8, 1.])
            for stops in (-.5, .5):
                with self.subTest(half=half, stops=stops):
                    # The anchor at 90 degrees doubles C after exposure is set.
                    settings = Warp6Settings(half_influence_saturation=half,
                                             exposure_stops=(0., stops, 0., 0., 0., 0.),
                                             radial_spread=(0., 100., 0., 0., 0., 0.))
                    warp = Warp6(settings)
                    mapped, gains = warp.map(points)
                    np.testing.assert_allclose(gains, np.exp2(weights * stops), rtol=1e-14)
                    expected = points * [1., 1., 2.] * gains[:, None]
                    np.testing.assert_allclose(mapped, expected, rtol=1e-13, atol=1e-13)
                    np.testing.assert_allclose(warp.inverse(mapped), points, rtol=1e-13, atol=1e-13)

    def test_scaled_chart_beyond_float64_uses_the_same_stops(self):
        warp = Warp6(Warp6Settings(exposure_stops=(.5,) * 6, radial_spread=(5.,) * 6,
                                    exposure_bend=(.35, .9) * 3,
                                    radial_hue_offset=(8.,) * 6, perpendicular_hue_offset=(8.,) * 6))
        # The magnitude cancels from s = C / |J_A|. Use float64 chart units
        # as the independent expectation for each extended-exponent chart.
        for exponent in (-1500, 1500):
            scale = Scalar(1., exponent)
            point = np.array([-20., 0., 5.])
            expected = warp.forward(point)
            ja = scale * point[0]
            q = [Scalar(), scale * point[1], scale * point[2]]
            mapped_q, mapped_ja = warp.scaled_apply(q, ja)
            mapped = [float(value / scale) for value in (mapped_ja, *mapped_q[1:])]
            np.testing.assert_allclose(mapped, expected, rtol=1e-13, atol=1e-13)
            restored_q, restored_ja = warp.scaled_apply(mapped_q, mapped_ja, inverse=True)
            restored = [float(value / scale) for value in (restored_ja, *restored_q[1:])]
            np.testing.assert_allclose(restored, point, rtol=1e-13, atol=1e-13)

    def test_matches_compiled_warp_across_hue_seam(self):
        angles = np.deg2rad([329., 330., 359.9, 0., .1, 30., 31., 90.])
        heights = np.array([-20., 20., 20., -20., 0., 20., 20., 20.])
        chromas = np.array([4., 5., 6., 7., 8., 10., 1., .01])
        wire = cone.pack(heights, chromas * np.cos(angles), chromas * np.sin(angles)).astype("f4")
        incoming = cone.enter(wire)
        points = np.column_stack((incoming.ja, incoming.q[:, 1:]))
        for half in (None, .6):
            controls = {"exposureStops30": .5, "exposureStops330": -.5,
                        "exposureBend30": .35, "exposureBend330": 1.,
                        "radialHueOffset30": 7., "radialSpread330": 30.}
            fields = {}
            if half is not None:
                fields["half_influence_saturation"] = controls["halfInfluenceSaturation"] = half
            warp = Warp6(Warp6Settings(exposure_stops=(.5, 0., 0., 0., 0., -.5),
                                        exposure_bend=(.35, .5, .5, .5, .5, 1.),
                                        radial_hue_offset=(7., 0., 0., 0., 0., 0.),
                                        radial_spread=(0., 0., 0., 0., 0., 30.), **fields))
            for direction, evaluate in enumerate((warp.forward, warp.inverse)):
                with self.subTest(half=half, direction=direction):
                    expected = cone.pack(*evaluate(points).T)
                    actual = oracle.run("warp6", wire, dict(controls, direction=direction))
                    error = np.max(np.abs(actual - expected), axis=-1)
                    limit = np.maximum(2e-4 * np.max(np.abs(expected), axis=-1), 1e-7)
                    np.testing.assert_array_less(error, limit)
