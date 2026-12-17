"""Compare the released XYZ DCTL chain with the reference and Blender Grade kernels."""

from dataclasses import asdict, replace
import unittest

import numpy as np

from color_tools.kernel import (
    AdaptanceSettings, AppearanceSettings, LinearSettings, OutputSettings,
    Settings, ToneSettings, Warp6Settings, prepare,
)
from color_tools.kernel.warp6 import project
from color_tools.perceptual_grade_reference import model as reference
from color_tools.perceptual_grade_reference.responses import State, signed_hk
from color_tools.perceptual_grade_reference.output_direct import (
    DirectFocusDensityOutputSettings, DirectFocusDomainError, DirectFocusOutputSettings,
    direct_focus_output,
)
from tests.support import cone_reference, dctl_reference, oracle
from tests.support.dctl import STAGES


DIRECT = "output_direct_focus_chroma_rational"
DENSITY = "output_direct_focus_density_rational"


def direct_focus_controls(settings):
    return {
        "chromaCompressionStrength": settings.amount,
        "saturationKnee": settings.knee,
        "shadowSlopeTransition": settings.shadow,
        "highlightSlopeTransition": settings.highlight,
        "maximumSlope": settings.maximum_slope,
        "focusDistance": settings.distance,
        "limitToGamut": int(settings.limit_to_gamut),
        "outputGamut": settings.gamut,
        **{f"directJ{angle}": value
           for angle, value in zip(range(30, 360, 60), settings.handles)},
    }


def density_controls(settings):
    return {
        "chromaCompressionStrength": settings.amount,
        "saturationKnee": settings.knee,
        "focusDensity": settings.focus_density,
        "limitToGamut": int(settings.limit_to_gamut),
        "outputGamut": settings.gamut,
        **{f"directJ{angle}": value
           for angle, value in zip(range(30, 360, 60), settings.handles)},
    }


def warp_controls(warp):
    return {
        f"{control}{angle}": value
        for control, values in (
            ("exposureStops", warp.exposure_stops), ("radialSpread", warp.radial_spread),
            ("radialHueOffset", warp.radial_hue_offset),
            ("perpendicularSpread", warp.perpendicular_spread),
            ("perpendicularHueOffset", warp.perpendicular_hue_offset),
        )
        for angle, value in zip(range(30, 360, 60), values)
    } | {"halfInfluenceSaturation": warp.half_influence_saturation}


def active_grade(width):
    linear = LinearSettings(exposure=.3, source_xy=(.34567, .3585),
                            balance=(.08, -.12), spread=(5., -4.), heading=(3., -2.))
    warp = Warp6Settings(
        exposure_stops=(-.3, .2, -.1, .35, -.2, .1),
        half_influence_saturation=.4,
        radial_spread=(-15., 10., 5., -8., 12., -4.),
        radial_hue_offset=(4., -3., 2., -4., 3., -2.),
        perpendicular_spread=(8., -12., 6., 10., -5., 4.),
        perpendicular_hue_offset=(-2., 3., -4., 2., -3., 4.),
    )
    tone = ToneSettings(input_nits=(2., 32., 1400.), peak_nits=2000,
                        black_compression_nits=10., fit=1)
    adaptance = AdaptanceSettings(targets=((1., -1.), (2., .5), (-1., 1.), (.7, -2.)),
                                  half_influence_saturation=.37)
    appearance = AppearanceSettings(saturation_contrast=1.4, saturation_pivot=.35,
                                    shadow_chroma=.85, highlight_chroma=-.6,
                                    tone_crossover=.55, tone_crossover_width=width)
    output = OutputSettings(saturation_compression=True, saturation_knee=.3, saturation_ceiling=2.)

    controls = {
        "linear_new": dict(srcWhite=3, globalExposure=.3, le=.08, be=-.12,
                           ls=5., bs=-4., la=3., ba=-2.),
        "warp6": warp_controls(warp),
        "tone_stage": dict(inputShadows=2., inputMidtones=32., inputHighlights=1400.,
                           remapFit=1, blackCompression=10., peakNits=2),
        "adaptation": {
            **{f"tone{row}Adaptance{axis}": value for row, target in zip("SMWH", adaptance.targets)
               for axis, value in zip("AB", target)},
            "peakNits": 2, "halfInfluenceSaturation": .37,
        },
        "appearance": dict(saturationContrast=1.4, saturationPivot=.35,
                           shadowChroma=.85, highlightChroma=-.6, toneCrossover=.55,
                           toneCrossoverWidth=width),
    }
    blender = Settings(linear=linear, warp=warp, tone=tone, adaptance=adaptance,
                       appearance=appearance, output=output)
    ref = reference.Settings(
        linear=reference.LinearSettings(**asdict(linear)), warp=asdict(warp), tone=asdict(tone),
        adaptance=asdict(adaptance), appearance=asdict(appearance),
        output_compression=dict(enabled=output.saturation_compression, knee=output.saturation_knee,
                                ceiling=output.saturation_ceiling),
    )
    return controls, ref, blender


class DctlParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Sweep dark, midtone and bright surfaces with the same chromaticities,
        # then probe mixed-sign XYZ and positive/negative HDR beyond 1024.
        rgb = np.asarray(((.02, .12, .85), (.7, .05, .13), (.14, .8, .03),
                          (.25, .23, .21), (.5, .15, .55), (.9, .8, .12)))
        xyz = rgb @ reference.rgb_matrix("Linear Rec.709").T
        cls.xyz = np.vstack([xyz * gain for gain in (.01, .12, .5, 1., 4., 10.)] + [
            ((0., 0., 0.), (-.1, .2, .05), (-.2, -.1, -.35),
             (.8, -.3, 1.1), (2500., 2000., 1700.), (-2000., -1450., -2400.)),
            # Negative J_A with positive H exercises Blender's H–K repair.
            cone_reference.to_xyz(cone_reference.response(-10., 30., 0.)),
        ]).astype(np.float32)

    def assert_chain_matches(self, controls, ref, blender):
        ref = replace(ref, output_density=replace(ref.output_density, amount=0.))
        blender = replace(blender, output=replace(blender.output, density=0.))
        wire = self.xyz
        for stage in STAGES:
            if not stage.startswith("output_"):
                wire = oracle.run(stage, wire, controls.get(stage))

        # Only Blender uses the reference model's saturation ceiling and H–K repair.
        compression = ref.output_compression
        shared = replace(ref, output_compression=replace(compression, enabled=False))
        direct = DirectFocusOutputSettings(
            amount=2. if compression.enabled else 0., knee=compression.knee, distance=.8,
            handles=(60., 50., 50., 50., 30., 50.), limit_to_gamut=False,
        )
        with np.errstate(divide="raise", invalid="raise"):
            direct_reference = reference.Model(
                replace(shared, output_direct_focus=direct), hk_guard=False,
            ).forward_xyz(self.xyz)
            raw = reference.Model(shared, hk_guard=False).forward_xyz(self.xyz)
            blender_reference = reference.Model(ref).forward_xyz(self.xyz)
        direct_xyz = oracle.run(DIRECT, wire, direct_focus_controls(direct))
        self.assert_wire_close(DIRECT, direct_xyz, direct_reference)
        density = DirectFocusDensityOutputSettings(
            amount=direct.amount, knee=direct.knee, focus_density=.4,
            handles=direct.handles, limit_to_gamut=False,
        )
        density_reference = reference.Model(
            replace(shared, output_direct_focus_density=density), hk_guard=False,
        ).forward_xyz(self.xyz)
        density_xyz = oracle.run(DENSITY, wire, density_controls(density))
        self.assert_wire_close(DENSITY, density_xyz, density_reference)

        # Other Resolve variants use their independent test equations.
        expected_wire = cone_reference.from_xyz(raw)
        for stage, steering in (
            ("output_focus_chroma_rational", dict(focusJ30=10., focusJ270=-20., focusDistance=.8)),
            ("output_slope_chroma_rational", dict(compressionSlope=.2)),
        ):
            settings = dict(steering, chromaCompressionStrength=direct.amount,
                            saturationKnee=direct.knee, limitToGamut=0)
            dctl_xyz = oracle.run(stage, wire, settings)
            self.assert_wire_close(stage, dctl_xyz, dctl_reference.apply(stage, expected_wire, settings))
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            working = reference.Model(ref, space)
            rgb = self.xyz @ working.xyz_to_rgb.T
            alpha = np.linspace(0., 1., len(rgb))
            result = prepare(replace(blender, space=space)).forward_rgb_open(np.column_stack((rgb, alpha)))
            np.testing.assert_array_equal(result[:, 3], alpha)
            self.assert_wire_close(space, result[:, :3] @ working.rgb_to_xyz.T, blender_reference)
        return direct_xyz

    def assert_wire_close(self, name, result, expected):
        with self.subTest(model=name):
            tolerance = dctl_reference.tolerance(expected)
            error = np.max(abs(result - expected), axis=1)
            worst = np.argmax(error / tolerance)
            self.assertTrue(np.all(error <= tolerance),
                            (worst, expected[worst], result[worst], tolerance[worst]))

    def test_default_chain_matches_signed_xyz_at_zero_density(self):
        self.assert_chain_matches({}, reference.Settings(), Settings())

    def assert_direct_focus_round_trip(self, wire, settings):
        controls = direct_focus_controls(settings)
        actual = oracle.run(DIRECT, wire, controls)
        expected = direct_focus_output(wire, settings)
        self.assert_wire_close("forward", actual, expected)
        restored = oracle.run(DIRECT, actual, dict(controls, direction=1))
        inverse = direct_focus_output(expected, settings, inverse=True)
        self.assert_wire_close("inverse", restored, inverse)
        self.assert_wire_close("round trip", restored, wire)
        return actual

    def assert_density_round_trip(self, wire, settings):
        controls = density_controls(settings)
        actual = oracle.run(DENSITY, wire, controls)
        expected = direct_focus_output(wire, settings)
        self.assert_wire_close("density forward", actual, expected)
        restored = oracle.run(DENSITY, actual, dict(controls, direction=1))
        inverse = direct_focus_output(expected, settings, inverse=True)
        self.assert_wire_close("density inverse", restored, inverse)
        self.assert_wire_close("density round trip", restored, wire)
        return actual

    def test_density_round_trips_limited_interiors_in_each_gamut(self):
        interior_rgb = np.array(((.25, .27, .30), (.12, .13, .12),
                                 (.55, .52, .50), (.80, .78, .82)))
        for gamut in range(3):
            settings = DirectFocusDensityOutputSettings(
                amount=.85, knee=.65, focus_density=.8,
                handles=(5., 35., 65., 90., 70., 20.), gamut=gamut,
            )
            matrix = cone_reference.output_gamut_matrix(gamut)
            xyz = interior_rgb @ np.linalg.inv(matrix).T
            wire = cone_reference.from_xyz(xyz).astype(np.float32)
            with self.subTest(gamut=gamut):
                actual = self.assert_density_round_trip(wire, settings)
                rgb = actual @ matrix.T
                self.assertTrue(np.all((rgb > 0.) & (rgb < 1024.)), rgb)

    def test_density_zero_matches_horizontal_direct_focus_defaults(self):
        wire = cone_reference.response([12., 45., -80.], [15., -36., 42.],
                                       [8., 19., -20.]).astype(np.float32)
        density = DirectFocusDensityOutputSettings(
            amount=.7, knee=1.2, focus_density=0., limit_to_gamut=False,
        )
        direct = DirectFocusOutputSettings(
            amount=.7, knee=1.2, maximum_slope=0., shadow=10., highlight=985.,
            distance=1., limit_to_gamut=False,
        )
        np.testing.assert_array_equal(
            self.assert_density_round_trip(wire, density),
            self.assert_direct_focus_round_trip(wire, direct),
        )

    def test_direct_focus_unlimited_is_independent_of_output_gamut(self):
        heights = np.array([8., 22., 75., 180., 420., 820., -12., -64., -240., -760.])
        angles = np.deg2rad(np.arange(len(heights)) * 37. + 3.)
        wire = cone_reference.response(heights, .48 * heights * np.cos(angles),
                                       .48 * heights * np.sin(angles)).astype(np.float32)
        settings = DirectFocusOutputSettings(
            amount=1.3, knee=.3, shadow=30., distance=.8,
            handles=(5., 35., 65., 90., 70., 20.), limit_to_gamut=False,
        )
        previous = None
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                actual = self.assert_direct_focus_round_trip(wire, replace(settings, gamut=gamut))
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual

    def test_direct_focus_is_horizontal_at_zero_and_outside_cube_white(self):
        white = cone_reference.CUBE_WHITE_J
        wire = np.vstack((
            # Exact 2R + G + 0.05B == 0 with nonzero opponent chroma.
            (1., -2., 0.),
            cone_reference.response([white + 20., -white - 20.], [500., -520.], 0.),
        )).astype(np.float32)
        settings = DirectFocusOutputSettings(
            amount=2., knee=.3, distance=.6, handles=(0., 25., 50., 75., 100., 50.),
            limit_to_gamut=False,
        )
        actual = self.assert_direct_focus_round_trip(wire, settings)
        before = cone_reference.appearance(wire)
        after = cone_reference.appearance(cone_reference.from_xyz(actual))
        start = settings.knee * abs(before.ja)
        excess = np.linalg.norm(before.q[:, 1:], axis=-1) - start
        self.assertTrue(np.all(excess > 0.))
        expected = start + excess / (1. + settings.amount * excess / 100.)
        np.testing.assert_allclose(after.ja, before.ja, rtol=1.e-4, atol=1.e-3)
        np.testing.assert_allclose(np.linalg.norm(after.q[:, 1:], axis=-1),
                                   expected, rtol=1.e-4, atol=1.e-3)

    def test_direct_focus_gamut_limiter_matches_reference_in_each_gamut(self):
        settings = DirectFocusOutputSettings(
            amount=1.1, knee=.25, maximum_slope=.35, distance=1.2,
            handles=(0., 25., 60., 100., 70., 10.), limit_to_gamut=True,
        )
        interior_rgb = np.array(((.25, .27, .30), (.12, .13, .12),
                                 (.55, .52, .50), (.80, .78, .82)))
        over_capacity = cone_reference.response(
            [45., 110., 260.], [220., -260., 390.], [80., 170., -240.],
        ).astype(np.float32)
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                selected = replace(settings, gamut=gamut)
                matrix = cone_reference.output_gamut_matrix(gamut)
                xyz = interior_rgb @ np.linalg.inv(matrix).T
                wire = cone_reference.from_xyz(xyz).astype(np.float32)
                actual = self.assert_direct_focus_round_trip(wire, selected)
                limited = oracle.run(DIRECT, over_capacity, direct_focus_controls(selected))
                self.assert_wire_close("limited", limited, direct_focus_output(over_capacity, selected))
                rgb = np.vstack((actual, limited)) @ matrix.T
                self.assertTrue(np.all((rgb > 0.) & (rgb < 1024.)), rgb)

    def test_direct_focus_default_output_clips_and_rejects_endpoint_inverses(self):
        wire = cone_reference.from_xyz(np.array([-2., -1., 2048., 4096.])[:, None]
                                       * cone_reference.WHITE).astype(np.float32)
        actual = oracle.run(DIRECT, wire)
        settings = DirectFocusOutputSettings()
        np.testing.assert_array_equal(actual, direct_focus_output(wire, settings))
        np.testing.assert_array_equal(actual[::2], actual[1::2])
        for endpoint in actual[::2]:
            with self.assertRaises(DirectFocusDomainError):
                direct_focus_output(endpoint, settings, inverse=True)
        rejected = oracle.run(DIRECT, actual, dict(direction=1), x=60)
        magenta = reference.rgb_matrix("Linear Rec.709") @ (1., 0., 1.)
        np.testing.assert_allclose(rejected, np.tile(magenta, (len(wire), 1)), rtol=1.e-6)

    def test_adaptance_uses_the_tone_peak(self):
        adaptance = reference.AdaptanceSettings(
            targets=((0., 0.), (8., -3.), (-4., 7.), (5., 2.)),
            half_influence_saturation=.4,
        )
        heights = np.array([-700., -240., -90., -25., 25., 90., 240., 700.])
        wire = cone_reference.pack(
            heights, np.full_like(heights, 18.), np.full_like(heights, -11.),
        ).astype(np.float32)
        controls = {
            "halfInfluenceSaturation": adaptance.half_influence_saturation,
            **{f"tone{row}Adaptance{axis}": value
               for row, target in zip("SMWH", adaptance.targets)
               for axis, value in zip("AB", target)},
        }

        state = cone_reference.enter(wire)
        source = State(state.q, state.ja * abs(state.ja))
        for index, peak in enumerate(dctl_reference.PEAKS):
            with self.subTest(peak=peak):
                tone = reference.ToneStageSettings(peak_nits=peak)
                grade = reference.Model(reference.Settings(tone=tone, adaptance=adaptance))
                mapped = grade.adaptance_stage.apply_state(source)
                expected = cone_reference.pack(mapped.ja, mapped.q[:, 1], mapped.q[:, 2])
                actual = oracle.run("adaptation", wire, dict(controls, peakNits=index))
                self.assert_wire_close("adaptation", actual, expected)

    def test_full_grade_at_both_width_limits_and_default(self):
        previous = None
        for width in (.25, 1., 2.):
            with self.subTest(width=width):
                result = self.assert_chain_matches(*active_grade(width))
                if previous is not None:
                    self.assertGreater(np.max(abs(result - previous)), .01)
                previous = result

    def test_full_hk_tone_on_signed_rays_at_fixed_white_limits(self):
        settings = ToneSettings(input_nits=(12., 202.4, 203.6), fit=1)
        tone = prepare(Settings(tone=settings)).tone
        self.assertEqual(tone.source[3], 1.)
        self.assertTrue(np.all(np.diff(tone.source) >= .001))
        # These rays have the same H–K magnitude, including a purely chromatic ray.
        ja = np.array([0., 100., -80., 0.])
        chroma = np.array([0., 0., (100.**2 - 80.**2) / 66., 100.**2 / 66.])
        chart = np.column_stack((ja, chroma, np.zeros_like(ja)))
        mapped = tone.forward(chart)
        height = np.sqrt(mapped[:, 0]**2 + 66. * np.hypot(mapped[:, 1], mapped[:, 2]))
        np.testing.assert_allclose(height, tone.remap([0., 100., 100., 100.]), rtol=1.e-13)
        np.testing.assert_allclose(tone.inverse_appearance(mapped), chart, atol=1.e-9)

        controls = dict(inputShadows=12., inputMidtones=202.4, inputHighlights=203.6, remapFit=1)
        wire = cone_reference.pack(*chart.T)
        graded = oracle.run("tone_stage", wire, controls)
        np.testing.assert_allclose(graded, cone_reference.pack(*mapped.T), atol=3.e-4, rtol=3.e-5)
        restored = oracle.run("tone_stage", graded, dict(controls, direction=1))
        np.testing.assert_allclose(restored, wire, atol=3.e-4, rtol=3.e-5)

    def test_adaptance_finite_tint_and_inverse_on_both_lightness_signs(self):
        target = np.array((30., -40.))
        p = np.array(((0., 0.), -target, -.5 * target, target, (30., 70.)))
        height = np.array((100., -100., 100., -100., 100.))
        reach = .05 * abs(height)
        tint_squared = target @ target
        weight = ((reach**2 + 1.25 * tint_squared)
                  / (reach**2 + tint_squared + np.sum((p + .5 * target)**2, axis=1)))
        mapped = p + weight[:, None] * target
        source_wire = cone_reference.pack(height, *p.T)
        mapped_wire = cone_reference.pack(height, *mapped.T)
        controls = {f"tone{row}Adaptance{axis}": value
                    for row in "SMWH" for axis, value in zip("AB", target)}
        controls["halfInfluenceSaturation"] = .05
        np.testing.assert_allclose(oracle.run("adaptation", source_wire, controls),
                                   mapped_wire, atol=2.e-5, rtol=2.e-5)
        np.testing.assert_allclose(oracle.run("adaptation", mapped_wire, dict(controls, direction=1)),
                                   source_wire, atol=2.e-5, rtol=2.e-5)

    def test_tonal_stop_limits_at_half_influence(self):
        height = np.array((100., -100.))
        knee = abs(height) * 35. / (75. * 9.)
        zeros = np.zeros_like(knee)
        source_wire = cone_reference.pack(height, knee, zeros)
        for stops in (-4., 4.):
            with self.subTest(stops=stops):
                controls = dict(highlightChroma=stops, toneCrossover=.5)
                mapped_wire = cone_reference.pack(height, knee * np.exp2(stops / 2.), zeros)
                np.testing.assert_allclose(oracle.run("appearance", source_wire, controls),
                                           mapped_wire, atol=2.e-5, rtol=2.e-5)
                np.testing.assert_allclose(oracle.run("appearance", mapped_wire, dict(controls, direction=1)),
                                           source_wire, atol=2.e-5, rtol=2.e-5)

    def test_appearance_contrast_and_inverse_at_saturation_pivot(self):
        picker_pivot = .5
        height = np.array([45., -45., 45., -45., 0., 0.])
        pivot = 45. * ((34.09902169100728 / 75.) * picker_pivot / np.sqrt(1. - picker_pivot**2))
        radius = np.array([pivot / 2., pivot, 2. * pivot, 3. * pivot, 0., 10.])
        zeros = np.zeros_like(radius)
        input_chart = np.column_stack((height, radius, zeros))
        input_state = State(np.column_stack((signed_hk(height, radius), radius, zeros)), height * abs(height))
        input_wire = cone_reference.pack(height, radius, zeros)
        for contrast in (.1, .5, 2., 4.):
            with self.subTest(contrast=contrast), np.errstate(divide="raise", invalid="raise", over="raise"):
                settings = AppearanceSettings(saturation_contrast=contrast,
                                              saturation_pivot=picker_pivot)
                expected = np.array([pivot / (1. + contrast), pivot, pivot * (1. + contrast),
                                            pivot * (1. + 2. * contrast), 0., 10. * contrast])
                expected_chart = np.column_stack((height, expected, zeros))
                expected_state = State(np.column_stack((signed_hk(height, expected), expected, zeros)),
                                       input_state.energy)
                stage = reference.Model(reference.Settings(appearance=asdict(settings))).appearance_stage
                np.testing.assert_allclose(stage.apply_state(input_state).q, expected_state.q, rtol=2.e-14)
                np.testing.assert_allclose(stage.inverse_state(expected_state).q, input_state.q, rtol=2.e-14)
                prepared = prepare(Settings(appearance=settings))
                np.testing.assert_allclose(prepared._appearance_gain(input_chart, settings),
                                           expected_chart, rtol=2.e-14)

                controls = dict(saturationContrast=contrast, saturationPivot=picker_pivot)
                expected_wire = cone_reference.pack(height, expected, zeros)
                np.testing.assert_allclose(oracle.run("appearance", input_wire, controls),
                                           expected_wire, atol=2.e-5, rtol=2.e-5)
                np.testing.assert_allclose(oracle.run("appearance", expected_wire, dict(controls, direction=1)),
                                           input_wire, atol=2.e-5, rtol=2.e-5)

    def test_certified_ui_hue_edits_are_accepted_by_shipping_warp(self):
        wire = oracle.run("input_new", self.xyz)
        for field, degrees in (("radial_hue_offset", 70.), ("perpendicular_hue_offset", -90.)):
            with self.subTest(field=field):
                settings = project(Warp6Settings(), active_field=field, active_index=0,
                                   requested=degrees)
                if field == "radial_hue_offset":
                    self.assertGreater(settings.radial_hue_offset[0], 0.)
                    self.assertLess(settings.radial_hue_offset[0], degrees)
                    self.assertEqual(settings.perpendicular_hue_offset, (0.,) * 6)
                else:
                    self.assertLess(settings.perpendicular_hue_offset[0], 0.)
                    self.assertGreater(settings.perpendicular_hue_offset[0], degrees)
                    self.assertEqual(settings.radial_hue_offset, (0.,) * 6)
                    self.assertEqual(settings.radial_spread, (0.,) * 6)
                    self.assertEqual(settings.perpendicular_hue_offset[1:], (0.,) * 5)
                    self.assertEqual(settings.perpendicular_spread[1:], (0.,) * 5)
                controls = warp_controls(settings)
                self.assert_chain_matches({"warp6": controls}, reference.Settings(warp=asdict(settings)),
                                          Settings(warp=settings))
                mapped = oracle.run("warp6", wire, controls)
                restored = oracle.run("warp6", mapped, dict(controls, direction=1))
                tolerance = np.maximum(1.e-7, 1.e-3 * np.max(abs(wire), axis=1))
                np.testing.assert_array_less(np.max(abs(restored - wire), axis=1), tolerance)

    def test_dctl_rational_output_rejects_invalid_knee_and_strength(self):
        wire = oracle.run("input_new", ((.2, .4, .3),))
        magenta_xyz = reference.rgb_matrix("Linear Rec.709") @ (1., 0., 1.)
        for knee, strength in ((-.01, 0.), (2.01, 2.), (.3, -.01), (.3, 4.01)):
            with self.subTest(knee=knee, strength=strength):
                for stage in ("output_slope_chroma_rational", "output_focus_chroma_rational",
                              "output_direct_focus_chroma_rational"):
                    invalid = oracle.run(stage, wire, dict(
                        saturationKnee=knee, chromaCompressionStrength=strength,
                    ), x=60)
                    np.testing.assert_allclose(invalid[0], magenta_xyz, rtol=1.e-6)

    def test_output_rejects_unordered_knee_and_ceiling_even_when_disabled(self):
        for enabled in (False, True):
            for knee, ceiling in ((.8, .8), (1.1, .9)):
                with self.subTest(enabled=enabled, knee=knee, ceiling=ceiling):
                    with self.assertRaises(ValueError):
                        reference.Settings(output_compression=dict(enabled=enabled, knee=knee, ceiling=ceiling))
                    with self.assertRaises(ValueError):
                        OutputSettings(saturation_compression=enabled,
                                       saturation_knee=knee, saturation_ceiling=ceiling)
