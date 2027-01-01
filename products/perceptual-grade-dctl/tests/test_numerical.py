"""Compare the PG 0.1.4 DCTL with the public float64 evaluator."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, pg014_model, pg014_spec
from tests.support import oracle, reference as ref
from tests.support.reference import ui


COMPRESS = jax.jit(pg014_model.compress, static_argnames=("gamut",))
PIXELS = np.array([
    [.25, .18, .04], [-.09, -.07, -.04], [-.16, .23, .63], [0., -0., 0.],
    [1.e-6, 2.e-6, 5.e-6], [15., 24., 51.], [2., 1., .05],
], dtype=np.float32)
# Inverse Rec.709 transfer for the white, red and blue 75% bars.
BARS = ((.75 + .099) / 1.099)**(1. / .45) * np.array([[1., 1., 1.], [1., 0., 0.], [0., 0., 1.]])


class GradeNumericalTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected, inputs):
        self.assertTrue(np.isfinite(actual).all() and np.isfinite(expected).all())
        ratio = np.max(np.abs(actual.astype("f8") - expected), axis=-1) / ref.tolerance(expected)
        i = int(np.argmax(ratio))
        self.assertLessEqual(ratio[i], 1., (inputs[i], actual[i], expected[i]))
        return ratio[i]

    def test_full_grade_agrees_with_fitter(self):
        # Exercise all open Grade controls followed by the forward AP1 stage in one operation.
        settings = ref.mixed() | ref.OUTPUT | ui(mode=2, compression_density=-.193)
        advertised = ref.slider_values(ref.parameters(settings))
        self.assertEqual(len(pg014_spec.GRADE_NAMES), 60)
        self.assertEqual(set(advertised), {"ui_" + key for key in pg014_spec.CONTROL_NAMES})
        for name, value in advertised.items():
            self.assertAlmostEqual(value, np.float32(settings[name]), delta=1.e-7)
        self.assert_xyz_close(oracle.run(PIXELS, settings), ref.apply(PIXELS, settings), PIXELS)

    def test_linear_balance_at_75_percent_bars(self):
        xyz = BARS @ ref.REC709.T
        for index, axis in enumerate(("cr_balance", "yb_balance"), start=1):
            with self.subTest(axis=axis):
                settings = ui(**{axis: 1.})
                expected = xyz.copy()
                expected[index] *= .5
                actual = oracle.run(xyz, settings)
                np.testing.assert_allclose(actual, expected, rtol=1.e-5, atol=1.e-6)
                recovered = oracle.run(actual, settings | ui(mode=1))
                np.testing.assert_allclose(recovered, xyz, rtol=1.e-5, atol=1.e-6)

    def test_warp_density_preserves_brightness_on_signed_red(self):
        xyz = ref.polar([45., -45.], 23., 30.).astype("f4")
        before = ref.enter(xyz)
        j = before[:, 0]
        m = np.hypot(*before[:, 1:].T)
        settings = ui(warp_radial_density_red=100.)
        moved = oracle.run(xyz, settings)
        after = ref.enter(moved)
        j1 = after[:, 0]
        m1 = np.hypot(*after[:, 1:].T)
        self.assertTrue(np.all(np.abs(j1) < np.abs(j)))
        np.testing.assert_allclose(j1**2 + 50.*m1, j**2 + 50.*m, rtol=1.e-5)
        np.testing.assert_allclose(m1 / j1, 2.*m / j, rtol=1.e-5)
        self.assert_xyz_close(oracle.run(moved, settings | ui(mode=1)), xyz, moved)

    def test_warp_density_midpoint_near_cyan_blue(self):
        hue = np.array([239.999641, 239.99999, 240., 240.00001, 240.0004])
        xyz = ref.polar(38., 21., hue).astype("f4")
        settings = ui(warp_radial_density_cyan=-23., warp_radial_density_blue=100.936,
                      warp_midpoint_density_cyan_blue=.25)
        actual = oracle.run(xyz, settings)
        self.assert_xyz_close(actual, ref.apply(xyz, settings), xyz)
        self.assert_xyz_close(oracle.run(actual, settings | ui(mode=1)), xyz, xyz)

    def test_linear_heading_and_spread_in_linear_cb_cr(self):
        def chroma(rgb):
            luma = rgb @ np.array([.2126, .7152, .0722])
            return np.column_stack(((rgb[:, 2] - luma) / 1.8556, (rgb[:, 0] - luma) / 1.5748))

        xyz = BARS @ ref.REC709.T
        settings = ui(cr_spread=20., yb_spread=-30., cr_heading=20., yb_heading=-10.)
        actual = oracle.run(xyz, settings)
        np.testing.assert_allclose(actual[:, 1], xyz[:, 1], rtol=1.e-5, atol=2.e-6)
        cb, cr = chroma(BARS).T
        angle = np.deg2rad([0., 20., -10.])
        expected = np.column_stack((cb*np.cos(angle) - cr*np.sin(angle), cb*np.sin(angle) + cr*np.cos(angle)))
        expected *= np.array([1., 1.2, .7])[:, None]
        np.testing.assert_allclose(chroma(actual @ np.linalg.inv(ref.REC709).T), expected, atol=3.e-6, rtol=1.e-5)
        np.testing.assert_allclose(oracle.run(actual, settings | ui(mode=1)), xyz, atol=3.e-6, rtol=1.e-5)

    def test_linear_collapsed_axis_rejects_inverse(self):
        xyz = BARS @ ref.REC709.T
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(xyz), 1))
        for index, axis in enumerate(("cr_spread", "yb_spread"), start=1):
            with self.subTest(axis=axis):
                settings = ui(**{axis: -100.})
                expected = xyz.copy()
                expected[index] = xyz[index, 1] * ref.WHITE
                actual = oracle.run(xyz, settings)
                np.testing.assert_allclose(actual, expected, rtol=1.e-5, atol=1.e-6)
                np.testing.assert_allclose(oracle.run(actual, settings | ui(mode=1)), error, rtol=1.e-6)

    def test_frozen_landmarks(self):
        layout = pg014_spec
        self.assertEqual(layout.TONING_NITS[:2], (203. * 2.**-9.5, 203. * 2.**-5.25))
        np.testing.assert_allclose(list(layout.DESTINATIONS.values()), ref.DESIGN.reset[9:12], rtol=1.e-10)
        self.assertEqual(layout.SATURATION, (.075, .15, .375, .5, 1.))
        self.assertEqual(layout.SATURATION_PIVOT, .54)
        self.assertEqual(layout.REGIONAL_PEAK, layout.neutral(1000.))
        # Sample the neutral knots, their signed extensions and chromatic
        # rays around the Toning, Black Level and regional boundaries.
        anchors = np.r_[layout.TONE_J, layout.TONING_J, layout.BLACK_START, layout.BLACK_ENDPOINT,
                        layout.black_endpoint(layout.MAX_BLACK / 2.), layout.REGIONAL_PEAK]
        samples = np.r_[anchors, -anchors, np.linspace(1., layout.REGIONAL_PEAK, 50)]
        xyz = ref.polar(samples[:, None], [0., 8., 42.], [0., 45., 210.]).astype("f4")
        edits = (
            ui(toning_shadows_a=1.5, toning_shadows_b=-.75, toning_low_midtones_b=1.),
            ui(merged_black_level=layout.MAX_BLACK),
            ui(merged_black_level=layout.MAX_BLACK / 2.),
            ui(shadow_saturation=1.5, highlight_saturation=-1.5, saturation_contrast=1.55),
            ref.mixed(),
        )
        for edit in edits:
            for mode in (0, 1):
                settings = edit | ui(mode=mode)
                self.assert_xyz_close(oracle.run(xyz, settings), ref.apply(xyz, settings), xyz)

    def test_regional_stop_endpoints_and_inverse(self):
        # The two groups lie on the full shadow and highlight plateaus.
        # Both controls scale M without changing J.
        j = np.array([2., -2., 350., -350.])
        c = np.array([.125, .125, 15., 15.])
        pixels = ref.polar(j, c, 32.).astype("f4")
        for direction in (-1., 1.):
            settings = ui(shadow_saturation=2.*direction, highlight_saturation=-2.*direction)
            gain = np.exp2(direction*np.array([2., 2., -2., -2.]))
            expected = ref.polar(j, c*gain, 32.)
            moved = oracle.run(pixels, settings)
            self.assert_xyz_close(moved, expected, pixels)
            self.assert_xyz_close(oracle.run(moved, settings | ui(mode=1)), pixels, moved)
            combined = settings | ui(saturation_contrast=1.4, saturation_stops=-.25)
            self.assert_xyz_close(oracle.run(pixels, combined), ref.apply(pixels, combined), pixels)
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1))
        outside = np.nextafter(np.float32(2.), np.float32(np.inf))
        for name in ("shadow_saturation", "highlight_saturation"):
            for value in (-outside, outside):
                np.testing.assert_allclose(oracle.run(pixels, ui(**{name: value})), error, rtol=1.e-6)

    def test_signed_relative_chroma_against_fitter(self):
        j = np.array([-1500., -120., -20., .01, 12., 75., 110., 500., 1600.])[:, None, None]
        hue = np.array([32., 118., 138., 255., 269., 359.])[:, None]
        ratios = np.array([.15, .55, .65, .8, .9999, 1., 1.0001, 1.5, 3., 20.])
        worst_full = worst_output = 0.
        for mode, gamut in ref.GAMUTS.items():
            b = pg014_model.capacity(hue, j, gamut)
            xyz = ref.polar(j, ratios*b, hue).astype("f4")
            points = ref.enter(xyz)
            # At millions of linear units, cancellation in the signed JMh
            # transform can dominate the shoulder error. Also compare Output
            # in isolation using the exact FP32 chart inputs.
            entered = oracle.run(xyz, enter_only=True)
            for protection, travel, density in (
                (.65, .6, 0.), (.55, .72, -.35), (.55, .72, .35),
                (.45, .95, -.213), (.65, .3, .157),
                (0., 1., pg014_spec.DENSITY_MIN), (.65, .25, pg014_spec.DENSITY_MAX),
                (pg014_spec.PROTECTION_MAX, 1., pg014_spec.DENSITY_MIN),
            ):
                with self.subTest(gamut=gamut, protection=protection, travel=travel, density=density):
                    settings = ui(mode=mode, compression_reach=travel, protection=protection,
                                  compression_density=density)
                    sliders = [float(np.float32(v)) for v in (protection, density, travel)]
                    actual = oracle.run(xyz, settings)
                    expected = ref._xyz(np.asarray(COMPRESS(points, *sliders, gamut=gamut)))
                    worst_full = max(worst_full, self.assert_xyz_close(actual, expected, xyz))
                    isolated = ref._xyz(np.asarray(COMPRESS(entered, *sliders, gamut=gamut)))
                    worst_output = max(worst_output, self.assert_xyz_close(actual, isolated, xyz))
        print(f"Relative chroma, worst fraction of tolerance, full {worst_full:.5%}, Output {worst_output:.5%}")

    def test_density_preserves_relative_chroma_and_protection(self):
        # Compute the shoulder directly in units of gamut capacity.
        ratio = np.array([.1, .35, .54, .55, .8, 1., 1.2, 1.4, 9.])
        j = np.array([-75., 75.])[:, None]
        protection = .55
        x = np.maximum(0., ratio-protection)/(1.-protection)
        for mode, gamut in ref.GAMUTS.items():
            b = pg014_model.capacity(32., 75., gamut)
            pixels = ref.polar(j, ratio*b, 32.).astype("f4")
            below = np.tile(ratio < protection, len(j))
            for travel in (.5, .72, 1.):
                reach = 1. + .2*travel/(1.-travel) if travel < 1. else np.inf
                a = 1. - ((1.-protection)/(reach-protection))**1.2
                compressed = np.minimum(ratio, protection) + (1.-protection)*x/(1.+a*x**1.2)**(1./1.2)
                delta = compressed/(compressed+1.) - ratio/(ratio+1.)
                for density in (pg014_spec.DENSITY_MIN, 0., pg014_spec.DENSITY_MAX):
                    with self.subTest(gamut=gamut, travel=travel, density=density):
                        moved = j*np.exp2(4.*density*delta)
                        limit = pg014_model.capacity(32., abs(moved), gamut)
                        expected = ref.polar(moved, compressed*limit, 32.)
                        settings = ui(mode=mode, protection=protection, compression_reach=travel,
                                      compression_density=density)
                        result = oracle.run(pixels, settings)
                        self.assert_xyz_close(result, expected, pixels)
                        np.testing.assert_array_equal(result[below].view("u4"), pixels[below].view("u4"))

    def test_zero_capacity_and_signed_near_black(self):
        zero = np.float32([[0., 0., 0.], [0., 30., -51.]])
        near = np.float32([[1.e-7, 35., 8.], [-1.e-7, 35., 8.]])
        for mode, gamut in ref.GAMUTS.items():
            off = ui(mode=mode, compression_reach=0.)
            np.testing.assert_array_equal(oracle.run(zero, off, output_only=True), zero)
            for travel in (.001, .5, 1.):
                settings = ui(mode=mode, compression_reach=travel, compression_density=-.6)
                np.testing.assert_array_equal(oracle.run(zero, settings, output_only=True), zero * 0.)
                actual = oracle.run(near, settings, output_only=True)
                np.testing.assert_allclose(actual, pg014_model.compress(near, .85, -.6, travel, gamut),
                                           rtol=1.e-3, atol=1.e-12)

    def test_lower_density_can_raise_absolute_chroma_below_the_input(self):
        retained = .5 + .5*2.**(-1./1.2)
        for mode, gamut in ref.GAMUTS.items():
            with self.subTest(gamut=gamut):
                original = pg014_model.capacity(32., 75., gamut)
                pixel = ref.polar(75., original, 32.)
                values = []
                for density in (0., pg014_spec.DENSITY_MIN):
                    settings = ui(mode=mode, protection=.5, compression_reach=1.,
                                  compression_density=density)
                    j, a, b = ref.enter(oracle.run(pixel, settings))[0]
                    m = np.hypot(a, b)
                    self.assertAlmostEqual(m / pg014_model.capacity(32., j, gamut), retained, delta=1.e-5)
                    values.append(m)
                self.assertLess(values[0], values[1])
                self.assertLess(values[1], original)
                print(f"{gamut} boundary M {original:.3f}, Density 0 → −0.6: {values[0]:.3f} → {values[1]:.3f}")

    def test_travel_reduces_absolute_chroma_at_both_density_endpoints(self):
        def chroma(xyz):
            points = oracle.run(xyz, enter_only=True)
            return np.hypot(points[:, 1], points[:, 2])

        j, hue, ratio = np.meshgrid([-75., 75., 500.], [32., 138., 265., 270.], [.9, 1., 1.25, 2.])
        for mode, gamut in ref.GAMUTS.items():
            pixels = ref.polar(j, ratio*pg014_model.capacity(hue, j, gamut), hue).astype("f4")
            for density in np.float32([pg014_spec.DENSITY_MIN, pg014_spec.DENSITY_MAX]):
                with self.subTest(gamut=gamut, density=density):
                    previous = chroma(pixels)
                    for travel in (.25, .5, .75, 1.):
                        settings = ui(mode=mode, protection=.55, compression_density=density,
                                      compression_reach=travel)
                        result = oracle.run(pixels, settings)
                        self.assert_xyz_close(result, ref.apply(pixels, settings), pixels)
                        current = chroma(result)
                        self.assertLessEqual(np.max(current - previous), 0.)
                        previous = current

    def test_bypass_and_invalid_output_controls(self):
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(PIXELS), 1))
        # Resolve materializes both slider endpoints as float32. Reject the
        # adjacent values beyond those endpoints, even at zero Compression Reach.
        lower, upper = np.float32([pg014_spec.DENSITY_MIN, pg014_spec.DENSITY_MAX])
        invalid = (ui(compression_reach=np.nan), ui(compression_reach=1.01),
                   ui(protection=np.nextafter(np.float32(.99), np.float32(np.inf))), ui(protection=-.01),
                   ui(compression_density=np.nextafter(lower, np.float32(-np.inf))),
                   ui(compression_density=np.nextafter(upper, np.float32(np.inf))), ui(clip_negative=2))
        for mode in (0, 1):
            opened = ref.mixed() | ui(mode=mode)
            expected = oracle.run(PIXELS, opened)
            for extra in (*invalid, ref.OUTPUT | ui(clip_negative=1)):
                np.testing.assert_array_equal(oracle.run(PIXELS, opened | extra), expected)
        for mode in ref.GAMUTS:
            off = ref.OUTPUT | ui(mode=mode, compression_reach=0.)
            np.testing.assert_array_equal(oracle.run(PIXELS, off).view("u4"), PIXELS.view("u4"))
            for extra in invalid:
                np.testing.assert_allclose(oracle.run(PIXELS, off | extra), error, rtol=1.e-6)

    def test_clip_follows_compression_and_has_no_peak_ceiling(self):
        xyz = np.vstack([PIXELS, 2048. * ref.WHITE]).astype("f4")
        for mode, gamut in ref.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            for travel in (0., .25, 1.):
                edit = ref.OUTPUT | ui(mode=mode, compression_reach=travel)
                signed = oracle.run(xyz, edit) @ matrix.T
                clipped = oracle.run(xyz, edit | ui(clip_negative=1)) @ matrix.T
                self.assertLess(np.min(signed), 0.)
                self.assertGreater(np.min(clipped[-1]), 1024.)
                np.testing.assert_allclose(clipped, np.maximum(signed, 0.), rtol=1.e-5, atol=5.e-6)

    def test_tone_overlay_is_optional(self):
        pixels = np.zeros((2, 3), dtype="f4")
        frame = dict(x=[50, 0], y=[50, 0], width=101, height=101)
        np.testing.assert_array_equal(oracle.run(pixels, **frame), pixels)
        overlay = oracle.run(pixels, ui(tone_curve_overlay=1), **frame)
        np.testing.assert_allclose(overlay[0], ref.WHITE, atol=2.e-6)
        np.testing.assert_array_equal(overlay[1], pixels[1])
        invalid = ui(mode=2, protection=1., tone_curve_overlay=1)
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1))
        np.testing.assert_allclose(oracle.run(pixels, invalid, **frame), error, rtol=1.e-6)
