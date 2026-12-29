"""Exercise the standalone B17-T17 preview against the float64 model."""
from collections import Counter
import re
import unittest

import numpy as np

from pg_dctl_tools.b15_spec import ORIGINAL as spec
from tests.support import b15_reference as ref, oracle
from tests.support.b15_reference import ui
from tests.support.dctl import LOCALES, body, entry


PIXELS = np.array([
    [.25, .18, .04], [.15, .07, .42], [.5, .8, .2], [3., 1., .8],
    [-.09, -.07, -.04], [-.16, .23, .63], [0., 0., 0.],
    [1.e-6, 2.e-6, 5.e-6], [15., 24., 51.],
], dtype=np.float32)


def fitted_grade():
    """B15-T17 fit of ev0-rgc-5219-ev0-rgc-2383fix with an adapted Output Knee."""
    # Convert the archived fit to physical headings before Resolve rounds to float32.
    rotation = -4.186502903729545
    half_offset = 18.701898753771484 / 2.
    settings = ui(
        exposure=0.7771705278040937,
        source_x=0.31523355239642903, source_y=0.3074566514805856,
        cr_balance=0.12751960176095567, yb_balance=-0.23173593100325118,
        cr_spread=28.90969247646431, yb_spread=-9.200201347516812,
        cr_heading=rotation + half_offset, yb_heading=rotation - half_offset,
        input_low_midtones_ev=2.0302914399655974, input_midtones_ev=0.3582467033342987,
        input_highlights_ev=-0.02419289469702805,
        shadow_contrast=1.1104249596925069, midtone_contrast=0.17177162496793374,
        merged_black_level=16.69617998188942,
        shadow_saturation=0.5032486246438698, highlight_saturation=-0.6689155756608379,
        toning_shadows_a=-2.3462142496472325, toning_shadows_b=-2.023601763491463,
        toning_low_midtones_a=3.135305574197659, toning_low_midtones_b=-2.6885426761287192,
        toning_midtones_a=1.8252051876070965, toning_midtones_b=-0.44481835992673524,
        toning_white_a=-1.024929752450305, toning_white_b=5.757453705584652,
        toning_highlights_a=-2.893047954371042, toning_highlights_b=6.994444396155444,
        saturation_contrast=1.28603239161253, saturation_stops=0.4723168859308169,
        warp_neutral_protection=0.4761946728436112,
        # Match the old partial blend at the gamut boundary.
        enable_compression=True, compression_knee=.82, compression_edge=1. - .75 * 0.18625874523754024,
        compression_shape=.45, compression_density=1.,
    )
    fields = ("exposure_stops", "radial_density", "radial_hue_offset", "midpoint_density", "midpoint_hue")
    wheel = (
        (-0.07722913282461552, -18.236590122648394, 4.081604554463098, 0.011902596347162842, 18.41616842070944),
        (-0.13734794049125254, -3.1593567559376226, -1.8937680168697284, 0.14173679765579306, 4.378254550002879),
        (-0.6066872012610867, -19.102436151105763, 1.3201104207648768, -0.0789930131041171, 32.03213274535932),
        (-0.41607989438319204, -2.2209782230097517, 16.647272327282025, -0.14410036509334345, 27.696716749427097),
        (-0.31837316839414087, 5.346385672918828, 15.545021374715787, -0.1844687677441298, 37.37142452210716),
        (-0.07842592812257143, 33.64233190772441, 11.459784002399772, -0.23297231287261266, -22.311118158423042),
    )
    for i, values in enumerate(wheel):
        for field, value in zip(fields, values, strict=True):
            settings["ui_" + spec.warp_name(field, i)] = value
    return settings


class InterfaceTests(unittest.TestCase):
    def test_locales_expose_the_same_preview(self):
        expected = spec.controls()
        names = ["ui_mode", *("ui_" + c["name"] for c in expected[:-1]),
                 "ui_density_path", "ui_clip_negative", "ui_tone_curve_overlay"]
        names.insert(names.index("ui_compression_knee"), "ui_compression_model")
        for locale in LOCALES:
            source = oracle.source(locale)
            rows = oracle.ui(locale)
            self.assertNotIn("#include", source)
            self.assertNotIn("compression_transition", source.lower())
            self.assertNotIn("compression_limit", source.lower())
            self.assertNotIn("compression_strength", source.lower())
            self.assertIn("transform(int p_Width,int p_Height,int p_X,int p_Y,float p_R,float p_G,float p_B)", source)
            self.assertNotRegex(source, r"(?i)\b(?:pg_\w*plot|ui_plot|pg_label_|pg_letter|pg_warning_page)")
            self.assertNotIn("tone_curve_overlay", body(source))
            self.assertEqual(body(source), body(oracle.source()))
            self.assertEqual(entry(source), entry(oracle.source()))
            self.assertEqual([c["name"] for c in rows], names)
            self.assertCountEqual(re.findall(r"\bui_\w+", entry(source)), names)
            self.assertEqual(Counter(c["type"] for c in rows), {
                "DCTLUI_COMBO_BOX": 3, "DCTLUI_SLIDER_FLOAT": 64, "DCTLUI_CHECK_BOX": 3,
            })
            self.assertEqual((rows[0]["type"], rows[0]["default"]), ("DCTLUI_COMBO_BOX", 0))
            self.assertEqual((rows[-1]["type"], rows[-1]["default"]), ("DCTLUI_CHECK_BOX", 0))
            self.assertEqual(rows[0]["options"][0], ["PG_OPEN_FORWARD", "PG_OPEN_INVERSE",
                                                     "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709"])
            self.assertEqual((rows[-3]["type"], rows[-3]["default"]), ("DCTLUI_COMBO_BOX", 0))
            self.assertEqual(rows[-3]["options"][0], ["PG_ORIGINAL_LIGHTNESS", "PG_SHARED_PATH"])
            picker = rows[names.index("ui_compression_model")]
            self.assertEqual((picker["type"], picker["default"]), ("DCTLUI_COMBO_BOX", 0))
            self.assertEqual(picker["options"][0], ["PG_SHOULDER_" + letter for letter in "ABCD"])
            physical = [r for r in rows[1:-1] if r["type"] != "DCTLUI_COMBO_BOX"]
            for item, setting in zip(physical, expected, strict=True):
                with self.subTest(locale=locale, name=item["name"]):
                    self.assertEqual(np.float32(item["default"]), np.float32(setting["default"]))
                    if setting["name"] in ("enable_compression", "clip_negative"):
                        self.assertEqual(item["type"], "DCTLUI_CHECK_BOX")
                        self.assertEqual(item["default"], 0)
                    else:
                        self.assertEqual(item["type"], "DCTLUI_SLIDER_FLOAT")
                        for field in ("min", "max", "step"):
                            self.assertEqual(np.float32(item[field]), np.float32(setting[field]))
            labels = [item["label"] for item in rows]
            self.assertEqual(len(labels), len(set(labels)))
            self.assertEqual(re.findall(r'^DEFINE_UI_TOOLTIP\(([^,]+), ".+"\)$', source, re.M), labels)
        for en, zh in zip(oracle.ui(), oracle.ui("zh_HANS"), strict=True):
            self.assertNotEqual(en["label"], zh["label"])
            if "options" in en:
                self.assertEqual(en["options"][0], zh["options"][0])
                self.assertNotEqual(en["options"][1], zh["options"][1])

    def test_gamut_output_slider_contract(self):
        expected = {
            "ui_compression_knee": (.65, 0., .99999, .00001),
            "ui_compression_edge": (.25, .125, .99, .00001),
            "ui_compression_shape": (0., -1., 1., .001),
            "ui_compression_density": (0., -1., 1., .001),
        }
        self.assertEqual(set(ref.OUTPUT), {*expected, "ui_enable_compression", "ui_clip_negative"})
        for locale in LOCALES:
            actual = {item["name"]: tuple(item[k] for k in ("default", "min", "max", "step"))
                      for item in oracle.ui(locale) if item["name"].startswith("ui_compression_")
                      and item["type"] == "DCTLUI_SLIDER_FLOAT"}
            self.assertEqual(actual, expected)

    def test_physical_controls_cover_the_fitted_grade(self):
        controls = [r for r in oracle.ui()[1:-1] if r["type"] != "DCTLUI_COMBO_BOX"]
        names = {item["name"] for item in controls}
        self.assertEqual(names, set(ref.mixed() | ref.OUTPUT))
        self.assertEqual(names - {"ui_clip_negative"}, set(fitted_grade()))
        for axis in ("cr", "yb"):
            self.assertEqual(spec.LIMITS[axis + "_heading"], (-180., 180.))
            self.assertEqual(spec.LIMITS[axis + "_spread"], (-100., 150.))
        self.assertEqual([d.key for pair in ref.MODELS for d in pair],
                         [f"B17-{model}-{path}" for model in "ABCD" for path in ("original", "shared")])
        self.assertTrue(ref.DESIGN.fixed_transition)
        np.testing.assert_allclose(ref.DESIGN.reset[9:12], list(spec.DESTINATIONS.values()), rtol=1.e-10)
        self.assertAlmostEqual(spec.MAX_BLACK, ref.DESIGN.locations[6] * (1. - np.sqrt(.1)))
        defaults = ref.slider_values(ref.DESIGN.reset)
        for item in controls:
            self.assertEqual(np.float32(defaults[item["name"]]), np.float32(item["default"]))
        fitted = fitted_grade()
        decoded = ref.slider_values(ref.parameters(fitted), enable_compression=True)
        for name, value in fitted.items():
            self.assertAlmostEqual(decoded[name], float(np.float32(value)), places=10, msg=name)


class ToneCurveOverlayTests(unittest.TestCase):
    @staticmethod
    def equivalent_j(nits):
        power = (spec.FL * np.asarray(nits) / 203.)**.42
        response = 400. * power / (27.13 + power)
        return 100. * (3.05 * response / spec.AW)**spec.GAMMA

    def test_default_stroke_spans_frame_and_antialiases(self):
        # Width and height differ, so a square panel could not pass these endpoints.
        x, y = [0, 100, 200, 100, 100], [100, 50, 0, 51, 60]
        black = np.zeros((len(x), 3), dtype="f4")
        visible = oracle.run(black, ui(tone_curve_overlay=1), x=x, y=y, width=201, height=101)
        np.testing.assert_allclose(visible[:3], np.tile(ref.WHITE, (3, 1)), atol=2.e-6)
        self.assertGreater(visible[3, 1], 0.)
        self.assertLess(visible[3, 1], 1.)
        np.testing.assert_array_equal(visible[4], black[4])
        np.testing.assert_array_equal(oracle.run(black, x=x, y=y, width=201, height=101), black)

    def test_edited_and_inverse_curves_match_neutral_tone(self):
        width, height = 1601, 901
        ceiling = self.equivalent_j(1000.)
        low, mid, high = spec.DESTINATIONS.values()
        nits = np.array([.7, low * 2., 20., mid * .5, 70., 145., 203., 300., high * 2., 780., 1000.])
        edit = ui(input_low_midtones_ev=1., input_midtones_ev=-1., input_highlights_ev=1.,
                  shadow_contrast=1.5, midtone_contrast=-1.5)
        black = np.zeros((len(nits), 3), dtype="f4")
        for mode in (0, 1):
            with self.subTest(mode=mode):
                settings = edit | ui(mode=mode)
                out_nits = 203. * ref.apply((nits / 203.)[:, None] * ref.WHITE, settings)[:, 1]
                inside = out_nits < 1000.
                if mode == 0:
                    np.testing.assert_allclose(out_nits[[1, 3, 6, 8]], [low, mid, 203., high], rtol=5.e-6)
                x = np.rint((width - 1) * self.equivalent_j(nits[inside]) / ceiling).astype(int)
                y = np.rint((height - 1) * (1. - self.equivalent_j(out_nits[inside]) / ceiling)).astype(int)
                settings |= ui(tone_curve_overlay=1)
                marked = oracle.run(black[inside], settings, x=x, y=y, width=width, height=height)
                self.assertGreater(marked[:, 1].min(), .7)
                away_y = np.where(y >= 12, y - 12, y + 12)
                away = oracle.run(black[inside], settings, x=x, y=away_y, width=width, height=height)
                np.testing.assert_array_equal(away, black[inside])

    def test_highlights_leave_the_frame_without_a_flat_line(self):
        # Moving the source Highlights close to 203 nits sends the tail beyond 1,000 nits.
        width, height = 1601, 901
        tone = ui(input_highlights_ev=-.4)
        peak = np.array([1000. / 203. * ref.WHITE])
        exit_nits = 203. * ref.apply(peak, tone | ui(mode=1))[0, 1]
        exit_x = int(np.rint((width - 1) * self.equivalent_j(exit_nits) / self.equivalent_j(1000.)))
        self.assertLess(exit_x, width - 100)
        black = np.zeros((3, 3), dtype="f4")
        result = oracle.run(black, tone | ui(tone_curve_overlay=1), x=[exit_x, width - 2, width - 1],
                            y=0, width=width, height=height)
        self.assertGreater(result[0, 1], .7)
        np.testing.assert_array_equal(result[1:], black[1:])

    def test_other_stages_change_only_the_backdrop(self):
        black = np.zeros((3, 3), dtype="f4")
        frame = dict(x=50, y=[50, 51, 60], width=101, height=101)
        overlay = ui(tone_curve_overlay=1)
        opacity = oracle.run(black, overlay, **frame)[:, 1:2]
        edit = ui(exposure=-1., merged_black_level=12., saturation_stops=.5)
        graded = oracle.run(black, edit, **frame)
        composited = oracle.run(black, edit | overlay, **frame)
        self.assertGreater(graded[:, 1].min(), 0.)
        np.testing.assert_allclose(composited, (1. - opacity) * graded + opacity * ref.WHITE, atol=2.e-6)

    def test_errors_and_degenerate_frames_are_not_painted(self):
        overlay = ui(tone_curve_overlay=1)
        frame = dict(x=50, y=50, width=101, height=101)
        for pixels, settings in (
            (PIXELS, ui(shadow_contrast=-3.1)),
            (PIXELS, ui(mode=1, cr_spread=-100.)),
            ([[np.nan, 0., 0.], [0., np.inf, 0.]], {}),
        ):
            diagnostic = oracle.run(pixels, settings, **frame)
            np.testing.assert_allclose(diagnostic, np.tile(ref.REC709 @ [1., 0., 1.], (len(pixels), 1)), rtol=1.e-6)
            np.testing.assert_array_equal(oracle.run(pixels, settings | overlay, **frame).view("u4"),
                                          diagnostic.view("u4"))
        # The same XYZ can also be an ordinary valid pixel.
        np.testing.assert_allclose(oracle.run(diagnostic, overlay, **frame),
                                   np.tile(ref.WHITE, (len(diagnostic), 1)), atol=2.e-6)
        pixels = np.array([[0., -0., 0.], [-.3, 2., 3.]], dtype="f4")
        for width, height in ((1, 1), (1, 101), (101, 1)):
            disabled = oracle.run(pixels, overlay, x=0, y=0, width=width, height=height)
            np.testing.assert_array_equal(disabled.view("u4"), pixels.view("u4"))


class NumericalTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected, inputs):
        self.assertTrue(np.isfinite(expected).all())
        self.assertTrue(np.isfinite(actual).all())
        ratio = np.max(abs(actual.astype(np.float64) - expected), axis=-1) / ref.tolerance(expected)
        i = int(np.argmax(ratio))
        self.assertLessEqual(ratio[i], 1., (inputs[i], actual[i], expected[i]))

    def compare(self, values, controls):
        pixels = np.asarray(values, dtype=np.float32)
        actual = oracle.run(pixels, controls)
        self.assert_xyz_close(actual, ref.apply(pixels, controls), pixels)
        return actual

    def round_trip(self, values, controls):
        pixels = np.asarray(values, dtype=np.float32)
        forward = self.compare(pixels, controls)
        inverse = self.compare(forward, controls | ui(mode=1))
        self.assert_xyz_close(inverse, pixels, pixels)
        return forward

    def test_bit_exact_bypass_and_unused_output_controls(self):
        pixels = np.vstack([PIXELS, [[0., -0., 0.], [-2048., 3., 128.], [-1., -2., -3.],
                                    [1.e-25, -1.e-25, 1.e12], [np.finfo("f4").max, 1., 0.]]]).astype("f4")
        for mode in (0, 1):
            edited = ref.mixed() | ui(mode=mode)
            expected = oracle.run(PIXELS, edited)
            for extra in ({}, ref.OUTPUT | ui(clip_negative=1, density_path=1), ui(density_path=2),
                          ui(compression_knee=np.inf),
                          ui(enable_compression=1, compression_knee=1.), ui(compression_model=4)):
                result = oracle.run(pixels, ui(mode=mode) | extra)
                np.testing.assert_array_equal(result.view("u4"), pixels.view("u4"))
                np.testing.assert_array_equal(oracle.run(PIXELS, edited | extra).view("u4"), expected.view("u4"))

    def test_signed_hdr_open_grade_and_inverse(self):
        controls = ref.mixed()
        self.assertLessEqual(np.max(ref.open_round_trip_errors(PIXELS, controls)), ref.ROUNDTRIP_TOLERANCE)
        self.round_trip(PIXELS, controls)
        inverse = self.compare(PIXELS, controls | ui(mode=1))
        self.assert_xyz_close(oracle.run(inverse, controls), PIXELS, PIXELS)
        hdr = np.array([-13., 2048.])[:, None] * ref.WHITE * [1.02, 1., .98]
        result = self.round_trip(hdr, ui(exposure=1., cr_heading=0., yb_heading=-8.))
        self.assertLess(result[0].max(), 0.)
        self.assertGreater(result[1].min(), 1024.)

    def test_linear_headings_rotate_only_their_own_target(self):
        # The directional references lie 30% of the way from D65 to Rec.709 red and blue.
        white = np.array([.3127, .329])
        offsets = .3 * (np.array([[.640, .330], [.150, .060]]) - white)
        xy = np.vstack((white + offsets, white))
        samples = np.column_stack((xy, 1. - xy.sum(axis=1))) / xy[:, 1, None]
        for i, (name, degrees) in enumerate((("ui_cr_heading", 112.), ("ui_yb_heading", -123.))):
            with self.subTest(control=name):
                result = self.round_trip(samples, {name: degrees})
                angle = np.deg2rad(degrees)
                c, s = np.cos(angle), np.sin(angle)
                expected = xy.copy()
                expected[i] = white + np.array([[c, -s], [s, c]]) @ offsets[i]
                actual = result[:, :2] / result.sum(axis=1, keepdims=True)
                np.testing.assert_allclose(actual, expected, rtol=0., atol=5.e-7)
                np.testing.assert_allclose(result[:, 1], 1., rtol=0., atol=5.e-7)

    def test_collapsed_linear_axes_allow_forward_and_reject_inverse(self):
        for edit in (ui(cr_spread=-100.), ui(yb_spread=-100.), ui(cr_spread=-100., yb_spread=-100.)):
            with self.subTest(edit=edit):
                self.compare(PIXELS, edit)
                self.assert_diagnostic(edit | ui(mode=1))

    def test_fitted_look_in_open_and_ap1_modes(self):
        settings = fitted_grade()
        samples = np.vstack([PIXELS, ref.polar(20., [30., 90., 160.], 15.)])
        opened = self.compare(samples, settings)
        output = self.compare(samples, settings | ui(mode=2))
        self.assertGreater(np.max(abs(opened - output)), .001)

    def test_ap1_fit_and_primary_rays(self):
        axis = np.linspace(0., 1., 9)
        grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
        samples = np.vstack([grid * gain for gain in (.01, 1., 10.)]) @ ref.REC709.T
        samples = np.unique(samples.astype("f4"), axis=0)
        primaries = np.vstack([np.eye(3) * gain for gain in np.geomspace(.001, 1000., 64)])
        primaries = primaries @ np.linalg.inv(ref.ap1_guard.gamut_matrix("ap1")).T
        primary_edit = ui(enable_compression=1, compression_edge=.32, compression_shape=-1.,
                          compression_density=-1.)
        for model, designs in enumerate(ref.MODELS):
            for path, design in enumerate(designs):
                for inputs, edit in ((samples, fitted_grade()), (primaries, primary_edit)):
                    settings = edit | ui(mode=2, compression_model=model, density_path=path)
                    actual = self.compare(inputs, settings)
                    # Reuse a single compiled JAX shape per model and path.
                    padded = np.pad(inputs, ((0, len(samples) - len(inputs)), (0, 0)))
                    expected = ref.fit_ap1(padded, settings)[:len(inputs)]
                    self.assert_xyz_close(actual, expected, inputs)
                    error = np.max(abs(actual - expected), axis=1) / np.max(abs(expected), axis=1)
                    print(f"{design.key} AP1 vs LUT-fit on {len(inputs)} samples, "
                          f"max relative XYZ error {error.max():.6%}")

    def test_signed_tone_anchors_and_independent_contrasts(self):
        low, mid, high = spec.DESTINATIONS.values()
        target = np.array([low, mid, 203., high])
        source = target * [2., .5, 1., 2.]
        samples = np.r_[source, -source][:, None] / 203. * ref.WHITE
        expected = np.r_[target, -target][:, None] / 203. * ref.WHITE
        for sign in (-1., 1.):
            settings = ui(input_low_midtones_ev=1., input_midtones_ev=-1., input_highlights_ev=1.,
                          shadow_contrast=sign, midtone_contrast=-sign)
            self.assert_xyz_close(self.compare(samples, settings), expected, samples)
            self.round_trip(PIXELS, settings)

    def test_black_and_independent_toning_knots(self):
        end = ref.DESIGN.locations[6]
        levels = np.array([0., .5, 4., 14., end / 2., end, 95., 150., 240.])
        neutral = ref.polar(np.r_[-levels[:0:-1], levels], 0., 0.)
        raised = self.compare(neutral, ui(merged_black_level=spec.MAX_BLACK))
        self.assertTrue(np.all(np.diff(raised[:, 1]) > 0.))
        self.assertGreater(raised[len(levels) - 1, 1], 0.)
        self.round_trip(neutral, ui(merged_black_level=3.))
        knots = np.array([0., .25 * spec.TONING_J[0], *spec.TONING_J, 1.25 * spec.TONING_J[-1]])
        tones = {k: v for k, v in ref.mixed().items() if k.startswith("ui_toning_")}
        self.round_trip(ref.polar(np.r_[knots, -knots], 17., 58.), tones)

    def test_regional_fades_and_saturation_conjugation(self):
        levels = np.array([0., 2., 18., 48., 70., 81., 95., 105., 120., 140., 190.])
        probes = ref.polar(np.r_[levels, -levels][:, None], [.1, 4., 32.], 58.)
        for sign in (-1., 1.):
            regional = ui(shadow_saturation=sign * 1.6, highlight_saturation=-sign * 1.6)
            self.round_trip(probes, regional)
            combined = regional | ui(saturation_stops=sign * .6, saturation_contrast=1.35)
            self.round_trip(probes, combined)
        # At fixed H-K brightness the two supports do not overlap.
        samples = ref.polar([8., 140.], [2., 23.], 25.)
        shadow, highlight = ui(shadow_saturation=1.25), ui(highlight_saturation=-.95)
        both = self.compare(samples, shadow | highlight)
        for i, edit in enumerate((shadow, highlight)):
            changed = self.compare(samples, edit)
            np.testing.assert_array_equal(changed[i], both[i])
            self.assertGreater(np.max(abs(changed[1 - i] - both[1 - i])), 1.e-6)

    def test_open_slider_limits(self):
        probes = np.vstack([PIXELS, ref.polar(45., 28., np.arange(0., 360., 15.)),
                            ref.polar(spec.TONING_J, 6., 25.)])
        rotations = ["ui_warp_radial_hue_offset_" + hue for hue in spec.HUES]
        sliders = [item for item in oracle.ui()
                   if item["type"] == "DCTLUI_SLIDER_FLOAT" and item["name"] not in ref.OUTPUT]
        self.assertEqual(len(sliders), 60)
        for item in sliders:
            key = item["name"]
            if key in rotations[1:]:
                continue
            for bound in ("min", "max"):
                with self.subTest(control=key, bound=bound):
                    value = item[bound]
                    # The hue wheel must keep its winding. At minimum Midtones
                    # the first source must move down enough to keep its gap.
                    edits = dict.fromkeys(rotations, value) if key == rotations[0] else {key: value}
                    if key == "ui_input_midtones_ev" and bound == "min":
                        edits.update(ui(input_low_midtones_ev=-9.))
                    if key == "ui_warp_neutral_protection":
                        edits.update(ui(warp_exposure_stops_red=1.))
                    self.compare(probes, edits)

    def test_output_uses_the_selected_gamut(self):
        levels = np.array([2., 30., 75., 120., 500.])
        samples = ref.polar(np.r_[levels, -levels][:, None], [5., 45., 85.], 32.)
        settings = ui(enable_compression=1, compression_knee=.1)
        outputs = {mode: self.compare(samples, settings | ui(mode=mode)) for mode in ref.GAMUTS}
        for left, right in ((2, 3), (2, 4), (3, 4)):
            with self.subTest(left=left, right=right):
                self.assertGreater(np.max(abs(outputs[left] - outputs[right])), .001)

    def test_output_slider_limits_and_bypass(self):
        levels = np.array([.001, 2., 30., 75., 120., 500.])
        j = np.r_[levels, -levels][:, None]
        for mode, gamut in ref.GAMUTS.items():
            capacity = ref.b16_capacity.capacity(32., j, gamut)
            samples = ref.polar(j, capacity * [.5, .8, 1., 1.2, 4.], 32.).astype("f4")
            for model in range(4):
                settings = ui(mode=mode, compression_model=model, compression_density=1.)
                bypass = self.compare(samples, settings)
                np.testing.assert_array_equal(bypass.view("u4"), samples.view("u4"))
                for path in range(2):
                    for knee, edge in ((0., .125), (.99999, .99), (0., .99), (.99999, .125)):
                        for sign in (-1., 1.):
                            edit = settings | ui(enable_compression=1, density_path=path, compression_knee=knee,
                                                 compression_edge=edge, compression_shape=sign,
                                                 compression_density=sign)
                            with self.subTest(gamut=gamut, model=model, path=path, knee=knee, edge=edge, sign=sign):
                                result = self.compare(samples, edit)
                                self.assertGreater(np.max(abs(result - bypass)), 1.e-6)

    def test_shared_reset_and_shape_control(self):
        j, hue = 75., 32.
        for mode, gamut in ref.GAMUTS.items():
            capacity = ref.b16_capacity.capacity(hue, j, gamut)
            samples = ref.polar(j, capacity * np.array([.5, .8, 1., 1.5, 4.]), hue).astype("f4")
            settings = ui(mode=mode, enable_compression=1)
            reset = oracle.run(samples, settings)
            for model in range(4):
                with self.subTest(gamut=gamut, model=model):
                    edit = settings | ui(compression_model=model)
                    np.testing.assert_array_equal(oracle.run(samples, edit), reset)
                    low, high = [self.compare(samples, edit | ui(compression_shape=sign)) for sign in (-1., 1.)]
                    if model in (0, 1):
                        np.testing.assert_array_equal(low, reset)
                        np.testing.assert_array_equal(high, reset)
                        continue
                    points = [ref.chart.reference_enter(xyz.astype("f8") @ ref.linear.XYZ_D65_TO_AP1.T)
                              for xyz in (low, high)]
                    change = np.diff([np.linalg.norm(q[:, 1:], axis=1) / capacity for q in points], axis=0)[0]
                    self.assertLess(abs(change[2]), 1.e-5)
                    if model == 2:
                        self.assertGreater(change[1], .001)
                        self.assertTrue(np.all(change[3:] < -.001))
                    else:
                        np.testing.assert_array_equal(low[:2], high[:2])
                        self.assertTrue(np.all(change[3:] > .001))

    def test_protection_holds_the_edge_output_fixed(self):
        j, hue = 75., 65.
        for mode, gamut in ref.GAMUTS.items():
            capacity = ref.b16_capacity.capacity(hue, j, gamut)
            samples = ref.polar(j, capacity * np.array([.5, 1.]), hue).astype("f4")
            radii = []
            for protection in (0., .4, .65, .99999):
                edit = ui(mode=mode, enable_compression=1, compression_model=1, compression_knee=protection)
                xyz = self.compare(samples, edit)
                q = ref.chart.reference_enter(xyz.astype("f8") @ ref.linear.XYZ_D65_TO_AP1.T)
                radii.append(np.linalg.norm(q[:, 1:], axis=1) / capacity)
            np.testing.assert_allclose(np.array(radii)[:, 1], .7375, atol=2.e-5)
            self.assertGreater(radii[-1][0] - radii[0][0], .01)

    def test_default_shoulder_approaches_the_gamut_boundary(self):
        j, degrees, knee = 75., 32., .65
        angle = np.deg2rad(degrees)
        ray = np.array([[j, np.cos(angle), np.sin(angle)]])
        multiples = np.array([.25, .85, 1., 4., 64.])
        for mode, gamut in ref.GAMUTS.items():
            with self.subTest(mode=mode):
                matrix = ref.ap1_guard.gamut_matrix(gamut)
                exact, = ref._boundary(ray, np.ones(1), matrix)
                boundary = ref.b16_capacity.capacity(degrees, j, gamut)
                self.assertLessEqual(boundary, exact)
                self.assertGreater(boundary, .97 * exact)
                samples = ref.polar(j, boundary * multiples, degrees).astype("f4")
                result = oracle.run(samples, ui(mode=mode, compression_knee=knee, enable_compression=1))
                points = ref.chart.reference_enter(result.astype("f8") @ ref.linear.XYZ_D65_TO_AP1.T)
                chroma = np.linalg.norm(points[:, 1:], axis=1) / boundary
                excess = multiples[1:] - knee
                expected = knee + excess / (1. + np.sqrt(excess / (1. - knee)))**2
                np.testing.assert_array_equal(result[0].view("u4"), samples[0].view("u4"))
                np.testing.assert_allclose(points[:, 0], j, atol=1.e-3, rtol=0.)
                np.testing.assert_allclose(chroma[1:], expected, atol=2.e-4, rtol=0.)
                self.assertTrue(np.all((result @ matrix.T) >= 0.))
                self.assertTrue(np.all(np.diff(chroma) > 0.))
                self.assertLess(chroma[-1], 1.)
                self.assertGreater(chroma[-1], .95)

    def test_density_sweep_preserves_relative_chroma_at_output_lightness(self):
        # Exercise all hue sectors and the 0/360 seam over both sides
        # of the reciprocal shadow join. Measure before optional clipping.
        hue = np.arange(-180., 180., 5.)
        j = np.array([2., 50., 100., 250., 1200.])[:, None]
        for mode, gamut in ref.GAMUTS.items():
            matrix = ref.ap1_guard.gamut_matrix(gamut)
            boundary = ref.b16_capacity.capacity(hue, j, gamut)
            inputs = ref.polar(j, 1.5 * boundary, hue).astype("f4")
            for path in (0, 1):
                results = []
                for density in np.linspace(-1., 1., 9):
                    edit = ui(mode=mode, density_path=path, enable_compression=1,
                              compression_knee=.65, compression_density=density)
                    with self.subTest(mode=mode, path=path, density=density):
                        xyz = self.compare(inputs, edit)
                        self.assertTrue(np.all(xyz @ matrix.T >= 0.))
                        points = ref.chart.reference_enter(xyz.astype("f8") @ ref.linear.XYZ_D65_TO_AP1.T)
                        angle = np.rad2deg(np.arctan2(points[:, 2], points[:, 1]))
                        capacity = ref.b16_capacity.capacity(angle, points[:, 0], gamut)
                        expected = .65 + .85 / (1. + np.sqrt(.85 / .35))**2
                        np.testing.assert_allclose(np.linalg.norm(points[:, 1:], axis=1) / capacity,
                                                   expected, rtol=2.e-4)
                        results.append(points[:, 0])
                self.assertTrue(np.all(np.diff(results, axis=0) < 0.))

    def test_optional_negative_clip_follows_output(self):
        rgb = np.array([[.2, .75, -.4], [-.6, -.2, -.1], [4., .8, .12], [0., 0., 0.]])
        for mode, gamut in ref.GAMUTS.items():
            matrix = ref.ap1_guard.gamut_matrix(gamut)
            samples = (rgb @ np.linalg.inv(matrix).T).astype("f4")
            with self.subTest(mode=mode):
                np.testing.assert_array_equal(oracle.run(samples, ui(mode=mode)), samples)
                clipped = self.compare(samples, ui(mode=mode, clip_negative=1))
                np.testing.assert_allclose(clipped @ matrix.T, np.maximum(rgb, 0.), atol=5.e-6)
                settings = ref.mixed() | ref.OUTPUT | ui(mode=mode)
                compressed = self.compare(samples, settings)
                clipped = self.compare(samples, settings | ui(clip_negative=1))
                np.testing.assert_allclose(clipped @ matrix.T, np.maximum(compressed @ matrix.T, 0.),
                                           atol=5.e-6)

    def assert_diagnostic(self, settings, pixels=PIXELS[:2]):
        # Exercise every rejected input at all four corners and the centre.
        positions = [(0, 0), (1919, 0), (960, 540), (0, 1079), (1919, 1079)]
        x, y = np.repeat(positions, len(pixels), axis=0).T
        result = oracle.run(np.tile(pixels, (len(positions), 1)), settings, x=x, y=y)
        expected = ref.REC709 @ [1., 0., 1.]
        np.testing.assert_allclose(result, np.broadcast_to(expected, result.shape), rtol=1.e-6)
        np.testing.assert_array_equal(result, np.broadcast_to(result[0], result.shape))

    def test_grade_is_independent_of_frame_size_and_pixel_position(self):
        for mode in range(5):
            with self.subTest(mode=mode):
                settings = ref.mixed() | ref.OUTPUT | ui(mode=mode)
                expected = oracle.run(PIXELS, settings, width=1, height=1, x=0, y=0)
                for width, height in ((640, 500), (3840, 2160)):
                    x = np.resize([0, width // 2, width - 1], len(PIXELS))
                    y = np.resize([0, height // 2, height - 1], len(PIXELS))
                    actual = oracle.run(PIXELS, settings, width=width, height=height, x=x, y=y)
                    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))

    def test_invalid_controls_and_nonfinite_inputs(self):
        # Even distinct sources must have at least 0.1 J_A between them.
        near = np.log2(spec.nits(spec.TONE_J[0] + .05) / spec.DESTINATIONS["midtones"])
        for mode in (0, 1):
            for edit in (ui(input_midtones_ev=near), ui(input_low_midtones_ev=2., input_midtones_ev=-2.),
                         ui(shadow_contrast=-3.1), ui(midtone_contrast=3.1), ui(toning_white_a=np.inf),
                         ui(shadow_saturation=-1.61), ui(highlight_saturation=1.61),
                         ui(saturation_stops=np.nan), ui(saturation_contrast=0.),
                         ui(cr_heading=181.), ui(yb_heading=-181.), ui(cr_spread=-101.), ui(yb_spread=151.),
                         ui(warp_radial_hue_offset_red=60.), ui(warp_neutral_protection=.007)):
                with self.subTest(mode=mode, edit=edit):
                    self.assert_diagnostic(ui(mode=mode) | edit)
        for mode in ref.GAMUTS:
            for edit in (ui(enable_compression=2), ui(compression_model=-1), ui(compression_model=4),
                         ui(compression_edge=.124), ui(compression_edge=.991), ui(compression_edge=np.nan),
                         ui(compression_shape=-1.1), ui(compression_shape=1.1), ui(compression_shape=np.nan),
                         ui(compression_knee=-.01), ui(compression_knee=.999995),
                         ui(compression_knee=1.), ui(compression_knee=1.2), ui(compression_knee=np.nan),
                         ui(compression_density=-1.1), ui(compression_density=np.nan), ui(clip_negative=2),
                         ui(density_path=-1), ui(density_path=2)):
                with self.subTest(mode=mode, edit=edit):
                    self.assert_diagnostic(ui(mode=mode) | edit)
        for mode in (-1, 5):
            self.assert_diagnostic(ui(mode=mode))
        self.assert_diagnostic({}, [[np.nan, .5, .6], [.2, np.inf, 1.], [-np.inf, 0., 0.]])
