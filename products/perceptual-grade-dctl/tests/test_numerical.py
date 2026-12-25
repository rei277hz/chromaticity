"""Exercise the installed float32 transform against the live A02 fit model."""
from itertools import product
import unittest

import numpy as np

from tests.support import a02_reference as ref, oracle
from tests.support.a02_reference import ui


PIXELS = np.array([[.25, .18, .04], [.15, .07, .42], [.5, .8, .2], [3., 1., .8],
                   [-.09, -.07, -.04], [-.16, .23, .63], [0., 0., 0.],
                   [1.e-6, 2.e-6, 5.e-6], [15., 24., 51.]], dtype=np.float32)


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

    def assert_diagnostic(self, settings, pixels=PIXELS[:2]):
        # Two stripes away from the lettering at the centre of the frame.
        for x, level in ((0, .06), (60, 1.)):
            expected = ref.REC709 @ [level, 0., level]
            np.testing.assert_allclose(oracle.run(pixels, settings, x=x),
                                       np.tile(expected, (len(pixels), 1)), rtol=1.e-6)

    def test_physical_mapping_and_defaults(self):
        native = ref.slider_values(ref.DESIGN.reset)
        declared = {item["name"]: item["default"] for item in oracle.ui()}
        self.assertEqual(declared.pop("ui_mode"), 0)
        self.assertEqual(declared.pop("ui_plot_mode"), 0)
        self.assertEqual(declared.pop("ui_plot_placement"), 1)
        self.assertEqual(native.keys(), declared.keys())
        for key in native:
            with self.subTest(control=key):
                self.assertEqual(np.float32(declared[key]), np.float32(native[key]))
        edits = ref.mixed() | ref.OUTPUT
        self.assertEqual(native.keys(), edits.keys())
        decoded = ref.slider_values(ref.parameters(edits))
        for key, value in edits.items():
            with self.subTest(control=key):
                self.assertAlmostEqual(decoded[key], float(np.float32(value)), places=10)

    def test_open_reset_is_bit_exact_even_with_unused_output(self):
        pixels = np.vstack([PIXELS, [[0., -0., 0.], [-2048., 3., 128.], [-1., -2., -3.],
                                    [1.e-25, -1.e-25, 1.e12], [np.finfo("f4").max, 1., 0.]]]).astype("f4")
        for direction in (0, 1):
            for extra in ({}, ref.OUTPUT, ui(output_shared_limit=np.inf, output_cyan_threshold=-1.)):
                result = oracle.run(pixels, ui(mode=direction) | extra)
                np.testing.assert_array_equal(result.view("u4"), pixels.view("u4"))

    def test_plot_off_is_bit_exact_at_every_placement(self):
        pixels = np.vstack([PIXELS, [[0., -0., 0.], [-2048., 3., 128.],
                                    [1.e-25, -1.e-25, 1.e12]]]).astype("f4")
        for mode in range(5):
            expected = oracle.run(pixels, ui(mode=mode, plot_mode=0))
            for placement in range(5):
                with self.subTest(mode=mode, placement=placement):
                    actual = oracle.run(pixels, ui(mode=mode, plot_mode=0,
                                                   plot_placement=placement))
                    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))

    def test_corner_plots_are_opaque_localized_and_independent_of_input(self):
        grade = ui(exposure=.5, warp_radial_density_red=40.)
        graded = oracle.run(PIXELS, grade)
        # At each corner, the first panel pixel is outside the graph and lies on
        # the opaque card. Its color must not depend on the image or mode.
        for width, height in ((640, 500), (160, 480)):
            margin = .02 * min(width, height)
            side = min(.30 * width, .52 * height)
            panel_width, panel_height = 1.18 * side, 1.35 * side
            for plot, placement in product((1, 2), range(4)):
                left = margin if placement in (0, 2) else width - margin - panel_width
                top = margin if placement in (0, 1) else height - margin - panel_height
                x, y = int(left + 1), int(top + 1)
                settings = ui(plot_mode=plot, plot_placement=placement)
                with self.subTest(width=width, height=height, plot=plot, placement=placement):
                    first = oracle.run([[.1, .2, .3], [4., -.5, 9.]], settings,
                                       width=width, height=height, x=x, y=y)
                    second = oracle.run([[-.9, 3., .04], [0., 0., 0.]], settings | ui(mode=4),
                                        width=width, height=height, x=x, y=y)
                    expected = ref.REC709 @ np.array([.045, .045, .045])
                    np.testing.assert_allclose(first, np.tile(expected, (2, 1)), rtol=0., atol=5.e-7)
                    np.testing.assert_array_equal(first.view("u4"), second.view("u4"))
                    outside = oracle.run(PIXELS, settings | grade,
                                         width=width, height=height, x=width // 2, y=height // 2)
                    np.testing.assert_array_equal(outside.view("u4"), graded.view("u4"))

    def test_full_screen_plot_covers_output_and_ignores_grade_mode(self):
        width, height = 640, 500
        pixels = np.array([[.1, .2, .3], [-.9, 3., .04], [0., 0., 0.]])
        xs, ys = [0, width // 2, width - 1], [0, height // 2, height - 1]
        for plot in (1, 2):
            settings = ui(plot_mode=plot, plot_placement=4)
            baseline = oracle.run(pixels, settings, width=width, height=height, x=xs, y=ys)
            for mode in (1, 2, 3, 4):
                with self.subTest(plot=plot, mode=mode):
                    actual = oracle.run(pixels + 1., settings | ui(mode=mode),
                                        width=width, height=height, x=xs, y=ys)
                    np.testing.assert_array_equal(actual.view("u4"), baseline.view("u4"))

    def test_full_screen_plot_grid_and_vertical_tick_labels_align(self):
        width, height = 640, 500
        scale = min(width / 380., height / 410.)
        grid_step = 300. * 20. / ref.a02_spec.TONE_J[-1]

        def pixel_at(graph_x, graph_y):
            x = int(np.rint(.5 * width - .5 + scale * (graph_x - 150.)))
            y = int(np.rint(.5 * height - .5 + scale * (graph_y - 150.)))
            return x, y

        points = [
            pixel_at(grid_step, 150.),
            pixel_at(grid_step + 3., 150.),
            pixel_at(150., 300. - grid_step),
            pixel_at(150., 300. - grid_step - 3.),
        ]
        xs, ys = zip(*points, strict=True)
        pixels = np.zeros((len(points), 3), dtype=np.float32)
        settings = ui(plot_mode=1, plot_placement=4)
        actual = oracle.run(pixels, settings, width=width, height=height, x=xs, y=ys)
        vertical, vertical_clear, horizontal, horizontal_clear = actual
        np.testing.assert_array_less(vertical_clear, vertical)
        np.testing.assert_array_less(horizontal_clear, horizontal)

        center = 300. - 8. * grid_step
        local_x = np.arange(-21., -7., .7)
        local_y = center + np.arange(-4., 4., .7)
        label_x, label_y = np.meshgrid(local_x, local_y)
        xs = np.rint(.5 * width - .5 + scale * (label_x.ravel() - 150.)).astype(int)
        ys = np.rint(.5 * height - .5 + scale * (label_y.ravel() - 150.)).astype(int)
        samples = np.zeros((len(xs), 3), dtype=np.float32)
        rendered = oracle.run(samples, settings, width=width, height=height, x=xs, y=ys)
        self.assertTrue(np.any(rendered[:, 1] > .2))

    def test_plots_show_forward_geometry_in_every_mode(self):
        width, height = 640, 500
        side = 300. * min(width / 380., height / 410.)
        left, top = .5 * (width - side), .5 * (height - side)
        # Sample across the whole graph so moving individual handles changes the result.
        grid = np.linspace(.05, .95, 51)
        xx, yy = np.meshgrid(left + grid * side, top + grid * side)
        x = np.rint(xx.ravel()).astype(int)
        y = np.rint(yy.ravel()).astype(int)
        pixels = np.zeros((len(x), 3), dtype=np.float32)

        def render(settings):
            return oracle.run(pixels, settings, width=width, height=height, x=x, y=y)

        for plot, edits in (
            (1, ui(input_midtones_ev=1.)),
            (2, ui(warp_radial_hue_offset_red=20., warp_radial_density_blue=-50.,
                   warp_midpoint_hue_green_cyan=-60., warp_midpoint_density_magenta_red=-.7)),
        ):
            settings = ui(plot_mode=plot, plot_placement=4)
            baseline = render(settings)
            for key, value in edits.items():
                with self.subTest(plot=plot, control=key):
                    self.assertTrue(np.any(render(settings | {key: value}) != baseline))

            adjusted = render(settings | edits)
            for mode in (1, 2, 3, 4):
                with self.subTest(plot=plot, mode=mode):
                    actual = render(settings | edits | ui(mode=mode))
                    np.testing.assert_array_equal(actual.view("u4"), adjusted.view("u4"))
            if plot == 2:
                unrelated = ui(warp_exposure_stops_red=1., warp_neutral_protection=.8,
                               toning_midtones_a=4., input_midtones_ev=1.)
                actual = render(settings | edits | unrelated)
                np.testing.assert_array_equal(actual.view("u4"), adjusted.view("u4"))

    def test_plot_diagnostics_take_precedence_and_invalid_selectors_fail(self):
        # The chart cannot mask a diagnostic, and invalid selector values use
        # the standard DCTL error treatment.
        for plot in (1, 2):
            settings = ui(plot_mode=plot, plot_placement=4)
            self.assert_diagnostic(settings | ui(mode=-1))
            self.assert_diagnostic(settings | ui(warp_radial_hue_offset_red=60.))
            self.assert_diagnostic(settings | ui(mode=1, cr_spread=-100.))
            self.assert_diagnostic(settings, [[np.nan, .5, .6]])
        for edit in (ui(plot_mode=-1), ui(plot_mode=3),
                     ui(plot_placement=-1), ui(plot_placement=5)):
            with self.subTest(edit=edit):
                self.assert_diagnostic(ui(plot_mode=1, plot_placement=4) | edit)

    def test_all_controls_and_both_directions(self):
        controls = ref.mixed()
        self.round_trip(PIXELS, controls)
        inverse = self.compare(PIXELS, controls | ui(mode=1))
        self.assert_xyz_close(oracle.run(inverse, controls), PIXELS, PIXELS)
        for mode in ref.GAMUTS:
            with self.subTest(mode=mode):
                self.compare(PIXELS, controls | ref.OUTPUT | ui(mode=mode))

    def test_open_slider_endpoints_against_a02(self):
        # Exercise each sector on both sides of its midpoint and all five Toning anchors.
        probes = np.vstack([PIXELS, ref.polar(45., 28., np.arange(0., 360., 15.)),
                            ref.polar([*ref.DESIGN.locations[2:5], 100., ref.DESIGN.locations[8]],
                                      6., 25.)])
        sliders = [item for item in oracle.ui() if item["type"] == "DCTLUI_SLIDER_FLOAT"]
        rotations = [s["name"] for s in sliders if "radial_hue_offset" in s["name"]]
        for item in sliders:
            key = item["name"]
            edits = {}
            if key in rotations:
                # A single 180-degree rotation would cross its neighbors.
                if key != rotations[0]:
                    continue
            elif key == "ui_input_midtones_ev":
                edits = ui(input_shadows_ev=-2.)
            elif key in ("ui_tone_tangent_stops", "ui_color_follows_contrast"):
                edits = ui(input_midtones_ev=-1.)
            elif key in ("ui_saturation_knee", "ui_compression_slope"):
                edits = ui(sqrt_chroma_compression_strength=.25)
            elif key == "ui_warp_neutral_protection":
                edits = ui(warp_exposure_stops_red=1.)
            for bound in ("min", "max"):
                with self.subTest(control=key, bound=bound):
                    value = item[bound]
                    settings = dict.fromkeys(rotations, value) if key in rotations else edits | {key: value}
                    self.compare(probes, settings)

    def test_linear_signed_hdr_white_projection_and_singular_inverse(self):
        values = np.array([-13., 2048.])[:, None] * ref.WHITE * [1.02, 1., .98]
        result = self.round_trip(values, ui(exposure=1.))
        self.assertLess(result[0].max(), 0.)
        self.assertGreater(result[1].min(), 1024.)
        self.compare(PIXELS, ui(source_x=.8, source_y=.7))
        for key in ("ui_cr_spread", "ui_yb_spread"):
            self.compare(PIXELS, {key: -100.})
            self.assert_diagnostic({key: -100., "ui_mode": 1})

    def test_tone_exact_signed_landmarks_and_linear_tail(self):
        # Raising the source by one stop doubles its nits. The destinations
        # stay fixed, including diffuse white and the 1,000-nit high anchor.
        target = np.array([203. / 1024., 50.75, 203., 1000.])
        source = target * [2., .5, 1., 2.]
        neutral = source[:, None] / 203. * ref.WHITE
        expected = target[:, None] / 203. * ref.WHITE
        settings = ui(input_shadows_ev=1., input_midtones_ev=-1., input_highlights_ev=1.,
                      shadow_contrast=.6, color_follows_contrast=.45)
        for tangent in (-4., 0., 4.):
            with self.subTest(tangent=tangent):
                controls = settings | ui(tone_tangent_stops=tangent)
                samples = np.vstack([neutral, -neutral])
                actual = self.compare(samples, controls)
                self.assert_xyz_close(actual, np.vstack([expected, -expected]), samples)
                self.compare(np.vstack([PIXELS, 12. * ref.WHITE]), controls)
        # Distinct nit values can still need the fitter's 0.1 J_A spacing guard.
        self.compare(PIXELS, ui(input_shadows_ev=4., input_midtones_ev=-3.999))

    def test_warp_seams_half_sectors_and_large_rotations(self):
        h = (np.arange(0., 360., 30.)[:, None] + [-.02, 0., .02]).ravel()
        values = ref.polar(48., 20., h)
        warp = {k: v for k, v in ref.mixed().items() if k.startswith("ui_warp_")}
        warp.update(ui(warp_midpoint_density_magenta_red=-.7, warp_midpoint_hue_magenta_red=65.))
        self.round_trip(values, warp)
        for rotation in (120., 180.):
            # A continuous rotation can straddle the two ends of the UI.
            angles = {k: (v + rotation + 180.) % 360. - 180.
                      for k, v in warp.items() if "radial_hue_offset" in k}
            with self.subTest(rotation=rotation):
                self.round_trip(values, warp | angles)

    def test_warp_exposure_uses_final_hue_and_preserves_neutrals(self):
        # The Red anchor ends at Yellow, where Exposure is +1 EV.
        rotation = {"ui_warp_radial_hue_offset_" + hue: 60.
                    for hue in ("red", "yellow", "green", "cyan", "blue", "magenta")}
        colors = ref.polar(40., [0., 8., 24., 40.], 30.)
        shifted = self.round_trip(colors, rotation | ui(warp_exposure_stops_yellow=1.,
                                                         warp_neutral_protection=.2))
        np.testing.assert_allclose(shifted[0], colors[0], rtol=1.e-5)
        self.assertGreater(np.max(abs(shifted[1:] - oracle.run(colors, rotation)[1:])), .01)

    def test_black_lift_and_toning_on_both_signs(self):
        m = ref.DESIGN.locations[6]
        levels = np.array([0., .5, 4., 14., m / 2., m, 95., 150., 240.])
        neutral = ref.polar(np.r_[-levels[:0:-1], levels], 0., 0.)
        maximum = m * (1. - np.sqrt(.1))
        for lift in (4., maximum):
            raised = self.compare(neutral, ui(merged_black_level=lift))
            self.assertTrue(np.all(np.diff(raised[:, 1]) > 0.))
            self.assertGreater(raised[len(levels) - 1, 1], 0.)
        self.round_trip(neutral, ui(merged_black_level=3.))
        # Include the smooth black fade, the five knots and extrapolation.
        _, _, x, y, z, _, _, _, high, *_ = ref.DESIGN.locations
        knots = np.array([0., .25 * x, x, y, z, 100., high, high * 1.25])
        toning = {key: value for key, value in ref.mixed().items() if key.startswith("ui_toning_")}
        self.round_trip(ref.polar(np.r_[knots, -knots], 17., 58.), toning)

    def test_saturation_gain_and_half_power_compression(self):
        levels = np.array([0., 2., 12., 49., 79.99, 80., 80.01, 120., 300., 1100.])
        colors = ref.polar(np.r_[levels, -levels], 33., 32.)
        for slope in (-.4, 0., .45):
            for knee in (0., .65, .95):
                with self.subTest(slope=slope, knee=knee):
                    self.round_trip(colors, ui(saturation_contrast=1.2, saturation_stops=.25,
                                               sqrt_chroma_compression_strength=.5,
                                               saturation_knee=knee, compression_slope=slope))
        self.compare(PIXELS, ui(sqrt_chroma_compression_strength=np.sqrt(8.), saturation_knee=0.))
        self.assert_diagnostic(ui(sqrt_chroma_compression_strength=2., saturation_knee=0., mode=1),
                               ref.polar(90., 35., 40.))

    def test_cmy_quadratic_shoulders_in_all_gamuts(self):
        for mode, gamut in ref.GAMUTS.items():
            matrix = ref.ap1_guard.gamut_matrix(gamut)
            for i, color in enumerate(("cyan", "magenta", "yellow")):
                with self.subTest(mode=mode, channel=color):
                    settings = ui(mode=mode, output_shared_limit=1.5)
                    settings[f"ui_output_{color}_threshold"] = .4
                    rgb = np.ones((8, 3))
                    rgb[:, i] = [1., .8, .6, .3, 0., -.2, -.5, -.9]
                    pixels = rgb @ np.linalg.inv(matrix).T
                    result = self.compare(pixels, settings) @ matrix.T
                    np.testing.assert_allclose(np.max(result, axis=1), 1., atol=5.e-6)
                    np.testing.assert_allclose(result[:3], rgb[:3], atol=5.e-6)
                    np.testing.assert_allclose(result[-2:, i], 0., atol=5.e-6)
                    self.assertGreater(result[4, i], 0.)
                    for hard in ({"ui_output_shared_limit": 1.}, {f"ui_output_{color}_threshold": 1.}):
                        clipped = self.compare(pixels, settings | hard) @ matrix.T
                        np.testing.assert_allclose(clipped, np.maximum(rgb, 0.), atol=5.e-6)
            probes = [[-2., -.4, -1.], [0., 0., 0.], [2048., 1200., 412.]]
            self.compare(probes @ np.linalg.inv(matrix).T, ref.OUTPUT | ui(mode=mode))

    def test_invalid_settings_and_nonfinite_pixels(self):
        for mode in (0, 1):
            for edit in (ui(input_shadows_ev=4., input_midtones_ev=-4.),
                         ui(input_shadows_ev=5., input_midtones_ev=-4.),
                         ui(saturation_knee=.95, compression_slope=1.),
                         ui(warp_radial_hue_offset_red=60.), ui(warp_radial_hue_offset_red=75.),
                         ui(warp_radial_density_magenta=-96.), ui(warp_neutral_protection=np.nan),
                         ui(toning_white_a=np.inf), ui(saturation_contrast=0.)):
                with self.subTest(mode=mode, edit=edit):
                    self.assert_diagnostic(ui(mode=mode) | edit)
        for edit in (ui(output_cyan_threshold=-.01), ui(output_yellow_threshold=1.01),
                     ui(output_magenta_threshold=np.nan), ui(output_shared_limit=.9),
                     ui(output_shared_limit=2.01), ui(output_shared_limit=np.inf)):
            with self.subTest(edit=edit):
                self.assert_diagnostic(ui(mode=2) | edit)
        for mode in (-1, 5):
            self.assert_diagnostic(ui(mode=mode))
        self.assert_diagnostic({}, [[np.nan, .5, .6], [.2, np.inf, 1.], [-np.inf, 0., 0.]])

    def test_diagnostic_labels(self):
        # Read the rendered center of the frame, including the space between glyphs.
        glyphs = {
            "E": "74747", "H": "55755", "I": "72227", "L": "44447", "M": "57555",
            "N": "57775", "O": "75557", "P": "75744", "R": "75765", "S": "74717",
            "T": "72222", "U": "55557", "V": "55552",
        }
        for label, edit in (
            ("HUE", ui(warp_radial_hue_offset_red=60.)),
            ("HUE", ui(warp_radial_hue_offset_red=60., plot_mode=2, plot_placement=4)),
            ("TONE", ui(input_shadows_ev=4., input_midtones_ev=-4.)),
            ("SLOPE", ui(saturation_knee=.95, compression_slope=1.)),
            ("LIMIT", ui(mode=2, output_shared_limit=.9)),
            ("INVERSE", ui(mode=1, cr_spread=-100.)),
            ("ERROR", ui(mode=-1)),
        ):
            with self.subTest(label=label):
                rows, cols = np.indices((5, 4 * len(label) - 1))
                xyz = oracle.run(np.zeros((rows.size, 3)), edit, width=640, height=500,
                                 x=320 + 4 * (cols.ravel() - 2 * len(label) + 1),
                                 y=250 + 4 * (rows.ravel() - 2))
                expected = ["0".join(f"{int(glyphs[c][r]):03b}" for c in label) for r in range(5)]
                np.testing.assert_allclose(xyz[:, 1].reshape(rows.shape),
                                           np.array([list(line) for line in expected], dtype=float),
                                           atol=1.e-6)
