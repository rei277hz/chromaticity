"""Check the numerical behavior of the DCTLs shipped alongside the extension."""

from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import ToningSettings, ToneSettings, Warp6Settings, prepare_tone
from color_tools.features.vectorscope import warp_geometry
from tests.support import dctl, oracle


RESOURCES = files("tests.perceptual_grade_blender")


class ReleaseDCTLParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((RESOURCES / "precision.json").read_text(encoding="utf-8"))

    def test_both_editions_use_the_measured_transform(self):
        # The host compiles the English edition. The release bundle test checks
        # both archived files byte for byte against these generated sources.
        sources = RESOURCES / "dctl"
        english = (sources / dctl.filename("en")).read_text(encoding="utf-8")
        chinese = (sources / dctl.filename("zh_HANS")).read_text(encoding="utf-8")
        self.assertEqual(dctl.body(chinese), dctl.body(english))
        self.assertEqual(dctl.entry(chinese), dctl.entry(english))
        controls = dctl.controls(english)
        # The mixed AP1 grade exercises the open controls and the output limiter.
        self.assertEqual({item["name"] for item in controls}, set(self.report["controls"]["ap1"]))
        for en, zh in zip(controls, dctl.controls(chinese), strict=True):
            # Labels and translated option text are the only localized fields.
            with self.subTest(control=en["name"]):
                for control in (en, zh):
                    del control["label"]
                    if "options" in control:
                        control["options"] = control["options"][0]
                self.assertEqual(zh, en)

    def test_a02_1000_parity_and_open_round_trips(self):
        report = self.report
        self.assertEqual(report["model"], "A02-1000")
        self.assertGreaterEqual(report["samples"], 2190)
        self.assertEqual(report["xyz_relative_limit"], .001)
        self.assertEqual(report["xyz_absolute_floor"], 1.e-7)
        self.assertEqual(set(report["results"]), {
            "open", "inverse", "ap1", "rec2020", "rec709", "open_round_trip", "inverse_round_trip",
        })
        for case, result in report["results"].items():
            with self.subTest(case=case):
                self.assertEqual(result["failed_pixels"], 0, result["worst"])
                self.assertLessEqual(result["maximum_tolerance_fraction"], 1., result["worst"])
        self.assertTrue(report["passed"])
        reference = report["fp64_reference_round_trip"]
        self.assertEqual(reference["space"], "AP1")
        self.assertEqual(reference["tolerance"], 2.e-8)
        self.assertEqual(reference["failed_pixels"], 0)
        self.assertLessEqual(reference["maximum_normalized_error"], reference["tolerance"])

    @staticmethod
    def _warning_sample_points():
        width, height = 640, 500
        scale = min(width / 380., height / 410.)
        # The fixed white-to-highlight segment is away from the warning label.
        radius_ratio = .75 * .9 / np.sqrt((1. - .9) * (1. + .9))
        radius = 150. * radius_ratio / np.hypot(1., radius_ratio)
        red_angle = np.radians(30. + 181.)
        red_anchor = np.array((150. - radius * np.sin(red_angle),
                               150. - radius * np.cos(red_angle)))
        red_ring_sample = red_anchor + np.array((3.35, 0.))
        yellow_anchor = np.array((150. - radius, 150.))
        yellow_ring_sample = yellow_anchor + np.array((3.35, 0.))
        green_angle = np.radians(150.)
        green_anchor = np.array((150. - radius*np.sin(green_angle),
                                 150. - radius*np.cos(green_angle)))
        green_ring_sample = green_anchor + np.array((3.35, 0.))
        local = np.array(((200., 100.), (30., 30.), (270., 30.), (30., 270.), (270., 270.),
                          (150., -37.), (30., 150.), (270., 150.), (150., 30.), (150., 270.),
                          red_ring_sample, yellow_ring_sample, green_ring_sample))
        x = np.rint(.5 * width + scale * (local[:, 0] - 150.) - .5).astype(int)
        y = np.rint(.5 * height + scale * (local[:, 1] - 150.) - .5).astype(int)
        return width, height, x, y

    def _assert_warning_label_visible(self, label, settings, width=640, height=500):
        glyphs = {
            "E": "74747", "H": "55755", "I": "72227", "L": "44447", "M": "57555",
            "N": "57775", "O": "75557", "P": "75744", "R": "75765", "S": "74717",
            "T": "72222", "U": "55557", "V": "55552",
        }
        rows, cols = np.indices((5, 4 * len(label) - 1))
        bitmap = np.zeros((5, 4 * len(label) - 1), dtype=bool)
        for column, letter in enumerate(label):
            for row, encoded in enumerate(glyphs[letter]):
                bits = f"{int(encoded):03b}"
                bitmap[row, 4 * column:4 * column + 3] = [bit == "1" for bit in bits]
        sample_x = width // 2 + 4 * (cols.ravel() - 2 * len(label) + 1)
        sample_y = height // 2 + 4 * (rows.ravel() - 2)
        result = oracle.run(np.zeros((len(sample_x), 3)), settings, width=width, height=height,
                            x=sample_x, y=sample_y).reshape(*bitmap.shape, 3)
        self.assertTrue(bitmap.any())
        np.testing.assert_allclose(result[..., 1][bitmap], 1., atol=1.e-6, rtol=0.)

    def test_range_warnings_force_the_matching_full_screen_diagram(self):
        width, height, x, y = self._warning_sample_points()
        cases = (
            ({"ui_warp_radial_hue_offset_red": 181.}, (0, 0), (1, 4), (2, 2), "HUE"),
            ({"ui_input_shadows_ev": 10.}, (0, 4), (1, 3), (2, 0), "TONE"),
        )
        for invalid, *selectors_and_label in cases:
            selectors, label = selectors_and_label[:-1], selectors_and_label[-1]
            with self.subTest(invalid=invalid):
                results = [
                    oracle.run(np.zeros((len(x), 3)),
                               invalid | {"ui_plot_mode": mode, "ui_plot_placement": placement},
                               width=width, height=height, x=x, y=y)
                    for mode, placement in selectors
                ]
                for result in results:
                    self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(results[0], results[1], atol=1.e-6, rtol=0.)
                np.testing.assert_allclose(results[0], results[2], atol=1.e-6, rtol=0.)

                if label == "HUE":
                    # An invalid red primary's raw position is shown with a
                    # red warning ring, even though its hue gap is invalid.
                    mark = results[0][-3]
                    related = results[0][-2]
                    unrelated = results[0][-1]
                    self.assertGreater(mark[0], .35)
                    self.assertLess(mark[1], .35)
                    self.assertGreater(mark[2], .1)
                    self.assertLess(mark[2], .2)
                    self.assertLess(related[1], .35)
                    self.assertGreater(unrelated[1], .55)
                else:
                    # The Tone Curve's orange identity diagonal is visible in
                    # the sample, where the Warp web has only a dark backdrop.
                    self.assertGreater(results[0][0, 0] - results[0][0, 2], .25)
                self._assert_warning_label_visible(label, invalid)

    def test_nonfinite_range_warning_settings_keep_their_diagram_finite(self):
        width, height = 640, 500
        hue_settings = {"ui_warp_radial_hue_offset_red": float("nan")}
        tone_settings = {"ui_input_shadows_ev": float("inf")}
        for settings in (hue_settings, tone_settings):
            with self.subTest(settings=settings):
                result = oracle.run([[0., 0., 0.]], settings,
                                    width=width, height=height,
                                    x=width // 2, y=height // 2)
                self.assertTrue(np.isfinite(result).all())
        self._assert_warning_label_visible("HUE", hue_settings)
        self._assert_warning_label_visible("TONE", tone_settings)

    def test_low_gain_warp_warning_keeps_the_handle_visible(self):
        width, height = 640, 500
        scale = min(width / 380., height / 410.)
        gain = 1. + .01 * -96.
        ratio = .75 * .9 / np.sqrt((1. - .9) * (1. + .9))
        radius = 150. * ratio * gain / np.hypot(1., ratio * gain)
        angle = np.radians(330.)
        handle = np.array((150. - radius*np.sin(angle), 150. - radius*np.cos(angle)))
        ring = handle + np.array((3.35, 0.))
        x = int(np.rint(.5*width + scale*(ring[0]-150.) - .5))
        y = int(np.rint(.5*height + scale*(ring[1]-150.) - .5))
        settings = {"ui_warp_radial_density_magenta": -96.}
        marker = oracle.run([[0., 0., 0.]], settings, width=width, height=height, x=[x], y=[y])[0]
        self.assertGreater(marker[0], .35)
        self.assertLess(marker[1], .35)
        self.assertGreater(marker[2], .1)
        self.assertLess(marker[2], .2)

        local_x, local_y = np.meshgrid(np.arange(24., 53.), np.arange(-35., -24.))
        title_x = np.rint(.5*width + scale*(local_x.ravel()-150.) - .5).astype(int)
        title_y = np.rint(.5*height + scale*(local_y.ravel()-150.) - .5).astype(int)
        title = oracle.run(np.zeros((len(title_x), 3)), settings, width=width, height=height,
                           x=title_x, y=title_y)
        self.assertTrue(np.any(title[:, 1] > .6))

    def test_tone_plot_tracks_blender_spline_in_every_placement(self):
        tone = ToneSettings(input_ev=(-1., 1., .5), tone_tangent_stops=1.5, shadow_contrast=.5)
        curve = prepare_tone(tone)
        settings = {
            "ui_plot_mode": 1,
            "ui_input_shadows_ev": tone.input_ev[0],
            "ui_input_midtones_ev": tone.input_ev[1],
            "ui_input_highlights_ev": tone.input_ev[2],
            "ui_tone_tangent_stops": tone.tone_tangent_stops,
            "ui_shadow_contrast": tone.shadow_contrast,
        }
        # Graph bounds in a 1000 x 820 frame. Sample columns between the
        # landmark glyphs and compare the orange stroke to Blender's curve.
        frame_width, frame_height = 1000, 820
        corner_scale = min(.30 * frame_width, .52 * frame_height) / 300.
        margin = .02 * min(frame_width, frame_height)
        bounds = []
        for placement in range(4):
            panel_left = (margin if placement in (0, 2)
                          else frame_width - margin - 354. * corner_scale)
            panel_top = (margin if placement in (0, 1)
                         else frame_height - margin - 405. * corner_scale)
            bounds.append((panel_left + 39. * corner_scale,
                           panel_top + 52. * corner_scale, corner_scale))
        full_scale = min(frame_width / 380., frame_height / 410.)
        bounds.append(((frame_width - 300. * full_scale) / 2.,
                       (frame_height - 300. * full_scale) / 2., full_scale))
        for placement, (left, top, scale) in enumerate(bounds):
            with self.subTest(placement=placement):
                side = 300. * scale
                pixels_per_j = side / (100. * curve.target[-1])
                columns = np.floor(left + np.array([20., 36., 48., 86., 116., 145., 165.])
                                   * pixels_per_j).astype(int)
                input_j = (columns + .5 - left) / pixels_per_j
                expected = top + side - curve.remap(input_j) * pixels_per_j
                x, y = np.meshgrid(columns, np.arange(int(top), int(np.ceil(top + side))))
                xyz = oracle.run(np.zeros((x.size, 3)), settings | {"ui_plot_placement": placement},
                                 width=frame_width, height=frame_height, x=x.ravel(), y=y.ravel())
                orange = (xyz[:, 0] - xyz[:, 2] > .2).reshape(x.shape)
                self.assertTrue(orange.any(axis=0).all())
                centers = np.average(y + .5, axis=0, weights=orange)
                np.testing.assert_allclose(centers, expected, atol=1., rtol=0.)

    @staticmethod
    def _warp_plot_bounds(width, height, placement):
        if placement == 4:
            scale = min(width / 380., height / 410.)
            return .5 * width - 150. * scale, .5 * height - 150. * scale, scale
        scale = min(.30 * width, .52 * height) / 300.
        margin = .02 * min(width, height)
        left = margin if placement in (0, 2) else width - margin - 354. * scale
        top = margin if placement in (0, 1) else height - margin - 405. * scale
        return left + 39. * scale, top + 52. * scale, scale

    def _warp_plot_samples(self, settings, placement, points, offsets):
        width, height = 1000, 820
        left, top, scale = self._warp_plot_bounds(width, height, placement)
        chart = np.asarray(points, dtype=np.float64)[..., None, :] * 150. + 150.
        chart = chart + np.asarray(offsets, dtype=np.float64)
        # The editor geometry uses +a upward. DCTL coordinates use +y downward.
        px = left + scale * chart[..., 0]
        py = top + scale * (300. - chart[..., 1])
        # DCTL evaluates at pixel centers, so round after subtracting the half
        # pixel offset. This also handles fractional placement origins.
        xs = np.rint(px - .5).astype(int).ravel()
        ys = np.rint(py - .5).astype(int).ravel()
        values = oracle.run(np.zeros((len(xs), 3)), settings | {"ui_plot_placement": placement},
                            width=width, height=height, x=xs, y=ys)
        return values.reshape(*np.asarray(points).shape[:-1], np.asarray(offsets).shape[0], 3)

    def _assert_warp_handles_match(self, warp, settings):
        view = warp_geometry.web(warp, ToningSettings())
        cardinal = np.array(((3.5, 0.), (-3.5, 0.), (0., 3.5), (0., -3.5)))
        diamond = np.array(((4.3, 0.), (-4.3, 0.), (0., 4.3), (0., -4.3),
                            (2.15, 2.15), (2.15, -2.15), (-2.15, 2.15), (-2.15, -2.15)))
        zero = np.zeros((1, 2))
        offsets = np.concatenate((zero, cardinal, diamond), axis=0)
        # Each sector contributes the midpoint of its first connecting edge.
        edge_points = (view.corners + view.midpoints) * .5

        for placement in range(5):
            with self.subTest(placement=placement):
                anchor_samples = self._warp_plot_samples(
                    settings, placement, view.corners, offsets)
                midpoint_samples = self._warp_plot_samples(
                    settings, placement, view.midpoints, offsets)
                # Marker centers are nearly black at the geometry.web handles.
                np.testing.assert_array_less(anchor_samples[:, 0, 1], .012)
                np.testing.assert_array_less(midpoint_samples[:, 0, 1], .012)
                # The four cardinal samples on each anchor's white circular
                # outline must contain a bright radial sample.
                self.assertTrue(np.all(anchor_samples[:, 1:5, 1].max(axis=1) > .20))
                # The eight cardinal/diagonal samples follow each orange
                # midpoint diamond at Manhattan radius 4.3 plot units.
                self.assertTrue(np.all(midpoint_samples[:, 5:, 1].max(axis=1) > .10))

                edge_samples = self._warp_plot_samples(
                    settings, placement, edge_points, np.zeros((1, 2)))
                # One sample lies midway between each anchor and its sector's
                # midpoint. A small RGB threshold accommodates pixel-center
                # quantization while still requiring the orange edge stroke.
                self.assertTrue(np.all(edge_samples[:, 0, 0] - edge_samples[:, 0, 2] > .12))

    def test_warp_plot_handles_match_blender_geometry(self):
        self._assert_warp_handles_match(Warp6Settings(), {"ui_plot_mode": 2})

    def test_adjusted_warp_plot_handles_match_blender_geometry(self):
        warp = Warp6Settings(
            radial_hue_offset=(20., 0., 0., 0., 0., 0.),
            radial_density=(40., 0., 0., 0., -50., 0.),
            midpoint_hue=(0., 0., -60., 0., 0., 0.),
            midpoint_density=(0., 0., 0., 0., 0., -.7),
        )
        settings = {
            "ui_plot_mode": 2,
            "ui_warp_radial_hue_offset_red": 20.,
            "ui_warp_radial_density_red": 40.,
            "ui_warp_radial_density_blue": -50.,
            "ui_warp_midpoint_hue_green_cyan": -60.,
            "ui_warp_midpoint_density_magenta_red": -.7,
        }
        self._assert_warp_handles_match(warp, settings)
