"""Check the installed Gizmo layout and vectorscope handle geometry."""

from dataclasses import replace
import importlib
from functools import partial
from importlib.resources import files
from itertools import combinations
import math
import numpy as np
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile


class GizmoGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="pg-gizmo-geometry-")
        cls.addClassCleanup(directory.cleanup)
        package_name = "gizmo_geometry_test_extension"
        package = Path(directory.name) / package_name
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, directory.name)
        cls.addClassCleanup(sys.path.remove, directory.name)
        cls.geometry = importlib.import_module(package_name + ".features.vectorscope.geometry")
        cls.tone_geometry = importlib.import_module(package_name + ".features.vectorscope.tone_geometry")
        cls.distribution_geometry = importlib.import_module(
            package_name + ".features.vectorscope.distribution_geometry")
        cls.appearance_scope = importlib.import_module(
            package_name + ".features.vectorscope.appearance_scope")
        cls.display = importlib.import_module(package_name + ".features.vectorscope.display")
        cls.output_geometry = importlib.import_module(package_name + ".features.vectorscope.output_geometry")
        cls.linear = importlib.import_module(package_name + ".color_core.linear")
        cls.settings = importlib.import_module(package_name + ".kernel.settings")
        cls.kernel = importlib.import_module(package_name + ".kernel")

    def test_linear_layout_has_scope_and_exposure_rail(self):
        box = self.geometry.layout("LINEAR", 1200, 900, 1.0)
        self.assertIsNotNone(box)
        for name in ("scope", "exposure"):
            self.assertIn(name, box)
        self.assertNotIn("cr_balance", box)
        self.assertNotIn("yb_balance", box)
        x, y, side, height = box["scope"]
        self.assertEqual(side, height)
        self.assertEqual(side, self.geometry.DEFAULT_LINEAR_SIZE)
        self.assertTrue(self.geometry.contains(box["scope"], (x + 1, y + 1)))
        self.assertLess(box["exposure"][0] + box["exposure"][2], x)

    def tone_boxes(self):
        for scale in (1., 1.5, 2.):
            for size in (None, (280, 232), (280, 900), (1200, 232), (1200, 900)):
                yield self.geometry.layout("TONE", 1400 * scale, 1000 * scale, scale, size=size)

    def test_tone_layout_has_two_aligned_plots_and_no_sliders(self):
        sliders = {"exposure", "exposure_track", *self.settings.TONE_LIMITS, *self.settings.APPEARANCE_LIMITS}
        for box in self.tone_boxes():
            with self.subTest(scale=box["scale"], size=box["size"]):
                self.assertFalse(sliders.intersection(box))
                x, y, side, height = box["curve"]
                left, bottom, width, other_height = box["appearance"]
                self.assertEqual(side, height)
                self.assertEqual((bottom, other_height), (y, side))
                self.assertGreater(min(width, side), 0.)
                self.assertLess(left + width, x)
                self.assertLessEqual(box["status"][1] + box["status"][3], box["tone_readout"][1])
                self.assertLess(box["tone_readout"][1] + box["tone_readout"][3], y)
                self.assertLessEqual(box["curve_title"][1] + box["curve_title"][3], box["header"][1])

    def output_boxes(self):
        for width, height, scale, size in (
            (1200, 900, 1., None), (304, 256, 1., None), (1200, 900, 1., (900, 720)),
            (608, 512, 2., None), (1800, 1350, 1.5, None), (2400, 1800, 2., None),
        ):
            box = self.geometry.layout("OUTPUT", width, height, scale, size=size)
            self.assertIsNotNone(box)
            self.assertEqual(box["size"], size or ((280, 232) if height / scale == 256 else (560, 500)))
            yield box

    def test_output_chart_and_reset_fit_with_independent_rails(self):
        for box in self.output_boxes():
            x, y, width, height = box["output"]
            self.assertAlmostEqual(width / .8, height / .9)
            self.assertGreater(min(width, height), 0.)
            self.assertEqual(set(box["output_sliders"]), set(self.settings.OUTPUT_LIMITS))
            previous = box["rect"][0]
            for name in ("compression_enabled", "clip_negative", "affected_only"):
                x0, y0, w, h = box[name]
                self.assertGreater(x0, previous)
                self.assertTrue(self.geometry.contains(box["rect"], (x0 + w, y0 + h)))
                previous = x0 + w
            self.assertLess(box["output_tab"][0] + box["output_tab"][2], box["reset_page"][0])
            self.assertLess(box["reset_page"][0] + box["reset_page"][2], box["close"][0])
            for field, (left, bottom, w, h) in box["output_sliders"].items():
                with self.subTest(size=box["size"], field=field):
                    self.assertGreater(left, x + width)
                    self.assertGreater(bottom, box["clip_negative"][1] + box["clip_negative"][3])
                    self.assertLess(bottom + h, box["output_title"][1])
                    self.assertTrue(self.geometry.contains(box["rect"], (left + w, bottom + h)))
                    for u in (0., .5, 1.):
                        point = left + u * w, bottom + h * .5
                        self.assertEqual(self.output_geometry.control_at(box, point), field)
            self.assertIsNone(self.output_geometry.control_at(box, (x + width / 2, y + height / 2)))

    def test_output_rails_match_drawing_with_press_relative_drag_and_clamping(self):
        g = self.output_geometry
        for box in self.output_boxes():
            for field, rect in box["output_sliders"].items():
                low, high = self.settings.OUTPUT_LIMITS[field]
                value = getattr(self.settings.OutputSettings(), field)
                x, y, width, height = rect
                self.assertEqual(g.position(field, low), 0.)
                self.assertEqual(g.position(field, high), 1.)
                position = g.position(field, value)
                for target in (-1., 0., .25, .5, .75, 1., 2.):
                    actual = g.drag_value(rect, field, value, (target - position) * width)
                    self.assertAlmostEqual(g.position(field, actual), min(1., max(0., target)))
                display = self.display
                with (patch.multiple(display, _lines=Mock(), _text=Mock(), _circle=Mock()),
                      patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                    display._draw_output_controls(box, self.settings.OutputSettings(),
                                                  field, box["scale"])
                    display._circle.assert_any_call(
                        (x + width * position, y + height * .25), 4. * box["scale"],
                        display._PALETTE["C"], 2 * box["scale"],
                    )

    def test_density_rail_uses_asymmetric_range_and_preserves_precise_edits(self):
        g = self.output_geometry
        field = "compression_density"
        self.assertAlmostEqual(g.position(field, 0.), .375)
        for box in self.output_boxes():
            rect = box["output_sliders"][field]
            for fraction, expected in ((-1., -.6), (-.3745, -.5992), (0., 0.), (.123, .1968), (1., 1.)):
                self.assertAlmostEqual(g.drag_value(rect, field, 0., fraction * rect[2]), expected)

    def test_exact_tone_at_all_drag_targets_and_fixed_white(self):
        for ev in ((0., 0., 0.), (-1., .5, -1.), (2., -.25, 1.)):
            tone = self.settings.ToneSettings(input_ev=ev)
            model = self.geometry.tone_model(tone)
            sources, targets = self.geometry.tone_anchor_levels(model)
            self.assertEqual(sources[2], 1.)
            self.assertEqual(targets[2], 1.)
            self.assertEqual(self.geometry.tone_peak_j(tone), targets[-1])
            np.testing.assert_allclose(model.remap(sources*100.), targets*100., atol=1e-10)

    def test_shadow_arc_and_remaining_knots_control_the_spline(self):
        g = self.tone_geometry
        for ev in ((0., 0., 0.), (1., -.75, 1.), (-.5, .5, -1.)):
            tone = self.settings.ToneSettings(input_ev=ev, midtone_contrast=1.3, white_contrast=-1.)
            model = self.geometry.tone_model(tone)
            peak = self.geometry.tone_peak_j(tone)
            for box in self.tone_boxes():
                with self.subTest(size=box["size"], scale=box["scale"], ev=ev):
                    rect, scale = box["curve"], box["scale"]
                    hit = partial(g.control_at, box, tone, 1)
                    fields = ("toe_lift_ev", "input_midtones_ev", "white_contrast", "input_highlights_ev")
                    sources, targets = self.geometry.tone_anchor_levels(model)
                    for i, name in enumerate(fields):
                        point = self.geometry.curve_point(rect, sources[i], targets[i], peak)
                        self.assertEqual(hit(point), name)
                    curves = g.segments(rect, tone)
                    np.testing.assert_allclose(curves[:-1, -1], curves[1:, 0])
                    self.assertAlmostEqual(curves[-1, -1, 0],
                                           rect[0] + rect[2] * min(1., model.source[-1] / peak))
                    self.assertLessEqual(curves[-1, -1, 1], rect[1] + rect[3] + 1.e-9)
                    for segment, curve in enumerate(curves):
                        # Very short intervals can be covered by their anchor circles.
                        midpoint = curve[len(curve) // 2]
                        if min(math.dist(endpoint, midpoint) for endpoint in (curve[0], curve[-1])) > 7 * scale:
                            self.assertEqual(hit(midpoint), "toe_lift_ev" if segment < 2 else "exposure")

    def test_black_level_is_the_left_endpoint_and_moves_vertically(self):
        g = self.tone_geometry
        maximum = self.settings.TONE_LIMITS["merged_black_level"][1]
        for box in self.tone_boxes():
            rect = box["curve"]
            x, y, side, _ = rect
            for fraction in (0., .8, 1.):
                value = fraction * maximum
                tone = self.settings.ToneSettings(merged_black_level=value)
                point = g.black_point(rect, value)
                hit = partial(g.control_at, box, tone, 1)
                self.assertEqual(hit(point), "merged_black_level")
                np.testing.assert_allclose(g.segments(rect, tone)[0, 0], point)
                self.assertEqual(point[0], x)
                self.assertEqual(hit((x + .25 * side * fraction, y + .75 * side)), "exposure")
                self.assertEqual(g.drag_value("merged_black_level", value, side, 0., rect, tone), value)
                target = g.drag_value("merged_black_level", value, 0., 3., rect, tone)
                self.assertAlmostEqual(g.black_point(rect, target)[1], min(point[1] + 3., g.black_point(rect, maximum)[1]))

    def test_high_black_floor_does_not_hide_the_toe_target(self):
        g = self.tone_geometry
        tone = self.settings.ToneSettings(input_ev=(0., -8., 0.), merged_black_level=self.kernel.pg014_spec.MAX_BLACK)
        sources, targets = self.geometry.tone_anchor_levels(self.geometry.tone_model(tone))
        for box in self.tone_boxes():
            rect = box["curve"]
            floor = g.black_point(rect, tone.merged_black_level)
            toe = self.geometry.curve_point(rect, sources[0], targets[0], self.geometry.tone_peak_j(tone))
            self.assertEqual(g.control_at(box, tone, 0, floor), "merged_black_level")
            self.assertEqual(g.control_at(box, tone, 0, toe), "toe_lift_ev")

    def test_toe_drag_moves_six_ev_per_height_and_pins_upper_curve(self):
        g = self.tone_geometry
        for level in (0., 15., self.kernel.pg014_spec.MAX_BLACK):
            for ev in (-4., 0., 2.):
                tone = self.settings.ToneSettings(input_ev=(ev, .25, 0.), merged_black_level=level)
                model = self.geometry.tone_model(tone)
                for side in (120., 300., 640.):
                    rect = (0., 0., side, side)
                    for change in (-1., 0., .035, 1.):
                        value = g.drag_value("toe_lift_ev", ev, side, change * side / 6., rect, tone)
                        self.assertAlmostEqual(value, ev + change)
                        edit = replace(tone, input_ev=(value, .25, 0.))
                        edited = self.geometry.tone_model(edit)
                        np.testing.assert_allclose(edited.slopes[2:], model.slopes[2:])
                        np.testing.assert_array_equal(g.segments(rect, edit)[2:], g.segments(rect, tone)[2:])
                        self.assertEqual(g.drag_value("toe_lift_ev", ev, 0., 0., rect, edit), ev)

    def test_toe_drag_respects_ev_range_and_midtone_gap(self):
        g = self.tone_geometry
        rect = (0., 0., 300., 300.)
        for mid in (-8., 1.):
            tone = self.settings.ToneSettings(input_ev=(0., mid, 0.))
            low, high = g.toe_limits(tone)
            self.assertEqual(g.drag_value("toe_lift_ev", 0., 0., -900., rect, tone), low)
            self.assertEqual(g.drag_value("toe_lift_ev", 0., 0., 900., rect, tone), high)
            self.assertEqual(low > g.TONE_LIMITS[0][0], mid < 0.)
            replace(tone, input_ev=(low, mid, 0.))

    def test_no_control_in_the_gap_between_plots(self):
        for box in self.tone_boxes():
            x, y, width, height = box["appearance"]
            point = (x + width + 7 * box["scale"], y + height / 2)
            self.assertIsNone(self.tone_geometry.control_at(box, self.settings.ToneSettings(), 1, point))
            self.assertIsNone(self.distribution_geometry.control_at(
                box["appearance"], self.settings.AppearanceSettings(), point, box["scale"]))

    def test_tone_drags_preserve_independent_axes_and_contrast_tangents(self):
        g = self.tone_geometry
        tone = self.settings.ToneSettings()
        model = self.geometry.tone_model(tone)
        self.assertEqual(g.KNOT_FIELDS, (
            ("toe_lift_ev",),
            ("input_midtones_ev", "midtone_contrast"),
            ("white_contrast",), ("input_highlights_ev",),
        ))
        for box in self.tone_boxes():
            rect = box["curve"]
            width = rect[2]
            for index, fields in enumerate(g.KNOT_FIELDS[1:], 1):
                for name in fields:
                    drag = partial(g.drag_value, name, 0., rect=rect, tone=tone)
                    if name.endswith("_contrast"):
                        self.assertEqual(drag(width, 0.), 0.)
                        self.assertEqual(drag(0., width / 4), 1.5)
                        edited = self.geometry.tone_model(replace(tone, **{name: 1.5}))
                        np.testing.assert_array_equal(edited.target, model.target)
                        ratio = edited.slopes / model.slopes
                        expected = np.ones(5)
                        expected[index + 1] = 2.**1.5
                        np.testing.assert_allclose(ratio, expected)
                        a, b = g.tangent(rect, np.array(rect[:2]) + width * .5,
                                         edited.slopes[index + 1], box["scale"])
                        self.assertAlmostEqual((b[1] - a[1]) / (b[0] - a[0]), edited.slopes[index + 1])
                    else:
                        self.assertEqual(drag(0., width), 0.)
                        dx = -.01 * width
                        values = [0., 0., 0.]
                        values[min(index, 2)] = drag(dx, width)
                        edited = self.geometry.tone_model(replace(tone, input_ev=tuple(values)))
                        self.assertAlmostEqual(edited.source[index + 1] - model.source[index + 1],
                                               -.01 * self.geometry.tone_peak_j(tone))
                    low, high = self.kernel.pg014_spec.LIMITS[name]
                    self.assertAlmostEqual(drag(width * 5, width * 5), high)
                    self.assertAlmostEqual(drag(-width * 5, -width * 5), low)
            maximum = self.settings.TONE_LIMITS["merged_black_level"][1]
            self.assertAlmostEqual(g.drag_value("merged_black_level", 0., 0., width * maximum / (2. * g.TONE_J[-1]), rect, tone),
                                   maximum / 2.)
            self.assertEqual(g.drag_value("exposure", 0., width, -width, rect, tone),
                             self.geometry.EXPOSURE_RANGE[1])

    def distribution_plots(self):
        for scale in (1., 1.5, 2.):
            for width, height in ((304, 256), (1200, 900)):
                box = self.geometry.layout("TONE", width * scale, height * scale, scale)
                yield box["appearance"], scale

    def test_regional_contours_match_the_grade_at_post_tone_brightness(self):
        g = self.distribution_geometry
        rect = (0., 0., 1., 1.)
        levels = np.linspace(.01, self.kernel.pg014_spec.REGIONAL_PEAK, 501)
        samples = np.broadcast_to(g._SAMPLES[:, None, :], (len(g._SAMPLES), len(levels), 3))
        ray = samples * levels[None, :, None]
        for shadow, highlight, contrast, stops in (
                (2., -2., 1., 0.), (-2., 2., .1, .625), (.75, -.6, 4., -1.5)):
            appearance = self.settings.AppearanceSettings(contrast, stops, shadow, highlight)
            grade = self.kernel.prepare(self.kernel.Settings(appearance=appearance))
            chart = grade.forward_chart(ray)
            xy = self.appearance_scope.saturation_coordinates(chart[..., 0], chart[..., 1:])
            expected = np.linalg.norm(xy, axis=-1)
            curves = g.regional_contours(rect, appearance)
            self.assertIs(curves, g.regional_contours(rect, appearance))
            self.assertFalse(curves.flags.writeable)
            rows = self.appearance_scope.lightness_position(levels, self.geometry.tone_peak_j(grade.tone.settings))
            for curve, samples in zip(curves, expected, strict=True):
                np.testing.assert_allclose(np.interp(rows, curve[:, 1], curve[:, 0]), samples, atol=1.e-4)

    def test_regional_handles_track_their_own_response_and_global_settings(self):
        g = self.distribution_geometry
        for rect, scale in self.distribution_plots():
            x, y, width, height = rect
            for contrast, stops in ((4., -3.), (.1, -.35), (1., 0.), (1.75, .7), (4., 3.)):
                appearance = self.settings.AppearanceSettings(contrast, stops, .4, -.3)
                handles = g.regional_handles(rect, appearance)
                for mode, point in handles.items():
                    self.assertEqual(g.control_at(rect, appearance, tuple(map(round, point)), scale), mode)
                    value = getattr(appearance, mode)
                    drag = partial(g.drag_values, mode, (value,), rect=rect,
                                   saturation_stops=stops, saturation_contrast=contrast)
                    self.assertEqual(drag(0., height), (value,))
                    other = next(name for name in handles if name != mode)
                    for target in (-2., -.5, 0., .75, 2.):
                        moved = g.regional_handles(rect, replace(appearance, **{mode: target}))
                        self.assertEqual(moved[other], handles[other])
                        self.assertEqual(moved[mode][1], point[1])
                        delta = moved[mode][0] - point[0]
                        self.assertGreater(delta * (target - value), 0.)
                        self.assertAlmostEqual(drag(delta, height)[0], target)
                    self.assertEqual(drag(-width, 0.), (-2.,))
                    self.assertEqual(drag(width, 0.), (2.,))
                for u in (.15, .5, .95):
                    self.assertEqual(g.control_at(rect, appearance, (x + width * u, y + height * .5), scale),
                                     "saturation_stops")
            drag = partial(g.drag_values, "saturation_stops", (0.,), rect=rect)
            self.assertEqual(drag(width / 4, height), (1.5,))
            self.assertEqual(drag(-width, 0.), (-3.,))

    def test_distribution_contrast_samples_match_the_global_grade(self):
        g = self.distribution_geometry
        positions = np.array((.25, .5, .75))
        samples = np.zeros((3, 3))
        samples[:, 0] = 50.
        samples[:, 1] = 50. * self.kernel.pg014_spec.SATURATION_PIVOT * np.array((.5, 1., 2.))
        for contrast, stops in ((.1, -2.), (.1, 2.), (1., 0.), (1., -1.),
                                (1.75, .375), (4., -2.), (4., 2.)):
            appearance = self.settings.AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
            grade = self.kernel.prepare(self.kernel.Settings(appearance=appearance))
            moved = grade.forward_chart(samples)
            xy = self.appearance_scope.saturation_coordinates(moved[:, 0], moved[:, 1:])
            expected = np.linalg.norm(xy, axis=1)
            regional = replace(appearance, shadow_saturation=-2., highlight_saturation=2.)
            for rect, scale in self.distribution_plots():
                with self.subTest(rect=rect, contrast=contrast, stops=stops):
                    x, y, width, height = rect
                    marks = g.contrast_samples(rect, appearance)
                    caps = g.contrast_handles(rect, appearance, scale)
                    self.assertEqual(g.contrast_handles(rect, regional, scale), caps)
                    actual = [(px - x) / width for px, _ in marks]
                    np.testing.assert_allclose(actual, expected, atol=1.e-12)
                    if contrast == 1. and stops == 0.:
                        np.testing.assert_allclose(actual, positions)
                    modes = ("contrast_left", None, "contrast_right")
                    for mark, cap, offset, mode in zip(marks, caps, (-9., 0., 9.), modes, strict=True):
                        self.assertEqual(mark[1], y + height)
                        self.assertEqual(cap, (mark[0] + offset * scale, mark[1] + 15. * scale))
                        self.assertIsNone(g.control_at(rect, appearance, mark, scale))
                        for point in (cap, tuple(map(round, cap))):
                            self.assertEqual(g.control_at(rect, appearance, point, scale), mode)

    def test_distribution_crowded_caps_stay_separate_and_protect_the_pivot(self):
        g = self.distribution_geometry
        for box in self.tone_boxes():
            rect, scale = box["appearance"], box["scale"]
            for stops in (-2., 2.):
                settings = self.settings.AppearanceSettings(saturation_contrast=.1, saturation_stops=stops)
                left, center, right = g.contrast_handles(rect, settings, scale)
                hit = partial(g.control_at, rect, settings, scale=scale)
                with self.subTest(rect=rect, stops=stops):
                    self.assertGreater(right[0] - left[0], 18. * scale)
                    for dx, dy in ((0., 0.), (-3., 0.), (3., 0.), (0., -3.), (0., 3.)):
                        self.assertIsNone(hit((round(center[0] + dx * scale), round(center[1] + dy * scale))))
                    for (x, y), mode, outward in ((left, "contrast_left", -1.), (right, "contrast_right", 1.)):
                        for dx, dy in ((-5., 0.), (5., 0.), (0., -6.), (0., 6.), (8. * outward, 8.)):
                            self.assertEqual(hit((round(x + dx * scale), round(y + dy * scale))), mode)
                        self.assertIsNone(hit((x + outward * 10. * scale, y)))
                        self.assertIsNone(hit((x, y - 10. * scale)))
                        self.assertIsNone(hit((x, y + 9. * scale)))  # Lightness caption

    def test_distribution_contrast_drag_tracks_either_cap_and_moves_the_other(self):
        g = self.distribution_geometry
        for rect, scale in self.distribution_plots():
            width = rect[2]
            for stops in (-2., 0., .625, 2.):
                settings = self.settings.AppearanceSettings(saturation_contrast=1.25, saturation_stops=stops)
                start = g.contrast_handles(rect, settings, scale)
                for mode, index, outward in (("contrast_left", 0, -1.), ("contrast_right", 2, 1.)):
                    self.assertEqual(g.FIELDS[mode], ("saturation_contrast",))
                    drag = partial(g.drag_values, mode, rect=rect, saturation_stops=stops)
                    self.assertEqual(drag((1.25,), 0., 30.), (1.25,))
                    self.assertEqual(drag((1.25,), outward * width, 0.), (4.,))
                    self.assertEqual(drag((1.25,), -outward * width, 0.), (.1,))
                    for target in (.1, .75, 2., 4.):
                        with self.subTest(rect=rect, stops=stops, mode=mode, target=target):
                            caps = g.contrast_handles(rect, replace(settings, saturation_contrast=target), scale)
                            self.assertEqual(caps[1], start[1])
                            dx = caps[index][0] - start[index][0]
                            self.assertGreater(dx * outward * (target - 1.25), 0.)
                            other = 2 - index
                            self.assertLess((caps[other][0] - start[other][0]) * dx, 0.)
                            contrast, = drag((1.25,), dx, 15.)
                            self.assertAlmostEqual(contrast, target)
                            self.assertAlmostEqual(drag((contrast,), -dx, 0.)[0], 1.25)

    def test_saturation_axis_labels_show_raw_values_and_regional_readouts_show_stops(self):
        display = self.display
        settings = self.kernel.Settings()
        p = self.kernel.pg014_spec.SATURATION_PIVOT
        for rect, scale in self.distribution_plots():
            box = self.geometry.layout("TONE", 1200 * scale, 900 * scale, scale)
            box["appearance"] = rect
            with (patch.dict(sys.modules, gpu=Mock()),
                  patch.multiple(display, _fill=Mock(), _lines=Mock(), _text=Mock(),
                                 _contrast_caps=Mock(), _draw_regional_contours=Mock()),
                  patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                display._draw_appearance(box, None, "grade", settings.tone, settings.appearance, None)
                labels = [call.args[0] for call in display._text.call_args_list
                          if call.args[2] == rect[1] - 13 * scale]
                expected = ["0", f"{p / 2:.4g}", f"{p:.4g}", f"{2 * p:.4g}", "∞"]
                self.assertEqual(labels, expected[::2] if rect[2] < 124 * scale else expected)
                for name in self.distribution_geometry.REGIONAL_HANDLES:
                    readout = display._tone_readout(name, settings.linear, settings.tone, settings.appearance)
                    self.assertIn("+0.000 stops", readout)

    def test_clock_only_marks_retained_previews_and_errors_stay_visible(self):
        display = self.display
        box = self.geometry.layout("TONE", 1200, 900)
        settings = self.kernel.Settings()
        state = SimpleNamespace(status="updating", error=None, rgba=None, tone_histogram=None,
                                warp=None, output=None, appearance=None, appearance_status="updating")
        with (patch.dict(sys.modules, gpu=Mock()),
              patch.multiple(display, _fill=Mock(), _text=Mock(), _lines=Mock(), _circle=Mock(),
                             _draw_regional_contours=Mock(), _contrast_caps=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            self.assertFalse(display._stale_preview(None))
            self.assertFalse(display._stale_preview(state))
            display._draw_status(box, None)
            display._draw_status(box, state)
            display._text.assert_not_called()
            display._draw_appearance(box, state, "grade", settings.tone, settings.appearance, None)
            self.assertFalse(any("Updating" in call.args[0] for call in display._text.call_args_list))
            for field in ("rgba", "tone_histogram", "warp", "output", "appearance"):
                setattr(state, field, object())
                self.assertTrue(display._stale_preview(state))
                state.status = "preview"
                self.assertTrue(display._stale_preview(state))
                state.status = "updating"
                setattr(state, field, None)
            state.status = "current"
            state.appearance = object()
            for status in ("retained", "preview", "updating"):
                state.appearance_status = status
                self.assertTrue(display._stale_preview(state))
            state.appearance_status = "current"
            self.assertFalse(display._stale_preview(state))
            display._draw_header(box, "TONE")
            display._circle.assert_not_called()
            display._draw_header(box, "TONE", stale=True)
            display._circle.assert_called_once()
            state.status, state.error = "error", "Test failure"
            display._draw_status(box, state)
            self.assertIn("Test failure", display._text.call_args.args[0])

    def test_contrast_grips_have_a_horizontal_rail_and_inert_tick(self):
        display = self.display
        with patch.multiple(display, _lines=Mock(), _fill_polygon=Mock()):
            for rect, scale in self.distribution_plots():
                points = self.distribution_geometry.contrast_handles(
                    rect, self.kernel.Settings().appearance, scale)
                display._contrast_caps(points, display._PALETTE["ivory"], scale)
                left, right, low, high = display._lines.call_args.args[0]
                self.assertEqual((left, right), (points[0], points[2]))
                self.assertEqual(left[1], right[1])
                self.assertEqual(low[0], high[0])
                self.assertEqual(low[0], points[1][0])
                self.assertLess(low[1], high[1])
                self.assertEqual(display._fill_polygon.call_count, 4)
                display._fill_polygon.reset_mock()

    def test_tone_draws_the_active_control_and_no_sliders(self):
        display = self.display
        settings = self.kernel.Settings()
        box = self.geometry.layout("TONE", 1200, 900)
        with (patch.dict(sys.modules, gpu=Mock()),
              patch.multiple(display, _fill=Mock(), _fill_polygon=Mock(), _lines=Mock(), _circle=Mock(), _text=Mock(),
                             _contrast_caps=Mock(), _draw_regional_contours=Mock(), _floor_marker=Mock(),
                             _draw_tone_legend=Mock(), _warp_slider=Mock(), _exposure_slider=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            g = self.distribution_geometry
            for mode, label in (("saturation_stops", "Saturation"),
                                ("contrast_left", "Saturation Contrast"), ("contrast_right", "1.000×"),
                                ("shadow_saturation", "Shadow Saturation"),
                                ("highlight_saturation", "Highlight Saturation"),
                                ("toe_lift_ev", "Toe Lift"),
                                ("input_midtones_ev", "Midtone Contrast"),
                                ("white_contrast", "White Contrast"),
                                ("exposure", "Exposure"), ("merged_black_level", "Black Level")):
                display._text.reset_mock()
                display._fill.reset_mock()
                display._draw_tone(box, None, "grade", settings.linear, settings.tone, settings.appearance,
                                   1, mode)
                self.assertIn(label, display._text.call_args.args[0])
                fills = [call.args[1] for call in display._fill.call_args_list
                         if call.args[0] == box["appearance"]]
                self.assertEqual(fills, [display._PALETTE["plot"]])
                caps = g.contrast_handles(box["appearance"], settings.appearance, 1.)
                display._draw_regional_contours.assert_called_with(
                    box["appearance"], 1., settings.appearance, mode)
                black = self.tone_geometry.black_point(box["curve"], 0.)
                for icon, point, active in ((display._contrast_caps, caps, mode in g.CONTRAST_HANDLES),
                                            (display._floor_marker, black, mode == "merged_black_level")):
                    icon.assert_called_with(point, display._PALETTE["orange" if active else "ivory"], 1.)
            display._draw_tone_legend.assert_not_called()
            display._warp_slider.assert_not_called()
            display._exposure_slider.assert_not_called()

    def test_tone_idle_key_fits_the_readout_in_both_languages(self):
        display = self.display
        blf = Mock()
        with (patch.dict(sys.modules, blf=blf),
              patch.multiple(display, _contrast_caps=Mock(), _regional_icon=Mock(), _floor_marker=Mock(), _text=Mock())):
            for box in self.tone_boxes():
                scale = box["scale"]
                x, y, width, height = box["tone_readout"]
                for locale in ("en", "zh_HANS"):
                    with self.subTest(size=box["size"], locale=locale, scale=scale):
                        tr = partial(display.localization.tr, locale=locale)
                        advance = round(9 * scale) * (.57 if locale == "en" else 1.)
                        blf.dimensions.side_effect = lambda font, label: (advance * len(label), 9 * scale)
                        display._text.reset_mock()
                        with patch.object(display.localization, "tr", tr):
                            display._draw_tone_legend(box["tone_readout"], scale)
                        labels = [call.args for call in display._text.call_args_list]
                        prefix = "gizmo." if locale == "en" and box["size"][0] == 280 else "property."
                        self.assertEqual([args[0] for args in labels], [
                            tr(prefix + "saturation_contrast"), tr("gizmo.regional" if prefix == "gizmo." else "gizmo.regional_saturation"),
                            tr("property.merged_black_level"),
                        ])
                        centers = (display._contrast_caps.call_args.args[0][1],
                                   display._regional_icon.call_args.args[0], display._floor_marker.call_args.args[0])
                        last = x
                        for (cx, cy), (_, tx, ty, size, _, w) in zip(centers, labels, strict=True):
                            self.assertLess(last, cx)
                            self.assertLess(cx, tx)
                            self.assertAlmostEqual(cy, y + height / 2)
                            self.assertGreaterEqual(ty, y)
                            self.assertLessEqual(ty + size, y + height)
                            last = tx + w
                        self.assertLessEqual(last, x + width)

    def test_warp_draws_identity_midpoints_and_selects_one_interval(self):
        display = self.display
        settings = self.kernel.Settings()
        box = self.geometry.layout("WARP", 1200, 900)
        with (patch.multiple(display, _fill=Mock(), _lines=Mock(), _circle=Mock(),
                             _text=Mock(), _warp_slider=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            display._draw_warp(box, None, "grade", settings.warp, settings.toning, 1, "midpoint")
            self.assertEqual(display._warp_slider.call_count, 6)
            strokes = [args.args for args in display._lines.call_args_list if len(tuple(args.args[0])) == 8]
            self.assertEqual(sum(s[1] == display._PALETTE["text"] for s in strokes), 1)
            self.assertGreaterEqual(sum(s[1] == display._PALETTE["orange"] for s in strokes), 5)

    def test_warp_rings_show_all_tints_and_only_isolate_the_held_band(self):
        display = self.display
        settings = self.kernel.Settings()
        toning = self.kernel.ToningSettings(targets=((2., -1.), (3., 4.), (-5., 2.), (1., 6.), (.4, 1.)))
        box = self.geometry.layout("WARP", 1200, 900)
        state = SimpleNamespace(warp=tuple(object() for _ in range(6)))
        colors = ("B", "B", "C", "ivory", "ivory")

        def render(active=None, held=False, locale="en"):
            draw = SimpleNamespace(strokes=[], circle=Mock(), slider=Mock(), trace=Mock(), text=Mock())

            def record_lines(points, color, width, **_kwargs):
                draw.strokes.append((tuple(points), color, width))

            with (patch.multiple(display, _lines=record_lines, _circle=draw.circle, _fill=Mock(),
                                 _text=draw.text, _warp_slider=draw.slider, _draw_trace=draw.trace),
                  patch.object(display.localization, "tr", partial(display.localization.tr, locale=locale))):
                display._draw_warp(box, state, "grade", settings.warp, toning,
                                   None, "radial", active_ring=active, ring_held=held)
            draw.trace.assert_called_once_with(box["scope"], state.warp[active if held else -1], ("grade", "warp"))
            draw.slider.assert_called_once_with(
                box["warp_neutral_protection"], display.localization.tr("property.warp_neutral_protection", locale=locale),
                settings.warp.neutral_protection,
                (.008, 1.5), box["scale"],
            )
            if active is not None:
                label = display.localization.tr("tone." + display.TONING_NAMES[active], locale=locale)
                self.assertIn((label, display._PALETTE[colors[active]]),
                              [(call.args[0], call.args[4]) for call in draw.text.call_args_list])
            return draw

        self.assertNotIn("warp_tones", box)
        idle = render()
        x, y, side, _ = box["scope"]
        radius = side / 2
        view = display.warp_geometry.web(settings.warp, toning)
        for active in range(5):
            hover, held = render(active), render(active, True, "zh_HANS")
            for draw in (hover, held):
                self.assertEqual(draw.strokes, idle.strokes)
            for index, (cx, cy) in enumerate(view.centers):
                center = x + radius + radius * cx, y + radius + radius * cy
                tint = display._PALETTE[colors[index]]
                r = 30. - 6. * index
                idle.circle.assert_any_call(center, r, tint, 1.4, clip=box["scope"])
                width = 2.4 if index == active else 1.4
                hover.circle.assert_any_call(center, r, tint, width, clip=box["scope"])
                dimmed = tint if index == active else (*tint[:3], .3)
                held.circle.assert_any_call(center, r, dimmed, width, clip=box["scope"])

    def test_linear_page_draws_six_fixed_75_percent_targets_and_four_live_handles(self):
        display = self.display
        box = self.geometry.layout("LINEAR", 1200, 900)
        rect = box["scope"]
        x, y, side, _ = rect
        radius = side * .5
        center = (x + radius, y + radius)
        bars = {"R": (.75, 0., 0.), "Y": (.75, .75, 0.), "G": (0., .75, 0.),
                "C": (0., .75, .75), "B": (0., 0., .75), "M": (.75, 0., .75)}
        targets = {}
        for label, (r, g, b) in bars.items():
            luma = .2126 * r + .7152 * g + .0722 * b
            offset = np.array(((b - luma) / 1.8556, (r - luma) / 1.5748))
            targets[label] = np.asarray(center) + offset * (radius / self.geometry.CHROMA_LIMIT)

        def render(linear):
            lines, circles, labels = Mock(), Mock(), Mock()
            with patch.multiple(display, _fill=Mock(), _lines=lines, _circle=circles,
                                _text=labels, _exposure_slider=Mock()):
                display._draw_linear(box, None, "grade", linear)
            return lines, circles, labels

        neutral = self.settings.LinearSettings()
        lines, circles, labels = render(neutral)
        moved_lines, moved_circles, moved_labels = render(replace(neutral, spread=(40., -30.)))
        colors = display._PALETTE

        orange_half = (*colors["orange"][:3], .5)
        rings = [call.args for call in circles.call_args_list
                 if call.args[1] == rect[2] * .5]
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0][2], orange_half)
        self.assertEqual(rings[0][3], 1.)

        def target_strokes(draw):
            return {call.kwargs["cache"][-1]: (tuple(call.args[0]), *call.args[1:])
                    for call in draw.call_args_list
                    if call.kwargs.get("cache", (None,))[0] == "target"}

        strokes = target_strokes(lines)
        self.assertEqual(strokes, target_strokes(moved_lines))
        self.assertEqual(set(strokes), set(targets))
        self.assertEqual(labels.call_args_list, moved_labels.call_args_list)
        for label, point in targets.items():
            with self.subTest(target=label):
                vertices, color, _ = strokes[label]
                self.assertEqual(color, orange_half)
                np.testing.assert_allclose(np.min(vertices, axis=0), point - 7., atol=1e-6, rtol=0.)
                np.testing.assert_allclose(np.max(vertices, axis=0), point + 7., atol=1e-6, rtol=0.)
                text_call = next(call.args for call in labels.call_args_list
                                 if call.args[0] == label)
                self.assertEqual(text_call[4], orange_half)
                self.assertFalse(any(
                    call.args[0] == (center, tuple(point))
                    for call in lines.call_args_list
                    if isinstance(call.args[0], tuple)
                ), f"Unexpected center-to-{label} target segment")

        self.assertEqual(circles.call_count, 5)
        self.assertEqual(moved_circles.call_count, 5)
        for label in ("R", "C", "B", "Y"):
            with self.subTest(handle=label):
                initial = next(call.args[0] for call in circles.call_args_list if call.args[2] == colors[label])
                moved = next(call.args[0] for call in moved_circles.call_args_list if call.args[2] == colors[label])
                np.testing.assert_allclose(initial, targets[label], atol=1e-6, rtol=0.)
                self.assertGreater(math.dist(initial, moved), 1.)

        skin = next(call.args for call in lines.call_args_list
                    if call.args[1] == (*colors["reference"][:3], .32))
        self.assertEqual(skin[0][0], center)
        self.assertEqual(skin[2], 1.)

    def test_moved_panel_obeys_region_bounds_and_dpi(self):
        normal = self.geometry.layout("LINEAR", 900, 660, 1.0, (40, 50))
        scaled = self.geometry.layout("LINEAR", 1800, 1320, 2.0, (40, 50))
        self.assertEqual(tuple(value * 2 for value in normal["scope"]), scaled["scope"])
        self.assertEqual(scaled["rect"][:2], (80, 100))
        compact = self.geometry.layout("LINEAR", 304, 256, 1.0, (-50, 10000))
        x, y, width, height = compact["rect"]
        self.assertEqual((x, y, x + width, y + height), (12, 12, 292, 244))
        self.assertLess(compact["tone_tab"][0] + compact["tone_tab"][2], compact["close"][0])

    def test_tone_corner_resize_anchors_the_opposite_corner_at_scaled_dpi(self):
        scale = 2.
        region = (1600, 1200)
        box = self.geometry.layout("TONE", *region, scale, (100, 100), (600, 400))
        cases = (
            ("w", -80, 0, (-80, 0, 80, 0)),
            ("e", 80, 0, (0, 0, 80, 0)),
            ("s", 0, -80, (0, -80, 0, 80)),
            ("n", 0, 80, (0, 0, 0, 80)),
            ("sw", -80, -80, (-80, -80, 80, 80)),
            ("se", 80, -80, (0, -80, 80, 80)),
            ("nw", -80, 80, (-80, 0, 80, 80)),
            ("ne", 80, 80, (0, 0, 80, 80)),
        )
        self.assertEqual(set(box["resize_grips"]), {case[0] for case in cases})
        x, y, width, height = box["rect"]
        for handle, dx, dy, expected in cases:
            with self.subTest(handle=handle):
                position, size = self.geometry.resize(
                    "TONE", box["rect"], box["bounds"], handle, dx, dy, scale)
                resized = self.geometry.layout("TONE", *region, scale, position, size)
                rx, ry, rw, rh = resized["rect"]
                self.assertEqual((rx - x, ry - y, rw - width, rh - height), expected)

    def test_linear_edge_resize_keeps_scope_square_and_stays_in_region(self):
        box = self.geometry.layout("LINEAR", 900, 660)
        position, size = self.geometry.resize(
            "LINEAR", box["rect"], box["bounds"], "e", 1000, 0, 1.)
        resized = self.geometry.layout("LINEAR", 900, 660, 1., position, size)
        self.assertEqual(box["rect"][0], resized["rect"][0])
        self.assertEqual(resized["scope"][2], resized["scope"][3])
        self.assertGreater(resized["scope"][2], box["scope"][2])
        self.assertLessEqual(resized["rect"][0] + resized["rect"][2], 888.)
        self.assertLessEqual(resized["rect"][1] + resized["rect"][3], 648.)

    def test_compact_default_dimensions(self):
        linear = self.geometry.layout("LINEAR", 1200, 900)
        tone = self.geometry.layout("TONE", 1200, 900)
        self.assertEqual(linear["size"], 300.)
        self.assertEqual(tone["size"], (580., 388.))

    def test_targets_and_handles_start_at_all_four_targets(self):
        box = self.geometry.layout("LINEAR", 1200, 900)
        targets = self.geometry.scope_targets(box["scope"])
        settings = self.settings.LinearSettings()
        handles = self.geometry.handle_positions(box["scope"], settings)
        self.assertEqual(set(handles), {"R", "C", "B", "Y"})
        for label, position in handles.items():
            np.testing.assert_allclose(position, targets[label], rtol=0., atol=1e-6)

    def test_balance_rails_are_available_for_each_color_handle(self):
        box = self.geometry.layout("LINEAR", 1200, 900)
        positions = self.geometry.handle_positions(box["scope"], self.settings.LinearSettings())
        rails = self.geometry.balance_rails(box["scope"], positions, box["scale"])
        self.assertEqual(set(rails), {"R", "C", "B", "Y"})
        for label, rect in rails.items():
            self.assertGreater(rect[2], 0.)
            self.assertGreater(rect[3], rect[2])
            self.assertLessEqual(rect[3], box["scope"][3] * .24)
            point = (rect[0] + rect[2] * .5, rect[1] + rect[3] * .5)
            self.assertEqual(
                self.geometry.linear_handle_at(positions, rails, point, box["scale"]),
                "balance_" + label,
            )
            self.assertEqual(
                self.geometry.linear_handle_at(positions, rails, positions[label], box["scale"]),
                label,
            )

    def test_handle_balance_uses_opposite_signs_on_each_axis(self):
        settings = self.settings.LinearSettings(balance=(.75, -.5))
        self.assertAlmostEqual(self.geometry.handle_balance(settings, "R"), -.75)
        self.assertAlmostEqual(self.geometry.handle_balance(settings, "C"), .75)
        self.assertAlmostEqual(self.geometry.handle_balance(settings, "B"), .5)
        self.assertAlmostEqual(self.geometry.handle_balance(settings, "Y"), -.5)

    def test_clipped_handle_can_be_dragged_along_its_underlying_radius(self):
        scope = self.geometry.layout("LINEAR", 1200, 900)["scope"]
        radius = scope[2] / 2
        center = (scope[0] + radius, scope[1] + radius)
        before = self.settings.LinearSettings(spread=(150., 150.))
        handles = self.geometry.handle_positions(scope, before)
        for point in handles.values():
            self.assertAlmostEqual(math.dist(point, center), radius)

        red = handles["R"]
        dx, dy = (red[0] - center[0]) * -.2, (red[1] - center[1]) * -.2
        spread, heading = self.geometry.drag_handle(scope, "R", 150., 0., dx, dy)
        self.assertLess(spread, 150.)
        self.assertAlmostEqual(heading, 0.)
        after = self.settings.LinearSettings(spread=(spread, 150.), heading=(heading, 0.))
        moved = self.geometry.handle_positions(scope, after)["R"]
        self.assertAlmostEqual(math.dist(moved, red), 0.)

        spread, heading = self.geometry.drag_handle(scope, "R", spread, heading, 30 * dx, 30 * dy)
        after = self.settings.LinearSettings(spread=(spread, 150.), heading=(heading, 0.))
        self.assertLess(math.dist(self.geometry.handle_positions(scope, after)["R"], center),
                        radius)

    def test_handle_drag_updates_shared_heading_with_tangential_motion(self):
        scope = self.geometry.layout("LINEAR", 1200, 900)["scope"]
        radius = scope[2] / 2
        center = (scope[0] + radius, scope[1] + radius)
        before = self.geometry.handle_positions(scope, self.settings.LinearSettings())
        for label, opposite in (("B", "Y"), ("Y", "B")):
            with self.subTest(handle=label):
                x, y = before[label]
                spread, heading = self.geometry.drag_handle(
                    scope, label, 0., 0., -(y - center[1]), x - center[0],
                )
                self.assertAlmostEqual(spread, 0.)
                self.assertAlmostEqual(heading, math.degrees(1.))
                after = self.geometry.handle_positions(
                    scope, self.settings.LinearSettings(heading=(0., heading)),
                )
                self.assertNotEqual(after[opposite], before[opposite])
                self.assertEqual(after["R"], before["R"])
                self.assertEqual(after["C"], before["C"])

    def test_collapsed_handles_have_distinct_hit_locations(self):
        scope = self.geometry.layout("LINEAR", 1200, 900)["scope"]
        settings = self.settings.LinearSettings(spread=(-100., -100.))
        handles = self.geometry.handle_positions(scope, settings)
        for first, second in combinations(handles.values(), 2):
            self.assertGreaterEqual(math.dist(first, second), 12.)

    def test_small_regions_have_no_gizmo_layout(self):
        for stage in ("LINEAR", "TONE"):
            self.assertIsNone(self.geometry.layout(stage, 303, 256))
            self.assertIsNone(self.geometry.layout(stage, 304, 255))
            self.assertIsNotNone(self.geometry.layout(stage, 304, 256))


if __name__ == "__main__":
    unittest.main()
