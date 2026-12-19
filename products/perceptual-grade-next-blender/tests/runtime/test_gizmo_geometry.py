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

    def test_tone_layout_has_side_by_side_plots_and_edge_controls(self):
        for width, height, scale in ((1200, 900, 1.), (304, 256, 1.), (608, 512, 2.)):
            with self.subTest(width=width, height=height, scale=scale):
                box = self.geometry.layout("TONE", width, height, scale)
                self.assertIsNotNone(box)
                for name in ("appearance", "curve", "curve_title", "exposure",
                             "exposure_track", "fit", "fit_track", "peak"):
                    self.assertIn(name, box)
                appearance, curve = box["appearance"], box["curve"]
                self.assertNotIn("before", box)
                self.assertNotIn("after", box)
                self.assertEqual(appearance[3], curve[3])
                self.assertGreaterEqual(appearance[0], box["rect"][0])
                self.assertEqual(appearance[1], curve[1])
                self.assertAlmostEqual(curve[0] - appearance[0] - appearance[2], 34 * scale)
                self.assertGreaterEqual(curve[2], 84 * scale)
                self.assertGreaterEqual(curve[3], 74 * scale)

                curve_x, curve_y, curve_width, curve_height = curve
                curve_right = curve_x + curve_width
                curve_top = curve_y + curve_height
                self.assertEqual(box["exposure_track"],
                                 ((curve_x, curve_y), (curve_right, curve_y)))
                self.assertEqual(box["fit_track"],
                                 ((curve_right, curve_y), (curve_right, curve_top)))
                self.assertEqual(box["exposure"][1] + box["exposure"][3], curve_y)
                self.assertEqual(box["exposure"][0], curve_x)
                self.assertEqual(box["exposure"][2], curve_width)
                self.assertEqual(box["fit"][0], curve_right)
                self.assertEqual(box["fit"][1], curve_y)
                self.assertEqual(box["fit"][3], curve_height)

                title, peak = box["curve_title"], box["peak"]
                self.assertEqual(title[1], peak[1])
                self.assertEqual(title[3], peak[3])
                self.assertAlmostEqual(title[0] + title[2] + 6 * scale, peak[0])
                self.assertLessEqual(peak[0] + peak[2],
                                     box["rect"][0] + box["rect"][2] - 12 * scale)

    def output_boxes(self):
        for width, height, scale, size in (
            (1200, 900, 1., None), (304, 256, 1., None), (1200, 900, 1., (900, 720)),
            (608, 512, 2., None), (1800, 1350, 1.5, None), (2400, 1800, 2., None),
        ):
            box = self.geometry.layout("OUTPUT", width, height, scale, size=size)
            self.assertIsNotNone(box)
            self.assertEqual(box["size"], size or ((280, 232) if height / scale == 256 else (560, 500)))
            yield box

    def test_output_layout_keeps_equal_xy_scale_and_separate_readouts(self):
        for box in self.output_boxes():
            scale = box["scale"]
            with self.subTest(size=box["size"], scale=scale):
                x, y, plot_width, plot_height = box["output"]
                self.assertAlmostEqual(plot_width / .8, plot_height / .9)
                self.assertIn("output_tab", box)
                self.assertGreater(plot_width, 0.)
                self.assertGreater(plot_height, 0.)
                self.assertEqual(box["output_title"][0], box["rect"][0] + 12 * scale)
                self.assertTrue(self.geometry.contains(box["rect"], (x, y)))
                self.assertEqual(set(box["output_values"]), set(self.settings.OUTPUT_LIMITS) - {"roll_off"})
                column = (*box["output_headers"].values(), *box["output_labels"].values(),
                          *box["output_values"].values(), box["roll_off_title"], box["roll_off"])
                buttons_top = max(b + h for _, b, _, h in (box["limit_to_gamut"], box["affected_only"]))
                for left, bottom, width, height in column:
                    self.assertGreater(left, x + plot_width)
                    self.assertGreater(bottom, buttons_top)
                    self.assertLess(bottom + height, box["output_title"][1])
                    self.assertLessEqual(left + width, box["rect"][0] + box["rect"][2])
                for (a, b, w, h), (c, d, u, v) in combinations(column, 2):
                    self.assertTrue(a + w <= c or c + u <= a or b + h <= d or d + v <= b)
                for left, bottom, width, height in (*box["output_values"].values(), box["roll_off_title"]):
                    point = left + width / 2, bottom + height / 2
                    self.assertIsNone(self.output_geometry.control_at(
                        box, "Linear Rec.709", self.settings.OutputSettings(), point))

    def test_output_guides_use_native_white_and_rgb_secondaries(self):
        settings = self.settings.OutputSettings(cyan_limit=1.5, magenta_limit=1.5, yellow_limit=1.5)
        for box in self.output_boxes():
            rect, scale = box["output"], box["scale"]
            x, y, width, height = rect
            inset = 9 * min(scale, width / 128.)
            for space in self.settings.SPACES:
                matrix = np.asarray(self.linear.rgb_to_xyz(space))

                def screen(rgb):
                    xyz = matrix @ rgb
                    return (x, y) + xyz[:2] / xyz.sum() * (width / .8, height / .9)

                white = screen((1., 1., 1.))
                guides = self.output_geometry.guides(rect, space, settings, scale)
                self.assertEqual(tuple(g.name for g in guides), ("cyan", "magenta", "yellow"))
                for guide, rgb in zip(guides, 1. - np.eye(3), strict=True):
                    with self.subTest(space=space, hue=guide.name, size=box["size"], scale=scale):
                        border = screen(rgb)
                        np.testing.assert_allclose(guide.origin, white, rtol=0., atol=1e-9)
                        np.testing.assert_allclose(guide.boundary, border, rtol=0., atol=1e-9)
                        np.testing.assert_allclose(guide.threshold.anchor, screen(.2 + .8 * rgb))
                        far = screen(2. * rgb - 1.)
                        actual = screen(1.5 * rgb - .5)
                        fraction = math.dist(actual, border) / math.dist(far, border)
                        np.testing.assert_allclose(guide.limit.anchor,
                                                   border + fraction * (guide.end - border))
                        radius = np.linalg.norm(border - white)
                        length = math.dist(border, guide.end)
                        self.assertGreater(length, 0.)
                        self.assertLessEqual(length, math.dist(far, border) + 1e-9)
                        np.testing.assert_allclose(guide.end, border + (border - white) * length / radius)
                        ex, ey = guide.end
                        margin = min(ex - x, ey - y, x + width - ex, y + height - ey)
                        self.assertGreaterEqual(margin, inset - 1e-9)
                        if length < math.dist(far, border) - 1e-9:
                            self.assertAlmostEqual(margin, inset)

    def test_output_tick_projection_and_reachability(self):
        geometry = self.output_geometry
        for box in self.output_boxes():
            rect, scale = box["output"], box["scale"]
            for space in self.settings.SPACES:
                for threshold, limit in ((.8, 1.), (1., 1.), (0., 1.), (.8, 2.), (0., 2.), (.98, 1.02)):
                    settings = self.settings.OutputSettings(
                        cyan_threshold=threshold, magenta_threshold=threshold, yellow_threshold=threshold,
                        cyan_limit=limit, magenta_limit=limit, yellow_limit=limit)
                    disabled = replace(settings, limit_to_gamut=False)
                    for guide in geometry.guides(rect, space, settings, scale):
                        if threshold == limit == 1.:
                            self.assertEqual(guide.threshold.anchor, guide.boundary)
                            self.assertEqual(guide.limit.anchor, guide.boundary)
                            self.assertNotEqual(guide.threshold.center, guide.limit.center)
                        if threshold == 0.:
                            np.testing.assert_allclose(guide.threshold.anchor, guide.origin)
                            self.assertGreater(math.dist(guide.threshold.center, guide.origin), 4 * scale)
                        self.assertLess(math.dist(guide.threshold.start, guide.threshold.end),
                                        math.dist(guide.limit.start, guide.limit.end))
                        for tick, value, start, end in (
                            (guide.threshold, threshold, guide.origin, guide.boundary),
                            (guide.limit, limit, guide.boundary, guide.end),
                        ):
                            with self.subTest(space=space, size=box["size"], scale=scale, field=tick.field,
                                              threshold=threshold, limit=limit):
                                for point in (tick.start, tick.end):
                                    self.assertTrue(self.geometry.contains(rect, point), (point, rect))
                                press = tuple(map(round, tick.center))
                                self.assertEqual(geometry.control_at(box, space, settings, press), tick.field)
                                self.assertIsNone(geometry.control_at(box, space, disabled, press))
                                axis = np.subtract(end, start)
                                self.assertAlmostEqual(np.dot(np.subtract(tick.end, tick.start), axis), 0.)
                                self.assertAlmostEqual(np.dot(np.subtract(tick.center, tick.anchor), axis), 0.)
                                drag = partial(geometry.drag_value, rect, space, tick.field, value, scale=scale)
                                self.assertEqual(drag(0., 0.), value)
                                self.assertAlmostEqual(drag(-axis[1], axis[0]), value)
                                low, high = self.settings.OUTPUT_LIMITS[tick.field]
                                for target in (low, low + .375, high):
                                    target_settings = replace(settings, **{tick.field: target})
                                    target_guide = next(item for item in geometry.guides(
                                        rect, space, target_settings, scale) if item.name == guide.name)
                                    anchor = (target_guide.threshold if low == 0. else target_guide.limit).anchor
                                    delta = np.subtract(anchor, tick.anchor)
                                    self.assertAlmostEqual(drag(*delta), target)
                                self.assertEqual(drag(*(-2 * axis)), low)
                                self.assertEqual(drag(*(2 * axis)), high)

    def test_output_mixed_thresholds_remain_selectable_around_white(self):
        geometry = self.output_geometry
        zeros = self.settings.OutputSettings(cyan_threshold=0., magenta_threshold=0., yellow_threshold=0.)
        for box in self.output_boxes():
            for space in self.settings.SPACES:
                for field in ("cyan_threshold", "magenta_threshold", "yellow_threshold"):
                    for value in (.15, .3, .45, .6, .8, .9, 1.):
                        settings = replace(zeros, **{field: value})
                        guides = geometry.guides(box["output"], space, settings, box["scale"])
                        with self.subTest(space=space, size=box["size"], scale=box["scale"],
                                          field=field, value=value):
                            for first, second in combinations(guides, 2):
                                self.assertGreater(math.dist(first.threshold.center, second.threshold.center),
                                                   4 * box["scale"])
                            # At minimum size the cyan limit can also approach
                            # the zero yellow threshold on the neighboring ray.
                            self.assertGreater(math.dist(guides[0].limit.center, guides[2].threshold.center),
                                               3 * box["scale"])
                            for guide in guides:
                                tick = guide.threshold
                                press = tuple(map(round, tick.center))
                                self.assertEqual(geometry.control_at(box, space, settings, press), tick.field)

    def test_output_roll_off_uses_logarithmic_horizontal_motion(self):
        geometry = self.output_geometry
        settings = self.settings.OutputSettings()
        self.assertEqual(settings.roll_off, 1.2)
        for box in self.output_boxes():
            rect, scale = box["roll_off"], box["scale"]
            x, y, width, height = rect
            for value, position in ((.5, 0.), (1.2, math.log(2.4, 8)), (math.sqrt(2.), .5), (4., 1.)):
                self.assertAlmostEqual(geometry.roll_off_position(value), position)
                point = round(x + width * position), round(y + height / 2)
                hit = partial(geometry.control_at, box, "ACEScg", point=point)
                self.assertEqual(hit(settings), "roll_off")
                self.assertIsNone(hit(replace(settings, limit_to_gamut=False)))
                drag = partial(geometry.drag_value, rect, "ACEScg", "roll_off", value, scale=scale)
                self.assertEqual(drag(0., 150.), value)
                self.assertAlmostEqual(drag((.5 - position) * width, -30.), math.sqrt(2.))
                self.assertEqual(drag(-width, 0.), .5)
                self.assertEqual(drag(width, 0.), 4.)

    def test_output_highlights_follow_the_tick_and_dim_when_disabled(self):
        display = self.display
        box = self.geometry.layout("OUTPUT", 304, 256)
        settings = self.settings.OutputSettings(magenta_threshold=1., magenta_limit=1., roll_off=2.3456)
        guide = self.output_geometry.guides(box["output"], "ACEScg", settings, 1.)[1]

        def render(active=None, enabled=True):
            draw = Mock()
            draw.text.return_value = 22.
            with (patch.multiple(display, _fill=draw.fill, _lines=draw.lines, _circle=draw.circle,
                                 _text=draw.text, _dashed_line=draw.dashes),
                  patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                display._draw_output(box, None, "grade",
                                     ("ACEScg", replace(settings, limit_to_gamut=enabled), False), active)
            return draw

        def stroke(draw, start, end):
            return next(call.args[1:] for call in reversed(draw.lines.call_args_list)
                        if call.args[0] == (start, end))

        normal = render()
        hover = render("magenta_threshold")
        disabled = render(enabled=False)
        values = [call.args[0] for call in hover.text.call_args_list]
        title, space = hover.text.call_args_list[:2]
        self.assertEqual(space.args[0], "ACEScg")
        self.assertEqual(space.kwargs["align"], 1.)
        self.assertGreater(space.args[1] - space.args[5], title.args[1] + title.args[5])
        self.assertIn("Threshold", values)
        self.assertIn("Limit", values)
        self.assertIn("Roll-off", values)
        self.assertEqual([v for v in values if len(v) == 5 and v[1] == "."],
                         ["0.800", "1.000", "1.000", "1.000", "0.800", "1.000", "2.346"])
        tick = guide.threshold
        for a, b in ((guide.origin, guide.boundary), (tick.start, tick.end)):
            color, width = stroke(normal, a, b)
            bright, thick = stroke(hover, a, b)
            self.assertEqual(bright[:3], display._PALETTE["M"][:3])
            self.assertGreater(bright[3], color[3])
            self.assertGreater(thick, width)
            self.assertLess(stroke(disabled, a, b)[0][3], color[3])
        self.assertEqual(stroke(normal, guide.limit.start, guide.limit.end),
                         stroke(hover, guide.limit.start, guide.limit.end))
        self.assertEqual(hover.dashes.call_args_list[1].args[:2], (guide.boundary, guide.end))
        self.assertIn((tick.anchor, tick.center), [call.args[0] for call in hover.lines.call_args_list])
        highlighted = [call.args for call in hover.text.call_args_list if call.args[4] == display._PALETTE["M"]]
        self.assertEqual([args[0] for args in highlighted], ["M", "1.000"])
        self.assertEqual(highlighted[1][1], box["output_values"][tick.field][0])
        x, y, width, height = box["roll_off"]
        notch = x + math.log(2.4, 8) * width
        self.assertTrue(any(math.isclose(a[0], notch) and a[0] == b[0] and y <= a[1] < b[1] <= y + height
                            for call in normal.lines.call_args_list if len(call.args[0]) == 2
                            for a, b in [call.args[0]]))
        self.assertGreater(render("roll_off").circle.call_args.args[1], normal.circle.call_args.args[1])
        self.assertLess(disabled.circle.call_args.args[2][3], normal.circle.call_args.args[2][3])

    def test_output_underlines_only_the_active_number_at_its_rendered_width(self):
        display = self.display
        settings = self.settings.OutputSettings(cyan_threshold=1., magenta_threshold=1., yellow_threshold=1.)
        for box in self.output_boxes():
            scale = box["scale"]
            text_width = 22.5 * scale
            font = Mock()
            font.dimensions.return_value = (text_width, 9 * scale)

            def render(active, enabled=True):
                lines, fill = Mock(), Mock()
                with (patch.dict(sys.modules, blf=font),
                      patch.multiple(display, _lines=lines, _fill=fill),
                      patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                    display._draw_output_values(box, replace(settings, limit_to_gamut=enabled), active, scale)
                fill.assert_not_called()
                return lines

            for field, (x, y, _, _) in box["output_values"].items():
                with self.subTest(size=box["size"], scale=scale, field=field):
                    color = display._PALETTE[field[0].upper()]
                    underline_y = y + .5 * scale
                    render(field).assert_called_once_with(
                        ((x, underline_y), (x + text_width, underline_y)), color, scale,
                    )
            render(None).assert_not_called()
            render("roll_off").assert_not_called()
            render("cyan_limit", enabled=False).assert_not_called()

    def test_tone_curve_uses_selected_peak_as_both_axis_maxima(self):
        rect = (10., 20., 400., 240.)
        for peak in (500., 1000., 2000., 4000.):
            with self.subTest(peak=peak):
                tone = self.settings.ToneSettings(peak_nits=peak)
                maximum = self.geometry.tone_peak_j(tone)
                point = self.geometry.curve_point(rect, maximum, maximum, maximum)
                self.assertEqual(point, (410., 260.))

    def test_saturation_pivot_uses_appearance_axis_at_each_size(self):
        default = self.settings.AppearanceSettings().saturation_pivot
        self.assertEqual(default, .5)
        values = (.01, default, .99)
        for width, height, scale in ((304, 256, 1.), (1200, 900, 1.), (1600, 1200, 2.)):
            with self.subTest(width=width, height=height, scale=scale):
                rect = self.geometry.layout("TONE", width, height, scale)["appearance"]
                x, y, plot_width, plot_height = rect
                for value in values:
                    appearance = self.settings.AppearanceSettings(saturation_pivot=value)
                    marker = self.geometry.saturation_pivot_point(rect, value)
                    self.assertAlmostEqual(marker[0], x + plot_width * value)
                    self.assertEqual(marker[1], y)
                    guide_x = self.geometry.saturation_pivot_guide_x(rect, appearance)
                    self.assertEqual(guide_x, marker[0])
                    direction = 1. if value <= .5 else -1.
                    hit = self.geometry.saturation_pivot_hit
                    self.assertEqual(hit(rect, appearance, marker, scale), "handle")
                    self.assertEqual(hit(rect, appearance, (marker[0], y - 4 * scale), scale), "handle")
                    near_guide = marker[0] + direction * 4 * scale, y + plot_height / 2
                    self.assertEqual(hit(rect, appearance, near_guide, scale), "segment")
                    for point in ((marker[0] + direction * 6 * scale, y + plot_height / 2),
                                  (marker[0], y + plot_height + scale)):
                        self.assertIsNone(hit(rect, appearance, point, scale))

    def test_saturation_pivot_guide_splits_spreads_and_contrast_at_the_marker(self):
        rect = (10., 20., 180., 90.)
        for pivot in (.01, .5, .99):
            appearance = self.settings.AppearanceSettings(saturation_pivot=pivot)
            guide = self.geometry.saturation_pivot_guide_x(rect, appearance)
            handle = self.geometry.saturation_pivot_point(rect, pivot)
            self.assertEqual(guide, handle[0])
            regions = self.geometry.appearance_gain_regions(rect, guide, 55.)
            self.assertEqual(regions["linear_spreads"][2], guide - rect[0])
            self.assertEqual(regions["saturation_contrast"][0], guide)

    def test_shared_scale_uses_axis_lengths_and_stops_at_first_limit(self):
        drag = self.geometry.drag_linear_spreads
        np.testing.assert_allclose(drag((50., -50.), np.log2(1.5) * 80., 80.), (125., -25.))
        np.testing.assert_allclose(drag((50., -50.), 8000., 80.), (150., -100./6.))
        np.testing.assert_allclose(drag((50., -50.), -80., 80.), (-25., -75.))
        self.assertEqual(drag((-100., 0.), 80., 80.), (-100., 100.))
        self.assertEqual(drag((-100., -100.), 80., 80.), (-100., -100.))
        self.assertEqual(drag((150., 0.), 80., 80.), (150., 0.))

    def test_saturation_pivot_drag_clamps_to_finite_range(self):
        rect = (10., 20., 180., 90.)
        point = self.geometry.saturation_pivot_point
        drag = self.geometry.drag_saturation_pivot
        default = self.settings.AppearanceSettings().saturation_pivot
        for start in (.01, default, .99):
            for end in (.01, default, .99):
                with self.subTest(start=start, end=end):
                    self.assertAlmostEqual(drag(rect, start, point(rect, end)[0] - point(rect, start)[0]), end)
        self.assertEqual(drag(rect, default, -180.), .01)
        self.assertEqual(drag(rect, default, 180.), .99)
        self.assertEqual(drag(rect, default, 0.), default)

    def test_tone_crossover_width_uses_quarter_to_two_times_range(self):
        rect = (10., 20., 180., 90.)
        scale = 1.
        width_range = self.geometry.TONE_CROSSOVER_WIDTH_RANGE
        self.assertEqual(width_range, (.25, 2.))
        self.assertEqual(self.settings.AppearanceSettings().tone_crossover_width, 1.)
        points = [self.geometry.tone_crossover_width_point(rect, value, scale)[0]
                  for value in width_range]
        midpoint = self.geometry.tone_crossover_width_point(rect, 1., scale)[0]
        self.assertAlmostEqual(midpoint, sum(points) / 2.)
        drag = self.geometry.drag_tone_crossover_width
        for start in width_range + (1.,):
            for end in width_range + (1.,):
                x0 = self.geometry.tone_crossover_width_point(rect, start, scale)[0]
                x1 = self.geometry.tone_crossover_width_point(rect, end, scale)[0]
                self.assertAlmostEqual(drag(rect, start, x1 - x0, scale), end)
        self.assertEqual(drag(rect, 1., -500., scale), .25)
        self.assertEqual(drag(rect, 1., 500., scale), 2.)

    def test_tone_crossover_uses_normalized_output_lightness_for_position_and_drag(self):
        tone = self.settings.ToneSettings(peak_nits=2000.)
        appearance = self.settings.AppearanceSettings()
        self.assertEqual(appearance.tone_crossover, .45)
        rect = self.geometry.layout("TONE", 1200, 900)["appearance"]
        peak_j = self.geometry.tone_peak_j(tone)
        point = self.geometry.tone_crossover_point
        marker, pinned = point(rect, peak_j, appearance.tone_crossover)
        self.assertFalse(pinned)
        expected_y = rect[1] + self.appearance_scope.lightness_position(45., peak_j) * rect[3]
        self.assertAlmostEqual(marker[1], expected_y)
        for target in (.1, .45, 1., 1.4):
            end, _ = point(rect, peak_j, target)
            actual = self.geometry.drag_tone_crossover(
                rect, peak_j, appearance.tone_crossover, end[1] - marker[1],
            )
            self.assertAlmostEqual(actual, target)

    def test_tone_crossover_pins_above_peak_and_clamps_drag_to_range(self):
        rect = self.geometry.layout("TONE", 1200, 900)["appearance"]
        peak_j = 1.3
        point = self.geometry.tone_crossover_point
        drag = self.geometry.drag_tone_crossover
        marker, pinned = point(rect, peak_j, 1.4)
        self.assertTrue(pinned)
        self.assertEqual(marker, (rect[0], rect[1] + rect[3]))
        moved = drag(rect, peak_j, 1.4, -12.)
        self.assertGreaterEqual(moved, .1)
        self.assertLess(moved, peak_j)
        self.assertFalse(point(rect, peak_j, moved)[1])
        self.assertEqual(drag(rect, peak_j, .1, -1000.), .1)
        self.assertEqual(drag(rect, peak_j, 1.4, 1000.), 1.4)
        self.assertEqual(drag(rect, 2., .45, 1000.), 1.4)

    def test_appearance_crossover_hit_priority_prefers_tone_handle_at_intersection(self):
        tone = self.settings.ToneSettings()
        peak_j = self.geometry.tone_peak_j(tone)
        appearance = self.settings.AppearanceSettings(saturation_pivot=.01)
        rect = self.geometry.layout("TONE", 1200, 900)["appearance"]
        marker, pinned = self.geometry.tone_crossover_point(
            rect, peak_j, appearance.tone_crossover,
        )
        self.assertFalse(pinned)
        self.assertEqual(
            self.geometry.appearance_control_at(rect, appearance, peak_j, marker, 1.),
            "tone_crossover",
        )
        saturation = self.geometry.saturation_pivot_point(rect, appearance.saturation_pivot)
        self.assertEqual(
            self.geometry.appearance_control_at(
                rect, appearance, peak_j, (saturation[0], marker[1]), 1.,
            ),
            "tone_crossover",
        )
        other = replace(appearance, saturation_pivot=.7)
        other_marker, _ = self.geometry.tone_crossover_point(
            rect, peak_j, other.tone_crossover,
        )
        saturation_x = self.geometry.saturation_pivot_guide_x(rect, other)
        self.assertEqual(
            self.geometry.appearance_control_at(
                rect, other, peak_j, (saturation_x, other_marker[1]), 1.,
            ),
            "saturation_pivot",
        )

    def test_appearance_gain_hover_regions_and_horizontal_priority(self):
        for width, height, scale in ((304, 256, 1.), (1200, 900, 1.), (1600, 1200, 2.)):
            with self.subTest(width=width, height=height, scale=scale):
                tone = self.settings.ToneSettings()
                peak_j = self.geometry.tone_peak_j(tone)
                appearance = self.settings.AppearanceSettings(saturation_pivot=.5)
                rect = self.geometry.layout("TONE", width, height, scale)["appearance"]
                x, y, plot_width, plot_height = rect
                saturation_x = self.geometry.saturation_pivot_guide_x(rect, appearance)
                (_, tone_y), _ = self.geometry.tone_crossover_point(
                    rect, peak_j, appearance.tone_crossover,
                )
                strips = self.geometry.appearance_gain_strips(rect, tone_y, scale)
                self.assertAlmostEqual(strips["shadow_chroma"][3], plot_height * .12)
                self.assertAlmostEqual(strips["highlight_chroma"][3], plot_height * .12)
                guide_clearance = 6 * scale
                body_y = max(
                    (y + plot_height * .25, y + plot_height * .75),
                    key=lambda candidate: abs(candidate - tone_y),
                )
                left_area = (saturation_x - guide_clearance, body_y)
                right_area = (saturation_x + guide_clearance, body_y)
                self.assertEqual(self.geometry.appearance_control_at(
                    rect, appearance, peak_j, left_area, scale,
                ), "linear_spreads")
                self.assertEqual(self.geometry.appearance_control_at(
                    rect, appearance, peak_j, right_area, scale,
                ), "saturation_contrast")
                handle_x = self.geometry.saturation_pivot_point(
                    rect, appearance.saturation_pivot,
                )[0]
                self.assertEqual(
                    self.geometry.appearance_control_at(
                        rect, appearance, peak_j, (handle_x, body_y), scale,
                    ),
                    "saturation_pivot",
                )

                # Moving vertically through the plot body preserves the horizontal selection.
                right_body = (right_area[0], y + plot_height * .85)
                self.assertEqual(self.geometry.appearance_control_at(
                    rect, appearance, peak_j, right_body, scale,
                ), "saturation_contrast")
                top_strip = (right_area[0], y + plot_height * .9)
                self.assertEqual(
                    self.geometry.appearance_control_at(
                        rect, appearance, peak_j, top_strip, scale,
                    ),
                    "highlight_chroma",
                )
                bottom_strip = (left_area[0], y + plot_height * .1)
                self.assertEqual(
                    self.geometry.appearance_control_at(
                        rect, appearance, peak_j, bottom_strip, scale,
                    ),
                    "shadow_chroma",
                )

                self.assertEqual(
                    self.geometry.appearance_control_at(
                        rect, appearance, peak_j,
                        (saturation_x, y + plot_height * .5), scale,
                    ),
                    "saturation_pivot",
                )
                self.assertEqual(
                    self.geometry.appearance_control_at(
                        rect, appearance, peak_j, (x + 12 * scale, tone_y), scale,
                    ),
                    "tone_crossover",
                )

    def test_appearance_gain_edge_strips_hide_when_tone_guide_intersects_edge(self):
        rect = self.geometry.layout("TONE", 1200, 900)["appearance"]
        strips = self.geometry.appearance_gain_strips(rect, rect[1] + rect[3] - 3., 1.)
        self.assertNotIn("highlight_chroma", strips)
        self.assertIn("shadow_chroma", strips)

    def test_appearance_draws_background_grid_trace_and_crossover_guides(self):
        tone = self.settings.ToneSettings()
        appearance = self.settings.AppearanceSettings()
        box = self.geometry.layout("TONE", 1200, 900)
        rect = box["appearance"]
        x, y, width, height = rect
        peak_j = self.geometry.tone_peak_j(tone)
        trace = self.appearance_scope.analyze([[[75., 5., 5., 1.]]], peak_j)
        state = SimpleNamespace(appearance=trace, appearance_status="current",
                                tone_histogram=None)
        draw = Mock()
        display = self.display
        colors = display._PALETTE
        with (patch.multiple(display, _fill=draw.fill, _lines=draw.lines, _circle=draw.circle,
                             _text=draw.text, _draw_trace=draw.trace),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            display._draw_appearance(box, state, "grade", peak_j, self.settings.LinearSettings(spread=(50., -50.)),
                                     appearance, "linear_spreads")

        self.assertIn("CR Spread +50.0%   YB Spread -50.0%", [call.args[0] for call in draw.text.call_args_list])
        self.assertEqual(draw.fill.call_args_list[0].args, (rect, colors["plot"]))
        guide_x = self.geometry.saturation_pivot_guide_x(rect, appearance)
        self.assertEqual(draw.fill.call_args_list[1].args,
                         ((x, y, guide_x - x, height), colors["plot_highlight"]))
        self.assertGreater(colors["plot_highlight"][0], colors["plot"][0])
        self.assertEqual(colors["plot_highlight"][3], 1.)
        edge_indicators = [call.args for call in draw.lines.call_args_list
                           if call.args[1] == (*colors["text"][:3], .42)]
        self.assertEqual(edge_indicators, [])
        names = [call[0] for call in draw.mock_calls]
        self.assertLess(names.index("fill", 1), names.index("lines"))
        self.assertLess(names.index("lines"), names.index("trace"))

        grid = draw.lines.call_args_list[0].args
        self.assertEqual(grid[1], colors["grid"])
        reference_y = y + height * .8
        np.testing.assert_allclose(grid[0][6:8], [(x, reference_y), (x + width, reference_y)])
        ticks = [call.args for call in draw.text.call_args_list if call.args[0] == "1"]
        self.assertEqual(len(ticks), 2)
        self.assertTrue(all(tick[4] == colors["muted"] for tick in ticks))

        segments = [call.args[0] for call in draw.lines.call_args_list
                    if call.args[1][:3] == colors["C"][:3]]
        marker_x = x + width * .5
        self.assertEqual(segments[0][:4], [(guide_x, y), (guide_x, y + 5.),
                                           (guide_x, y + 10.), (guide_x, y + 15.)])
        radius = self.geometry.CROSSOVER_HANDLE_RADIUS
        self.assertEqual(set(segments[1]), {(marker_x - radius, y), (marker_x, y + radius),
                                            (marker_x + radius, y), (marker_x, y - radius)})
        circle = draw.circle.call_args.args
        tone_y = self.geometry.tone_crossover_point(
            rect, peak_j, appearance.tone_crossover,
        )[0][1]
        self.assertEqual(circle[:2], ((x, tone_y), radius))
        self.assertEqual(circle[2][:3], colors["orange"][:3])
        horizontal = next(call.args[0] for call in draw.lines.call_args_list
                          if call.args[1][:3] == colors["orange"][:3])
        self.assertEqual(horizontal[:4], [(x, tone_y), (x + 5., tone_y),
                                           (x + 10., tone_y), (x + 15., tone_y)])

        appearance_title = next(
            call.args for call in draw.text.call_args_list
            if call.args[0] == "Appearance Distribution"
        )
        with (patch.multiple(display, _fill=draw.fill, _lines=draw.lines,
                             _circle=draw.circle, _text=draw.text,
                             _draw_appearance=Mock(), _draw_tone_curve=Mock(),
                             _slider=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            display._draw_tone(
                box, None, "grade", self.settings.LinearSettings(), tone,
                appearance, None, None,
            )
        tone_title = next(
            call.args for call in draw.text.call_args_list
            if call.args[0] == "Tone Curve"
        )
        self.assertEqual(appearance_title[3], tone_title[3])
        self.assertEqual(tone_title[3], 10 * box["scale"])

    def test_warp_draws_connected_diamonds_and_highlights_the_selected_pair(self):
        display = self.display
        settings = self.kernel.Settings()
        box = self.geometry.layout("WARP", 1200, 900)
        x, y, width, height = box["scope"]
        strokes = {}

        def edge(start, end):
            return frozenset(tuple(np.round(p, 6)) for p in (start, end))

        def record_lines(points, color, *_args, **_kwargs):
            vertices = iter(points)
            for start, end in zip(vertices, vertices, strict=True):
                strokes[edge(start, end)] = color

        with (patch.multiple(display, _lines=record_lines, _fill=Mock(), _circle=Mock(),
                             _text=Mock(), _warp_slider=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            display._draw_warp(box, None, "grade", settings.warp, settings.adaptance,
                               settings.tone, selection=4, anchor=2, family="perpendicular")

        view = display.warp_geometry.web(settings.warp, settings.adaptance, settings.tone)
        for index, pair in enumerate(view.perpendicular_segments):
            color = display._PALETTE["text" if index == 2 else "orange"]
            endpoints = np.array((x, y)) + (pair + 1.) * (width / 2., height / 2.)
            self.assertEqual(strokes[edge(*endpoints)], color)
            for px, py in endpoints:
                corners = ((px, py + 3.5), (px + 3.5, py), (px, py - 3.5), (px - 3.5, py))
                for start, end in zip(corners, corners[1:] + corners[:1]):
                    self.assertEqual(strokes[edge(start, end)], color)

    def test_warp_views_share_web_strokes_and_select_trace_and_center(self):
        display = self.display
        settings = self.kernel.Settings()
        adaptance = self.kernel.AdaptanceSettings(targets=((2., -1.), (3., 4.), (-5., 2.), (1., 6.)))
        box = self.geometry.layout("WARP", 1200, 900)
        state = SimpleNamespace(warp=tuple(object() for _ in range(5)))

        def render(selection):
            draw = SimpleNamespace(strokes=[], circle=Mock(), slider=Mock(), trace=Mock())

            def record_lines(points, color, width, **_kwargs):
                draw.strokes.append((tuple(points), color, width))

            with (patch.multiple(display, _lines=record_lines, _circle=draw.circle, _fill=Mock(),
                                 _text=Mock(), _warp_slider=draw.slider, _draw_trace=draw.trace),
                  patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                display._draw_warp(box, state, "grade", settings.warp, adaptance,
                                   settings.tone, selection, None, "radial")
            draw.trace.assert_called_once_with(box["scope"], state.warp[selection], ("grade", "warp"))
            return draw

        all_view = render(4)
        all_view.slider.assert_not_called()
        x, y, side, _ = box["scope"]
        radius = side / 2
        view = display.warp_geometry.web(settings.warp, adaptance, settings.tone)
        for index, (cx, cy) in enumerate(view.centers):
            with self.subTest(selection=index):
                selected = render(index)
                self.assertEqual(selected.strokes, all_view.strokes)
                self.assertEqual(selected.circle.call_count, all_view.circle.call_count + 1)
                center = x + radius + radius * cx, y + radius + radius * cy
                selected.circle.assert_any_call(center, 5., display._PALETTE["C"], 2.)
                selected.slider.assert_called_once()
                self.assertEqual(selected.slider.call_args.args[0], box["adaptance_half_influence_saturation"])

    def test_linear_guides_use_half_opacity_orange_and_neutral_skin_line(self):
        rect = self.geometry.layout("LINEAR", 1200, 900)["scope"]
        center = (rect[0] + rect[2] * .5, rect[1] + rect[3] * .5)
        targets = self.geometry.scope_targets(rect)
        colors = self.display._PALETTE
        lines, circles, labels = Mock(), Mock(), Mock()
        with patch.multiple(self.display, _lines=lines, _circle=circles, _text=labels):
            self.display._guides(rect, 1.)

        orange_half = (*colors["orange"][:3], .5)
        rings = [call.args for call in circles.call_args_list
                 if call.args[1] == rect[2] * .5]
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0][2], orange_half)
        self.assertEqual(rings[0][3], 1.)

        for label, point in targets.items():
            with self.subTest(target=label):
                target = next(
                    call.args for call in lines.call_args_list
                    if call.kwargs.get("cache") == ("target", rect, 1., label)
                )
                self.assertEqual(target[1], orange_half)
                text_call = next(call.args for call in labels.call_args_list
                                 if call.args[0] == label)
                self.assertEqual(text_call[4], orange_half)
                self.assertFalse(any(
                    tuple(call.args[0]) == (center, point)
                    for call in lines.call_args_list
                    if isinstance(call.args[0], tuple)
                ), f"Unexpected center-to-{label} target segment")

        skin = next(call.args for call in lines.call_args_list
                    if call.args[1] == (*colors["reference"][:3], .32))
        self.assertEqual(skin[0][0], center)
        self.assertEqual(skin[2], 1.)

    def test_appearance_gain_drag_and_prepared_stage_stays_finite(self):
        rect = (0., 0., 200., 100.)
        for field in ("saturation_contrast", "shadow_chroma", "highlight_chroma"):
            with self.subTest(field=field):
                low, high = self.settings.APPEARANCE_LIMITS[field]
                value = 1. if field == "saturation_contrast" else 0.
                self.assertEqual(self.geometry.drag_appearance_gain(rect, field, value, 1000., self.settings.AppearanceSettings()), high)
                self.assertEqual(self.geometry.drag_appearance_gain(rect, field, value, -1000., self.settings.AppearanceSettings()), low)

        points = np.asarray(((-85., 28., -14.), (72., 24., 31.), (130., -52., 17.)))
        for contrast, shadow, highlight in ((4., -4., 4.), (.1, 4., -4.)):
            with self.subTest(contrast=contrast):
                settings = self.settings.AppearanceSettings(
                    saturation_contrast=contrast,
                    shadow_chroma=shadow, highlight_chroma=highlight,
                )
                prepared = self.kernel.prepare(self.kernel.Settings(appearance=settings))
                result = prepared._appearance_gain(points, settings)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(result.shape, points.shape)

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
        self.assertEqual(tone["size"], (500., 340.))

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
