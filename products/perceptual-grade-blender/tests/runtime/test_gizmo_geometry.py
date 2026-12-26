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
                self.assertEqual(set(box["output_values"]), set(self.settings.OUTPUT_LIMITS) - {"shared_limit"})
                column = (*box["output_headers"].values(), *box["output_labels"].values(),
                          *box["output_values"].values(), box["shared_limit_title"], box["shared_limit"])
                buttons_top = max(b + h for _, b, _, h in (box["limit_to_gamut"], box["affected_only"]))
                for left, bottom, width, height in column:
                    self.assertGreater(left, x + plot_width)
                    self.assertGreater(bottom, buttons_top)
                    self.assertLess(bottom + height, box["output_title"][1])
                    self.assertLessEqual(left + width, box["rect"][0] + box["rect"][2])
                for (a, b, w, h), (c, d, u, v) in combinations(column, 2):
                    self.assertTrue(a + w <= c or c + u <= a or b + h <= d or d + v <= b)
                for left, bottom, width, height in (*box["output_values"].values(), box["shared_limit_title"]):
                    point = left + width / 2, bottom + height / 2
                    self.assertIsNone(self.output_geometry.control_at(
                        box, "Linear Rec.709", self.settings.OutputSettings(), point))

    def test_output_guides_use_native_white_and_rgb_secondaries(self):
        settings = self.settings.OutputSettings(shared_limit=1.5)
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
                        shared_limit=limit)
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
                                drag = partial(geometry.drag_value, rect, space, tick.field, value, scale=scale,
                                               ray=guide.name if tick is guide.limit else None)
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

    def test_output_shared_limit_uses_linear_motion_and_moves_all_ticks(self):
        geometry = self.output_geometry
        settings = self.settings.OutputSettings()
        for box in self.output_boxes():
            rect, scale = box["shared_limit"], box["scale"]
            for value in (1., 1.25, 1.5, 2.):
                self.assertEqual(geometry.shared_limit_position(value), value-1.)
                moved = geometry.drag_value(rect, "ACEScg", "shared_limit", 1.,
                                            (value-1.) * rect[2], -80., scale)
                self.assertAlmostEqual(moved, value)
                guides = geometry.guides(box["output"], "ACEScg", replace(settings, shared_limit=moved), scale)
                self.assertEqual([g.limit.field for g in guides], ["shared_limit"] * 3)
                for g in guides:
                    self.assertEqual(g.boundary == g.limit.anchor, value == 1.)

    def test_output_highlights_follow_the_tick_and_dim_when_disabled(self):
        display = self.display
        box = self.geometry.layout("OUTPUT", 304, 256)
        settings = self.settings.OutputSettings(magenta_threshold=1., shared_limit=1.)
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
        self.assertIn("Shared Limit", values)
        self.assertEqual([v for v in values if len(v) == 5 and v[1] == "."],
                         ["0.800", "1.000", "0.800", "1.000"])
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
        x, y, width, height = box["shared_limit"]
        notch = x
        self.assertTrue(any(math.isclose(a[0], notch) and a[0] == b[0] and y <= a[1] < b[1] <= y + height
                            for call in normal.lines.call_args_list if len(call.args[0]) == 2
                            for a, b in [call.args[0]]))
        self.assertGreater(render("shared_limit").circle.call_args.args[1], normal.circle.call_args.args[1])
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
            render("shared_limit").assert_not_called()
            render("shared_limit", enabled=False).assert_not_called()

    def test_exact_tone_at_all_drag_targets_and_fixed_white(self):
        for ev in ((0., 0., 0.), (-1., .5, -1.), (2., -.25, 1.)):
            tone = self.settings.ToneSettings(input_ev=ev, shadow_contrast=.8)
            model = self.geometry.tone_model(tone)
            sources, targets = self.geometry.tone_anchor_levels(model)
            self.assertEqual(sources[2], 1.)
            self.assertEqual(targets[2], 1.)
            self.assertEqual(self.geometry.tone_peak_j(tone), targets[-1])
            np.testing.assert_allclose(model.remap(sources*100.), targets*100., atol=1e-10)

    def test_tone_knots_and_spline_hit_the_drawn_positions(self):
        g = self.tone_geometry
        for ev in ((0., 0., 0.), (1., -.75, 1.), (-.5, .5, -1.)):
            tone = self.settings.ToneSettings(input_ev=ev, shadow_contrast=.8, tone_tangent_stops=1.3)
            model = self.geometry.tone_model(tone)
            peak = self.geometry.tone_peak_j(tone)
            for box in self.tone_boxes():
                with self.subTest(size=box["size"], scale=box["scale"], ev=ev):
                    rect, scale = box["curve"], box["scale"]
                    hit = partial(g.control_at, box, tone, 1)
                    fields = ("input_shadows_ev", "input_midtones_ev", None, "input_highlights_ev")
                    for i, name in enumerate(fields, 1):
                        point = self.geometry.curve_point(rect, model.source[i], model.target[i], peak)
                        self.assertEqual(hit(point), name)
                    curves = g.segments(rect, tone)
                    np.testing.assert_allclose(curves[:-1, -1], curves[1:, 0])
                    self.assertAlmostEqual(curves[-1, -1, 0],
                                           rect[0] + rect[2] * min(1., model.source[-1] / peak))
                    self.assertLessEqual(curves[-1, -1, 1], rect[1] + rect[3] + 1.e-9)
                    for i, curve in enumerate(curves):
                        # Very short intervals can be covered by their anchor circles.
                        midpoint = curve[len(curve) // 2]
                        if min(math.dist(endpoint, midpoint) for endpoint in (curve[0], curve[-1])) > 7 * scale:
                            self.assertEqual(hit(midpoint), "shadow_contrast" if i == 1 else "tone_tangent_stops")

    def test_black_disc_and_arrows_are_independent_of_curve_background(self):
        g = self.tone_geometry
        maximum = self.settings.TONE_LIMITS["merged_black_level"][1]
        for box in self.tone_boxes():
            rect, scale = box["curve"], box["scale"]
            x, y, side, _ = rect
            tone = self.settings.ToneSettings()
            hit = partial(g.control_at, box, tone, 1)
            self.assertEqual(hit((x + .75 * side, y + .2 * side)), "exposure")
            self.assertIsNone(hit((x + .75 * side, y - 10 * scale)))
            for fraction in (0., .8, 1.):
                value = fraction * maximum
                bx, by = g.black_point(rect, value)
                self.assertAlmostEqual(bx, x + .25 * side * fraction)
                self.assertEqual(by, y + .75 * side)
                hit = partial(g.control_at, box, replace(tone, merged_black_level=value), 1)
                for dx in (-15, -14, 0, 14, 15):
                    for dy in (-10, 0, 10):
                        self.assertEqual(hit((bx + dx * scale, by + dy * scale)), "merged_black_level")
                self.assertEqual(hit((bx, by + 11 * scale)), "exposure")
                self.assertEqual(hit((bx, by - 11 * scale)), "exposure")
                self.assertEqual(hit((bx + 16 * scale, by)), "exposure")
                if fraction == 0.:
                    self.assertIsNone(hit((bx - 16 * scale, by)))
            lifted = replace(tone, merged_black_level=maximum * .8)
            bx, _ = g.black_point(rect, lifted.merged_black_level)
            self.assertEqual(g.control_at(box, lifted, 1, (bx, y + .2 * side)), "shadow_contrast")

    def test_no_follow_control_in_the_gap_between_plots(self):
        for box in self.tone_boxes():
            x, y, width, height = box["appearance"]
            point = (x + width + 7 * box["scale"], y + height / 2)
            self.assertIsNone(self.tone_geometry.control_at(box, self.settings.ToneSettings(), 1, point))
            self.assertIsNone(self.distribution_geometry.control_at(
                box["appearance"], self.settings.AppearanceSettings(), point, box["scale"]))

    def test_tone_drags_use_only_the_control_axis_and_clamp_at_limits(self):
        g = self.tone_geometry
        for box in self.tone_boxes():
            rect = box["curve"]
            for mode in g.FIELDS:
                low, high = (self.geometry.EXPOSURE_RANGE if mode == "exposure"
                             else self.settings.TONE_LIMITS[mode])
                start = (low + high) * .5
                drag = partial(g.drag_value, mode, start, rect=rect)
                dx, dy = (0., rect[3]) if mode in g.VERTICAL else (rect[2], 0.)
                self.assertEqual(drag(dy, dx), start)
                self.assertGreater(drag(dx / 10, dy / 10), start)
                self.assertLess(drag(-dx / 10, -dy / 10), start)
                self.assertEqual(drag(dx, dy), high)
                self.assertEqual(drag(-dx, -dy), low)
            maximum = self.settings.TONE_LIMITS["merged_black_level"][1]
            self.assertAlmostEqual(g.drag_value("merged_black_level", 0., .125 * rect[2], 0., rect),
                                   maximum / 2.)

    def distribution_plots(self):
        for scale in (1., 1.5, 2.):
            for width, height in ((304, 256), (1200, 900)):
                box = self.geometry.layout("TONE", width * scale, height * scale, scale)
                yield box["appearance"], scale

    def test_follow_contours_match_tone_and_saturation_at_every_knot(self):
        g = self.distribution_geometry
        rect = (15., 30., 360., 210.)
        x, y, width, height = rect
        levels = np.array((.25, .5, .75))
        raw = self.settings.SATURATION_AXIS_SCALE * levels / np.sqrt(1. - levels**2)
        rays = np.column_stack((np.ones(3), raw, np.zeros(3)))
        for follow in (-1., 0., .7, 1.):
            tone = self.settings.ToneSettings(input_ev=(-2., 1., .5), shadow_contrast=1.,
                                              color_follows_contrast=follow)
            appearance = self.settings.AppearanceSettings(saturation_contrast=1.75, saturation_stops=.4)
            grade = self.kernel.prepare(self.kernel.Settings(tone=tone, appearance=appearance))
            curves = g.follow_contours(rect, tone, appearance)
            self.assertIs(curves, g.follow_contours(rect, tone, appearance))
            self.assertFalse(curves.flags.writeable)
            self.assertTrue(np.all(np.diff(curves[..., 1], axis=1) > 0.))
            self.assertTrue(np.all(np.diff(curves[..., 0], axis=0) > 0.))
            self.assertAlmostEqual(curves[0, 0, 1], y)
            self.assertAlmostEqual(curves[0, -1, 1], y + height)
            for source, target in zip(grade.tone.source[1:], grade.tone.target[1:], strict=True):
                samples = self.kernel.warp6.ray(rays, source * 100.)
                moved = grade.forward_chart(samples)
                xy = self.appearance_scope.saturation_coordinates(moved[:, 0], moved[:, 1:])
                expected_x = x + width * np.linalg.norm(xy, axis=1)
                expected_y = y + height * self.appearance_scope.lightness_position(
                    target * 100., self.geometry.tone_peak_j(tone))
                index = np.argmin(abs(curves[1, :, 1] - expected_y))
                np.testing.assert_allclose(curves[:, index, 1], expected_y, atol=1.e-10)
                np.testing.assert_allclose(curves[:, index, 0], expected_x, atol=1.e-10)
            compressed = replace(appearance, saturation_knee=.1, sqrt_chroma_compression_strength=2.,
                                 compression_slope=.5)
            lifted = replace(tone, merged_black_level=10.)
            np.testing.assert_array_equal(g.follow_contours(rect, lifted, compressed), curves)

    def test_follow_responsive_segments_and_press_relative_drag(self):
        g = self.distribution_geometry
        tone = self.settings.ToneSettings(input_ev=(-2., 1., .5), shadow_contrast=1.)
        for scale in (1., 2.):
            rect = (15., 30., 480. * scale, 240. * scale)
            for contrast, stops in ((1., 0.), (2., .45), (3., -1.)):
                appearance = self.settings.AppearanceSettings(saturation_contrast=contrast,
                                                              saturation_stops=stops)
                center = g.follow_contours(rect, tone, appearance)[1]
                low, high = (g.follow_contours(rect, replace(tone, color_follows_contrast=v), appearance)[1]
                             for v in (-1., 1.))
                span = high[:, 0] - low[:, 0]
                mask = g.follow_responsive(rect, tone, appearance, scale)
                self.assertFalse(mask.flags.writeable)
                self.assertEqual(mask.shape, (len(center) - 1,))
                self.assertTrue(np.all(np.abs(span[:-1][mask]) >= 12. * scale))
                self.assertTrue(np.all(np.abs(span[1:][mask]) >= 12. * scale))
                hit = partial(g.follow_hit, rect, tone, appearance, scale=scale)
                self.assertIsNone(hit(center[0] - (0., 1.)))
                self.assertIsNone(hit((center[-1, 0], rect[1] + rect[3])))
                for sign in (-1., 1.):
                    index = np.argmax(sign * span[:-1] * mask)
                    self.assertGreater(sign * span[index], 0.)
                    px, py = center[index]
                    self.assertIsNone(hit((px + 4.1 * scale, py)))
                    sample = hit((px + 3.9 * scale, py))
                    self.assertIsNotNone(sample)
                    np.testing.assert_allclose(g.follow_point(rect, sample, 0.), (px, py))
                    for start in (.35, 0.):
                        drag = partial(g.drag_follow, sample, start, rect=rect)
                        self.assertEqual(drag(0.), start)
                        self.assertEqual(drag(sign * rect[2]), 1.)
                        self.assertEqual(drag(-sign * rect[2]), -1.)
                        sx, sy = g.follow_point(rect, sample, start)
                        for value in (-1., -.25, 0., .5, 1.):
                            moved = replace(tone, color_follows_contrast=value)
                            tx, ty = g.follow_contours(rect, moved, appearance)[1, index]
                            self.assertAlmostEqual(ty, sy)
                            self.assertAlmostEqual(drag(tx - sx), value)

    def test_follow_grip_tracks_steep_segments_in_wide_plots(self):
        g = self.distribution_geometry
        rect = (15., 30., 1024., 82.)
        for ev, tangent, shadow in (((7.85, -.149, -2.29), 4., 2.), ((-4.3, -8.9, 3.3), -4., -2.),
                                    ((-4., 1.99, -2.29), 4., 2.)):
            for follow in (-1., 1.):
                tone = self.settings.ToneSettings(input_ev=ev, tone_tangent_stops=tangent,
                                                  shadow_contrast=shadow, color_follows_contrast=follow)
                appearance = self.settings.AppearanceSettings(saturation_contrast=4., saturation_stops=.25)
                center = g.follow_contours(rect, tone, appearance)[1]
                active = g.follow_responsive(rect, tone, appearance, 1.)
                steep = active & (np.abs(np.diff(center[:, 0])) > 1.)
                errors = []
                for midpoint in (center[:-1][steep] + center[1:][steep]) * .5:
                    sample = g.follow_hit(rect, tone, appearance, midpoint, 1.)
                    errors.append(math.dist(g.follow_point(rect, sample, follow), midpoint))
                with self.subTest(ev=ev, follow=follow):
                    self.assertTrue(errors)
                    self.assertLess(max(errors), .25)

    def test_flat_and_insensitive_follow_contours_leave_regions_available(self):
        g = self.distribution_geometry
        for rect, scale in self.distribution_plots():
            for ev in (0., 1.e-6):
                tone = self.settings.ToneSettings(input_ev=(ev, 0., 0.), color_follows_contrast=1.)
                appearance = self.settings.AppearanceSettings(saturation_stops=-.5)
                curves = g.follow_contours(rect, tone, appearance)
                if ev == 0.:
                    for curve, mark in zip(curves, g.contrast_samples(rect, appearance), strict=True):
                        np.testing.assert_allclose(curve[:, 0], mark[0])
                self.assertFalse(g.follow_responsive(rect, tone, appearance, scale).any())
                self.assertIsNone(g.follow_hit(rect, tone, appearance, curves[1, len(curves[1]) // 2], scale))

    def test_distribution_regions_follow_the_knee_and_the_mapped_pivot(self):
        g = self.distribution_geometry
        for rect, scale in self.distribution_plots():
            x, y, width, height = rect
            cases = ((0., 0.), (0., .25), (0., .5), (0., .65), (0., .95),
                     (-2., .65), (2., .65), (2., 0.), (-2., .95))
            for stops, knee in cases:
                with self.subTest(rect=rect, stops=stops, knee=knee):
                    settings = self.settings.AppearanceSettings(saturation_stops=stops, saturation_knee=knee)
                    center = g.contrast_handles(rect, settings, scale)[1][0]
                    pivot = (center - x) / width

                    def hit(saturation):
                        point = x + saturation * width, y + height / 2
                        return g.control_at(rect, settings, point, scale)

                    marker = g.knee_point(rect, knee)
                    self.assertEqual(marker, (x + width * knee, y))
                    self.assertEqual(g.control_at(rect, settings, marker, scale), "saturation_knee")
                    self.assertEqual(hit(knee), "saturation_knee")
                    self.assertIsNone(g.control_at(rect, settings, (x, y - 15 * scale), scale))
                    self.assertIsNone(hit(1.01))
                    end = min(knee, pivot)
                    np.testing.assert_allclose(g.region(rect, settings, "saturation_stops"),
                                               (x, y, end * width, height))
                    np.testing.assert_allclose(g.region(rect, settings, "compression"),
                                               (marker[0], y, x + width - marker[0], height))
                    if end > 0.:
                        self.assertEqual(hit(end / 2), "saturation_stops")
                    self.assertEqual(hit((1. + knee) / 2), "compression")
                    self.assertEqual(hit(1.), "compression")
                    if math.isclose(knee, pivot):
                        self.assertEqual(hit(pivot), "saturation_knee")
                    elif knee < pivot:
                        self.assertEqual(hit((knee + pivot) / 2), "compression")
                        self.assertEqual(hit(pivot), "compression")
                    else:
                        self.assertIsNone(g.control_at(rect, settings, (center, y + height / 2), scale))
                        self.assertIsNone(hit((pivot + knee) / 2))
                    if knee == .65:
                        expected = "saturation_stops" if stops > 0. else None
                        self.assertEqual(hit(.55), expected)

    def test_distribution_drags_use_full_plot_and_independent_compression_axes(self):
        g = self.distribution_geometry
        self.assertEqual(g.FIELDS["saturation_stops"], ("saturation_stops",))
        self.assertEqual(g.FIELDS["compression"], ("sqrt_chroma_compression_strength", "compression_slope"))
        maximum = self.settings.APPEARANCE_LIMITS["sqrt_chroma_compression_strength"][1]
        for rect, _ in self.distribution_plots():
            width, height = rect[2:]
            drag = partial(g.drag_values, rect=rect)
            self.assertEqual(drag("saturation_stops", (0.,), width / 4, height), (1.,))
            self.assertEqual(drag("saturation_stops", (0.,), -width, 0.), (-2.,))
            self.assertEqual(drag("saturation_knee", (.5,), width / 4, height), (.75,))
            self.assertEqual(drag("saturation_knee", (.5,), width, 0.), (.95,))
            self.assertEqual(drag("saturation_knee", (.5,), -width, 0.), (0.,))
            compress = partial(drag, "compression", (maximum / 2, 0.))
            np.testing.assert_allclose(compress(-width / 4, 0.), (.75 * maximum, 0.))
            np.testing.assert_allclose(compress(width / 4, 0.), (.25 * maximum, 0.))
            self.assertEqual(compress(0., height / 4), (maximum / 2, -.5))
            self.assertEqual(compress(0., -height / 4), (maximum / 2, .5))
            self.assertEqual(compress(-width, height), (maximum, -1.))
            self.assertEqual(compress(width, -height), (0., 1.))

    def test_distribution_contrast_samples_match_the_grade_before_compression(self):
        g = self.distribution_geometry
        positions = np.array((.25, .5, .75))
        samples = np.zeros((3, 3))
        samples[:, 0] = 50.
        samples[:, 1] = 50. * self.settings.SATURATION_AXIS_SCALE * positions / np.sqrt(1. - positions**2)
        for contrast, stops in ((.1, -2.), (.1, 2.), (1., 0.), (1., -1.),
                                (1.75, .375), (4., -2.), (4., 2.)):
            appearance = self.settings.AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
            grade = self.kernel.prepare(self.kernel.Settings(appearance=appearance))
            moved = grade.forward_chart(samples)
            xy = self.appearance_scope.saturation_coordinates(moved[:, 0], moved[:, 1:])
            expected = np.linalg.norm(xy, axis=1)
            compressed = replace(appearance, saturation_knee=0., sqrt_chroma_compression_strength=2.,
                                 compression_slope=.5)
            for rect, scale in self.distribution_plots():
                with self.subTest(rect=rect, contrast=contrast, stops=stops):
                    x, y, width, height = rect
                    marks = g.contrast_samples(rect, appearance)
                    caps = g.contrast_handles(rect, appearance, scale)
                    self.assertEqual(g.contrast_handles(rect, compressed, scale), caps)
                    actual = [(px - x) / width for px, _ in marks]
                    np.testing.assert_allclose(actual, expected, atol=1.e-12)
                    if contrast == 1. and stops == 0.:
                        np.testing.assert_allclose(actual, positions)
                    modes = ("contrast_left", None, "contrast_right")
                    for mark, cap, offset, mode in zip(marks, caps, (-9., 0., 9.), modes, strict=True):
                        self.assertEqual(mark[1], y + height)
                        self.assertEqual(cap, (mark[0] + offset * scale, mark[1] + 15. * scale))
                        position = (mark[0] - x) / width
                        settings = replace(appearance, saturation_knee=min(.95, position))
                        self.assertIsNone(g.control_at(rect, settings, mark, scale))
                        for point in (cap, tuple(map(round, cap))):
                            self.assertEqual(g.control_at(rect, settings, point, scale), mode)
                        if position <= .95:
                            below = mark[0], mark[1] - 5 * scale
                            self.assertEqual(g.control_at(rect, settings, below, scale), "saturation_knee")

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

    def test_tone_draws_the_active_control_and_no_sliders(self):
        display = self.display
        settings = self.kernel.Settings()
        box = self.geometry.layout("TONE", 1200, 900)
        with (patch.dict(sys.modules, gpu=Mock()),
              patch.multiple(display, _fill=Mock(), _lines=Mock(), _circle=Mock(), _text=Mock(),
                             _contrast_caps=Mock(), _draw_follow_contours=Mock(), _black_disc=Mock(),
                             _draw_tone_legend=Mock(), _warp_slider=Mock(), _exposure_slider=Mock()),
              patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
            g = self.distribution_geometry
            for mode, label in (("saturation_knee", "Saturation Knee"), ("saturation_stops", "Saturation"),
                                ("contrast_left", "Saturation Contrast"), ("contrast_right", "1.000×"),
                                ("compression", "Compression Density"), ("tone_tangent_stops", "Tangent"),
                                ("shadow_contrast", "Shadow Slope"), ("color_follows_contrast", "Color Follows Contrast"),
                                ("exposure", "Exposure"), ("merged_black_level", "Black Level")):
                display._text.reset_mock()
                display._fill.reset_mock()
                display._draw_tone(box, None, "grade", settings.linear, settings.tone, settings.appearance,
                                   1, mode, self.tone_geometry.segments(box["curve"], settings.tone)[1, 20])
                self.assertIn(label, display._text.call_args.args[0])
                if mode in {"compression", "saturation_stops"}:
                    display._fill.assert_any_call(g.region(box["appearance"], settings.appearance, mode),
                                                  display._PALETTE["plot_highlight"])
                caps = g.contrast_handles(box["appearance"], settings.appearance, 1.)
                display._draw_follow_contours.assert_called_with(
                    box["appearance"], 1., settings.tone, settings.appearance, mode == "color_follows_contrast", None)
                black = self.tone_geometry.black_point(box["curve"], 0.)
                for icon, point, active in ((display._contrast_caps, caps, mode in g.CONTRAST_HANDLES),
                                            (display._black_disc, black, mode == "merged_black_level")):
                    icon.assert_called_with(point, display._PALETTE["orange" if active else "ivory"], 1.)
            display._draw_tone_legend.assert_not_called()
            display._warp_slider.assert_not_called()
            display._exposure_slider.assert_not_called()
            display._circle.assert_any_call(g.knee_point(box["appearance"], .65),
                                            4., (*display._PALETTE["C"][:3], .96), 1.5)

    def test_tone_idle_key_fits_the_readout_in_both_languages(self):
        display = self.display
        blf = Mock()
        with (patch.dict(sys.modules, blf=blf),
              patch.multiple(display, _contrast_caps=Mock(), _follow_icon=Mock(), _black_disc=Mock(), _text=Mock())):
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
                            tr(prefix + "saturation_contrast"), tr(prefix + "color_follows_contrast"),
                            tr("property.merged_black_level"),
                        ])
                        centers = (display._contrast_caps.call_args.args[0][1],
                                   display._follow_icon.call_args.args[0], display._black_disc.call_args.args[0])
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
            display._draw_warp(box, None, "grade", settings.warp, settings.toning, settings.tone,
                               5, 1, "midpoint")
            self.assertEqual(display._warp_slider.call_count, 6)
            strokes = [args.args for args in display._lines.call_args_list if len(tuple(args.args[0])) == 8]
            self.assertEqual(sum(s[1] == display._PALETTE["text"] for s in strokes), 1)
            self.assertGreaterEqual(sum(s[1] == display._PALETTE["orange"] for s in strokes), 5)

    def test_warp_views_share_web_strokes_and_select_trace_and_center(self):
        display = self.display
        settings = self.kernel.Settings()
        toning = self.kernel.ToningSettings(targets=((2., -1.), (3., 4.), (-5., 2.), (1., 6.), (.4, 1.)))
        box = self.geometry.layout("WARP", 1200, 900)
        state = SimpleNamespace(warp=tuple(object() for _ in range(6)))

        def render(selection):
            draw = SimpleNamespace(strokes=[], circle=Mock(), slider=Mock(), trace=Mock())

            def record_lines(points, color, width, **_kwargs):
                draw.strokes.append((tuple(points), color, width))

            with (patch.multiple(display, _lines=record_lines, _circle=draw.circle, _fill=Mock(),
                                 _text=Mock(), _warp_slider=draw.slider, _draw_trace=draw.trace),
                  patch.object(display.localization, "tr", partial(display.localization.tr, locale="en"))):
                display._draw_warp(box, state, "grade", settings.warp, toning,
                                   settings.tone, selection, None, "radial")
            draw.trace.assert_called_once_with(box["scope"], state.warp[selection], ("grade", "warp"))
            draw.slider.assert_called_once_with(
                box["warp_neutral_protection"], "Neutral Protection", settings.warp.neutral_protection,
                (.05, 1.), box["scale"],
            )
            return draw

        all_view = render(5)
        x, y, side, _ = box["scope"]
        radius = side / 2
        view = display.warp_geometry.web(settings.warp, toning)
        for index, (cx, cy) in enumerate(view.centers):
            with self.subTest(selection=index):
                selected = render(index)
                self.assertEqual(selected.strokes, all_view.strokes)
                self.assertEqual(selected.circle.call_count, all_view.circle.call_count + 1)
                center = x + radius + radius * cx, y + radius + radius * cy
                selected.circle.assert_any_call(center, 5., display._PALETTE["C"], 2.)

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
