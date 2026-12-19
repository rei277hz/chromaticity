"""Exercise installed Gizmo interactions through the Grade modal callback."""

from collections import deque
from dataclasses import replace
from functools import lru_cache
import importlib
from pathlib import Path
import runpy

import bpy
import numpy as np


gesture_input = runpy.run_path(str(Path(__file__).with_name("gesture_input.py")))
FixtureClock = gesture_input["FixtureClock"]
GestureInput = gesture_input["GestureInput"]


class ExpectedGrade:
    def __init__(self, extension):
        prepare = importlib.import_module(extension.__name__ + ".kernel.prepare").prepare
        self.prepare = lru_cache(maxsize=8)(prepare)
        self.output = importlib.import_module(extension.__name__ + ".kernel.output")

    def analyze(self, settings, pixels):
        grade = self.prepare(settings)
        rgb = self.output.output_rgb(grade.forward_rgb(pixels))
        return rgb, grade.appearance_from_rgb(rgb)

    def pixel(self, settings, color):
        return self.analyze(settings, np.asarray(color).reshape(1, 1, 4))[0][0, 0]


def encoded_rgb(color, exposure=0.0):
    linear = np.asarray(color[:3]) * 2.0 ** exposure
    magnitude = np.abs(linear)
    return np.sign(linear) * np.where(
        magnitude < 0.018, 4.5 * magnitude, 1.099 * magnitude ** 0.45 - 0.099,
    )


def scope_tint(code):
    clipped = np.clip(code, 0.0, 1.0)
    peak = clipped.max()
    return clipped / peak if peak > 0 else np.ones(3)


def chroma_bin(code):
    luma = np.dot(code, (0.2126, 0.7152, 0.0722))
    cr, cb = (code[0] - luma) / 1.5748, (code[2] - luma) / 1.8556
    return tuple(int((value + 0.65) * 144 / 1.3) for value in (cr, cb))


def complete_trace(display):
    trace = display.rgba
    assert trace.shape == (144, 144, 4) and trace.dtype == np.float32
    assert not trace.flags.writeable
    assert np.isfinite(trace).all() and np.all((0 <= trace) & (trace <= 1))
    assert np.shares_memory(display.brightness, trace)
    np.testing.assert_array_equal(display.brightness, trace[..., 3])
    return trace


def complete_tone_histogram(display):
    histogram = display.tone_histogram
    assert display.rgba is None
    assert histogram.shape == (128,) and histogram.dtype == np.float32
    assert not histogram.flags.writeable
    assert np.isfinite(histogram).all() and np.all(histogram >= 0) and histogram.any()
    return histogram


def assert_solid_trace(display, color, exposure=0.0, *, tolerance=1e-3):
    trace = complete_trace(display)
    peak = np.unravel_index(np.argmax(display.brightness), display.brightness.shape)
    assert np.count_nonzero(display.brightness) > 1, "Expected a smoothed trace"
    np.testing.assert_allclose(trace[peak][:3], scope_tint(encoded_rgb(color, exposure)),
                               rtol=0, atol=tolerance)
    assert 0 < display.brightness[peak] < 1
    return trace


def select(tree, grade):
    tree.nodes.active = grade
    for node in tree.nodes:
        node.select = node == grade


def keyframes(tree):
    animation = tree.animation_data
    if animation is None or animation.action is None:
        return {}
    return {
        curve.data_path: tuple((point.co.x, point.co.y) for point in curve.keyframe_points)
        for layer in animation.action.layers for strip in layer.strips
        if (bag := strip.channelbag(animation.action_slot)) is not None
        for curve in bag.fcurves
    }


class ScopePointer:
    def __init__(self, nodes, ui, clock):
        self.nodes, self.ui, self.clock = nodes, ui, clock
        self.input = GestureInput(nodes, clock)
        self.window = None
        self.trace = deque(maxlen=64)
        self._started = self.clock.now()
        interaction_cls = ui.Interaction
        press_plot = interaction_cls._press_plot
        cancel_drag = interaction_cls._cancel_drag
        self._originals = [
            (interaction_cls, "_press_plot", press_plot),
            (interaction_cls, "_cancel_drag", cancel_drag),
        ]

        def trace_press_plot(interaction, window, event):
            result = press_plot(interaction, window, event)
            if window == self.window:
                key = ui.editor.key(window, self.area)
                tree = getattr(self.area.spaces.active, "edit_tree", None)
                active = None if tree is None else tree.nodes.active
                region = next(iter(ui.editor.view_regions(self.area)), None)
                preferences = ui._editors.get(key)
                box = None
                if not result and preferences is not None and region is not None:
                    box = ui.editor.layout(self.area, region, preferences)
                drag = interaction.drags.get(key[0])
                self._record(
                    "hit_test", hit=result, xy=(event.mouse_x, event.mouse_y),
                    enabled=preferences is not None,
                    stage=None if preferences is None else preferences.stage,
                    fixture_active_node=None if active is None else active.name,
                    fixture_active_node_selected=None if active is None else active.select,
                    local_xy=(event.mouse_x - region.x, event.mouse_y - region.y)
                    if region is not None else None,
                    region=None if region is None else (region.x, region.y, region.width, region.height),
                    gizmo_rect=None if box is None else box["rect"],
                    control=None if drag is None else drag.mode,
                    hit_area=None if drag is None else drag.key[1],
                )
            return result

        def trace_cancel_drag(interaction, window_key, *, before_frame_change=False):
            if self.window is not None and window_key == self.window.as_pointer():
                drag = interaction.drags.get(window_key)
                if drag is not None:
                    self._record("cancel_drag", control=drag.mode, token=drag.token,
                                 before_frame_change=before_frame_change)
            return cancel_drag(interaction, window_key, before_frame_change=before_frame_change)

        interaction_cls._press_plot = trace_press_plot
        interaction_cls._cancel_drag = trace_cancel_drag

    def bind(self, window, area, region):
        self.window, self.area, self.region = window, area, region

    def close(self):
        self.window = None
        for owner, name, original in self._originals:
            setattr(owner, name, original)
        self._originals.clear()

    def diagnostics(self):
        return {
            "input": self.input.diagnostics(self.window),
            "events": list(self.trace),
        }

    def _record(self, step, **details):
        self.trace.append({"step": step, "seconds": self.clock.now() - self._started, **details})

    def event(self, kind, value, delta=(0, 0)):
        x, y, side = self.plot_rect()
        self.event_at(kind, value, (x + side / 2 + delta[0], y + side / 2 + delta[1]))

    def event_at(self, kind, value, point):
        x = self.region.x + round(point[0])
        y = self.region.y + round(point[1])
        self._record("dispatch", type=kind, value=value, xy=(x, y), local_xy=point)
        result = self.input.send(self.window, self.area, self.region, kind, value, x, y)
        self._record("router", result=sorted(result))
        return result

    def reset_drag_at(self, point):
        for value in ("PRESS", "RELEASE"):
            result = self.event_at("R", value, point)
            assert "RUNNING_MODAL" in result, ("Gizmo did not consume R", value, result)

    def box(self):
        editor = self.ui.editor
        preferences = self.ui._editors[editor.key(self.window, self.area)]
        box = editor.layout(self.area, self.region, preferences)
        assert box is not None
        return box

    def plot_rect(self):
        return tuple(map(round, self.box()["scope"][:3]))

    def control_point(self, control, node, *, side=1):
        box = self.box()
        geometry = self.ui.editor.geometry
        if control in ("R", "C", "B", "Y"):
            linear = self.settings(node).linear
            return geometry.handle_positions(box["scope"], linear, box["scale"])[control]
        if control.startswith("balance_"):
            linear = self.settings(node).linear
            positions = geometry.handle_positions(box["scope"], linear, box["scale"])
            rails = geometry.balance_rails(box["scope"], positions, box["scale"])
            x, y, width, height = rails[control.removeprefix("balance_")]
            return x + width / 2, y + height / 2
        if control.startswith("resize_"):
            x, y, width, height = box["resize_grips"][control.removeprefix("resize_")]
            return x + width / 2, y + height / 2
        if control in self.nodes.OUTPUT_LIMITS:
            output = self.ui.display.output_geometry
            space, settings, _ = self.nodes._scope_output_settings(node)
            if control == "roll_off":
                x, y, width, height = box["roll_off"]
                return x + width * output.roll_off_position(settings.roll_off), y + height / 2
            guides = output.guides(box["output"], space, settings, box["scale"])
            return next(tick.center for guide in guides for tick in (guide.threshold, guide.limit)
                        if tick.field == control)
        if control == "curve":
            settings = self.settings(node).tone
            tone = geometry.tone_model(settings)
            return geometry.curve_point(
                box["curve"], tone.source[-1], tone.target[-1],
                geometry.tone_peak_j(settings),
            )
        if control == "saturation_pivot":
            settings = self.settings(node).appearance
            return geometry.saturation_pivot_point(
                box["appearance"], settings.saturation_pivot,
            )
        if control == "tone_crossover":
            settings = self.settings(node)
            point, _pinned = geometry.tone_crossover_point(
                box["appearance"], geometry.tone_peak_j(settings.tone), settings.appearance.tone_crossover,
            )
            return point
        if control == "tone_crossover_width":
            return geometry.tone_crossover_width_point(
                box["appearance"], self.settings(node).appearance.tone_crossover_width,
                box["scale"],
            )
        if control.startswith("warp_tone_"):
            index = int(control.rsplit("_", 1)[1])
            x, y, width, height = box["warp_tones"][index]
            return x + width / 2, y + height / 2
        if control in {"warp_radial", "warp_perpendicular", "warp_center"}:
            settings = self.settings(node)
            key = self.ui.editor.key(self.window, self.area)
            preferences = self.ui._editors[key]
            tone_index = None if preferences.warp_tone == 4 else preferences.warp_tone
            view = self.ui.display.warp_geometry.web(
                settings.warp, settings.adaptance, settings.tone,
                tone_index,
            )
            index = (preferences.warp_anchor if preferences.warp_anchor is not None else 0)
            if control == "warp_center":
                assert tone_index is not None, "All view must not expose an editable Adaptance center"
                point = view.centers[tone_index]
            elif control == "warp_perpendicular":
                point = view.perpendicular_segments[index, (side + 1) // 2]
            else:
                point = view.corners[index]
            x, y, width, height = box["scope"]
            return (x + (point[0] + 1.) * width / 2., y + (point[1] + 1.) * height / 2.)
        if control in geometry.DISTRIBUTION_DRAG_FIELDS:
            return self.appearance_gain_point(control, node, box)
        x, y, width, height = box[control]
        return x + width / 2, y + height / 2

    def appearance_gain_point(self, control, node, box=None):
        """Choose an interior point in one appearance gain's active region."""
        box = self.box() if box is None else box
        geometry = self.ui.editor.geometry
        rect = box["appearance"]
        settings = self.settings(node)
        tone, appearance = settings.tone, settings.appearance
        scale = box["scale"]
        x, y, width, height = rect
        saturation_x = geometry.saturation_pivot_guide_x(rect, appearance)
        (_tone_x, tone_y), _pinned = geometry.tone_crossover_point(
            rect, geometry.tone_peak_j(tone), appearance.tone_crossover,
        )
        inset = 2.5 * scale
        guide_clearance = 6. * scale

        if control in {"linear_spreads", "saturation_contrast"}:
            if control == "linear_spreads":
                x0, x1 = x + inset, saturation_x - guide_clearance
            else:
                x0, x1 = saturation_x + guide_clearance, x + width - inset
            y_options = (y + height * .25, y + height * .75)
            point = ((x0 + x1) * .5,
                     max(y_options, key=lambda candidate: abs(candidate - tone_y)))
        else:
            left_segment = (x + inset, saturation_x - guide_clearance)
            right_segment = (saturation_x + guide_clearance, x + width - inset)
            x0, x1 = max((left_segment, right_segment), key=lambda segment: segment[1] - segment[0])
            point_x = (x0 + x1) * .5
            strip = geometry.appearance_gain_strips(rect, tone_y, scale)[control]
            point = (point_x, strip[1] + strip[3] * .5)

        active = geometry.appearance_control_at(rect, appearance, geometry.tone_peak_j(tone), point, scale)
        assert active == control, (control, point, active, rect, saturation_x, tone_y)
        return point

    def hover_appearance_control(self, control, node):
        point = self.control_point(control, node)
        result = yield from self.move_to(point)
        assert "RUNNING_MODAL" in result, (
            "Gizmo did not own its hovered appearance control", control, result,
        )
        key = self.ui.editor.key(self.window, self.area)
        box = self.box()
        active = self.ui._interaction.active_appearance_control(
            key, box, self.settings(node).tone, self.settings(node).appearance,
        )
        assert active == control, (control, active)
        window_key = self.window.as_pointer()
        assert self.ui._interaction.hover_cursors[window_key][1] == "SCROLL_X"
        return point

    def move_to(self, point):
        deadline = self.clock.now() + 5
        while not self.input.ready(self.window):
            assert self.clock.now() < deadline, (
                "The window gesture router operator did not become active",
                self.input.diagnostics(self.window),
            )
            yield .05
        return self.event_at("MOUSEMOVE", "NOTHING", point)

    def press_at(self, point, control=None, node=None):
        window_key = self.window.as_pointer()
        self._record("prepare_press", control=control, node=None if node is None else node.name,
                     window=window_key, area=self.area.as_pointer(), local_xy=point)
        yield from self.move_to(point)
        result = self.event_at("LEFTMOUSE", "PRESS", point)
        drag = self.ui._interaction.drags.get(window_key)
        assert drag is not None and "RUNNING_MODAL" in result, (
            "Gizmo press did not create a drag", control, point, result,
        )
        if control is not None:
            assert drag.mode == control, ("Gizmo pressed a different control", control, drag.mode)

    def click_control(self, control, node):
        point = self.control_point(control, node)
        yield from self.press_at(point, control, node)
        self.event_at("LEFTMOUSE", "RELEASE", point)
        yield .05

    def hover_control(self, control, node, *, cursor="SCROLL_XY"):
        point = self.control_point(control, node)
        result = yield from self.move_to(point)
        assert "RUNNING_MODAL" in result, (
            "Gizmo did not own its hovered handle", control, result,
        )
        window_key = self.window.as_pointer()
        assert self.ui._interaction.hover_cursors[window_key][1] == cursor
        box = self.box()
        outside = (box["rect"][0] - 15, box["rect"][1] + box["rect"][3] / 2)
        self.event_at("MOUSEMOVE", "NOTHING", outside)
        assert window_key not in self.ui._interaction.hover_cursors

    def resize_control(self, control, node, delta):
        key = self.ui.editor.key(self.window, self.area)
        preferences = self.ui._editors[key]
        initial = preferences.sizes.get(preferences.stage)
        point = self.control_point(control, node)
        yield from self.press_at(point, control, node)
        self.event_at("MOUSEMOVE", "NOTHING",
                      tuple(value + change for value, change in zip(point, delta)))
        deadline = self.clock.now() + 5
        while preferences.sizes.get(preferences.stage) == initial:
            assert self.clock.now() < deadline, ("Gizmo resize did not change size", control)
            yield .05
        self.event_at("LEFTMOUSE", "RELEASE",
                      tuple(value + change for value, change in zip(point, delta)))
        yield .05
        return preferences.sizes[preferences.stage]

    def drag_control(self, control, node, delta, *, cancel=False):
        start = self.control_point(control, node)
        end = tuple(value + change for value, change in zip(start, delta))
        snapshot = self.nodes._output_settings if control in self.nodes.OUTPUT_LIMITS else self.settings
        before = snapshot(node)
        window_key = self.window.as_pointer()
        yield from self.press_at(start, control, node)
        self.event_at("MOUSEMOVE", "NOTHING", end)
        deadline = self.clock.now() + 5
        while self.nodes._gesture_token(window_key) is None:
            assert self.clock.now() < deadline, ("Gizmo control did not begin", control)
            yield .05
        after = snapshot(node)
        assert before != after, ("Gizmo control did not edit settings", control)
        if cancel:
            self.event_at("ESC", "PRESS", end)
            self.event_at("ESC", "RELEASE", end)
        self.event_at("LEFTMOUSE", "RELEASE", end)
        yield .05
        while self.nodes._gesture_token(window_key) is not None:
            assert self.clock.now() < deadline, ("Gizmo control did not finish", control)
            yield .05
        assert snapshot(node) == (before if cancel else after), control
        return after

    def settings(self, node):
        grade = getattr(node, "pg_grade", None)
        owner = grade if grade is not None else node
        return self.nodes._raw_grade_settings(owner, self.nodes._working_space())

    def peak(self):
        with bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
            scope = self.ui.display_state(bpy.context)
        if scope is None or scope.status != "current" or scope.brightness is None:
            return None
        pixels = scope.brightness
        if not np.any(pixels > 0):
            return None
        cr, cb = np.unravel_index(np.argmax(pixels), pixels.shape)
        return int(cb), int(cr)

    def press(self):
        x, y, side = self.plot_rect()
        yield from self.press_at((x + side / 2, y + side / 2))

    def inert_drag(self, delta=(0, 0)):
        yield from self.press()
        if delta != (0, 0):
            self.event("MOUSEMOVE", "NOTHING", delta)
            yield .05
        self.event("LEFTMOUSE", "RELEASE", delta)
        yield .05

    def drag(self, node, delta, *, cancel=None):
        before = self.settings(node)
        start = self.peak()
        assert start is not None
        yield from self.press()
        drag = self.ui._interaction.drags.get(self.window.as_pointer())
        assert drag is not None and drag.mode == "scope", (
            "Vectorscope source-white drag was unavailable", drag,
        )
        self.event("MOUSEMOVE", "NOTHING", delta)
        deadline = self.clock.now() + 20.0
        while True:
            peak = self.peak()
            if (peak is not None and all(
                    d == 0 or (end - initial) * d > 0
                    for initial, end, d in zip(start, peak, delta))):
                break
            assert self.clock.now() < deadline, (node.name, "trace direction", start, peak,
                                                  delta, before.linear,
                                                  self.settings(node).linear)
            yield .05
        assert self.nodes._gesture_token(self.window.as_pointer()) is not None, (
            "A vectorscope pointer drag did not activate the native Grade gesture"
        )
        edited = self.settings(node)
        assert edited.linear.source_xy != before.linear.source_xy
        assert edited == replace(before, linear=replace(
            before.linear, source_xy=edited.linear.source_xy)), "Drag edited unrelated Grade fields"
        if callable(cancel):
            cancel()
            yield .1
        elif cancel is not None:
            self.event(cancel, "PRESS", delta)
            self.event(cancel, "RELEASE", delta)
        self.event("LEFTMOUSE", "RELEASE", delta)
        deadline = self.clock.now() + 5
        yield .05
        while self.nodes._gesture_token(self.window.as_pointer()) is not None:
            assert self.clock.now() < deadline, "Vectorscope did not finish its gesture"
            yield .05
        expected = edited if cancel is None else before
        assert self.settings(node) == expected, (cancel, expected, self.settings(node))
        return edited.linear.source_xy
