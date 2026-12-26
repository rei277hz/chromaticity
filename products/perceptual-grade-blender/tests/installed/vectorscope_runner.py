"""Drive direct and evaluated compositor Color inputs through Blender's GUI."""

from contextlib import contextmanager
from dataclasses import replace
import addon_utils
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

import bpy
import numpy as np


repository, report_path = sys.argv[sys.argv.index("--") + 1:]
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.extensions.repos.new(
    name="Perceptual Grade vectorscope test", module="pg_vectorscope",
    custom_directory=repository,
)
extension = importlib.import_module("bl_ext.pg_vectorscope.perceptual_grade")
nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
vectorscope = importlib.import_module(extension.__name__ + ".features.vectorscope.analysis")
tone_scope = importlib.import_module(extension.__name__ + ".features.vectorscope.tone_scope")
appearance_scope = importlib.import_module(extension.__name__ + ".features.vectorscope.appearance_scope")
vectorscope_ui = importlib.import_module(extension.__name__ + ".features.vectorscope.ui")
drag_checks = runpy.run_path(str(Path(__file__).with_name("vectorscope_drag_checks.py")))
expected_grade = drag_checks["ExpectedGrade"](extension)
clock = drag_checks["FixtureClock"](bpy.context.window_manager)
pointer = drag_checks["ScopePointer"](nodes, vectorscope_ui, clock)
errors = []
assert addon_utils.enable(
    extension.__name__, default_set=False, handle_error=errors.append
) is extension, errors
assert not errors and not bpy.app.background, errors
bpy.context.preferences.edit.use_global_undo = True
# A saved preferences file suppresses the first-run Quick Setup popup.
bpy.ops.wm.save_userpref()
select = drag_checks["select"]
keyframes = drag_checks["keyframes"]
complete_tone_histogram = drag_checks["complete_tone_histogram"]
encoded_rgb = drag_checks["encoded_rgb"]
scope_tint = drag_checks["scope_tint"]
chroma_bin = drag_checks["chroma_bin"]
complete_trace = drag_checks["complete_trace"]
assert_solid_trace = drag_checks["assert_solid_trace"]

WIDTH, HEIGHT = 96, 64
TREE_NAME = "Vectorscope compositor fixture"
NODE_NAME = "Vectorscope Grade"
report = {"passed": False, "playback_frames": []}
scene = bpy.context.scene
scene.render.resolution_x = WIDTH
scene.render.resolution_y = HEIGHT
scene.render.resolution_percentage = 100
scene.render.use_compositing = True
scene.render.compositor_device = "CPU"
scene.render.compositor_precision = "FULL"
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"
engine_ids = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
eevee = next((name for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
              if name in engine_ids), None)
assert eevee is not None, ("EEVEE is unavailable", sorted(engine_ids))
scene.render.engine = eevee
scene.frame_start = 1
scene.frame_end = 120
scene.render.fps = 24


RED = (0.8, 0.04, 0.02, 1.0)
GREEN = (0.02, 0.7, 0.05, 1.0)
BLUE = (0.03, 0.08, 0.9, 1.0)


def paint(color):
    pixels = np.tile(np.asarray(color, dtype=np.float32), WIDTH * HEIGHT)
    image.pixels.foreach_set(pixels)
    image.update()
    image.update_tag()


def final_pixel(color):
    current_tree = bpy.data.node_groups[TREE_NAME]
    return expected_grade.pixel(pointer.settings(current_tree.nodes.active), color)


def scope_bin(color):
    return chroma_bin(encoded_rgb(final_pixel(color)))


def paint_grid():
    colors = np.asarray((RED, GREEN, BLUE, RED, GREEN, BLUE, RED, BLUE),
                        dtype=np.float32)
    rows = np.arange(HEIGHT)[:, None]
    columns = np.arange(WIDTH)[None, :]
    indices = ((columns // 12) + (rows // 8) * 2) % len(colors)
    image.pixels.foreach_set(np.ascontiguousarray(colors[indices].reshape(-1)))
    image.update()
    image.update_tag()


def peak_matches(brightness, color):
    if brightness is None or brightness.shape != (144, 144) or not np.any(brightness > 0):
        return False
    peak = np.unravel_index(np.argmax(brightness), brightness.shape)
    expected = scope_bin(color)
    return max(abs(actual - target) for actual, target in zip(peak, expected)) <= 1


image = bpy.data.images.new(
    "Vectorscope source", width=WIDTH, height=HEIGHT, alpha=True, float_buffer=True,
)
image.colorspace_settings.name = "Non-Color"
image.alpha_mode = "CHANNEL_PACKED"
paint(RED)

runtime = vectorscope_ui._runtime
create_job = runtime.create_job


def track_helper_job(inputs, **kwargs):
    field = ("appearance_jobs" if inputs["route"].get("scope_capture") == "appearance"
             else "helper_jobs")
    report[field] = report.get(field, 0) + 1
    return create_job(inputs, **kwargs)


runtime.create_job = track_helper_job

tree = bpy.data.node_groups.new(TREE_NAME, nodes.COMPOSITOR_TREE)
tree.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
scene.compositing_node_group = tree
source = tree.nodes.new("CompositorNodeImage")
source.image = image
grade = nodes.create_per_node_node(tree)
grade.name = NODE_NAME
output = tree.nodes.new("NodeGroupOutput")
tree.links.new(source.outputs["Image"], grade.inputs["Color"])
tree.links.new(grade.outputs["Color"], output.inputs["Color"])
tree.nodes.active = grade
for node in tree.nodes:
    node.select = node == grade

camera_data = bpy.data.cameras.new("Vectorscope fixture camera")
camera_data.type = "ORTHO"
camera_data.ortho_scale = 4.0
camera = bpy.data.objects.new("Vectorscope fixture camera", camera_data)
scene.collection.objects.link(camera)
camera.location = (0.0, 0.0, 5.0)
scene.camera = camera

window = bpy.context.window
area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
area.type = "NODE_EDITOR"
area.ui_type = "CompositorNodeTree"
space = area.spaces.active
space.pin = True
space.node_tree = tree
space.show_region_ui = True
region = next(item for item in area.regions if item.type == "WINDOW")
pointer.bind(window, area, region)
draw_tone = vectorscope_ui.display._draw_tone


def track_tone_draw(box, state, key, linear, tone, appearance, selected, active_control,
                    tone_pointer=None, follow_sample=None):
    draw_tone(box, state, key, linear, tone, appearance, selected, active_control,
              tone_pointer=tone_pointer, follow_sample=follow_sample)
    if state is not None and state.status == "current" and state.tone_histogram is not None:
        report["tone_gizmo_drawn"] = True


vectorscope_ui.display._draw_tone = track_tone_draw

# Observe completed draws, including the actual density texture passed to Blender.
warp_draws = {}
output_draws = []
draw_trace = vectorscope_ui.display._draw_trace


def track_scope_trace(rect, trace, key, **kwargs):
    draw_trace(rect, trace, key, **kwargs)
    if isinstance(key, tuple) and key[-1] == "warp":
        selection = vectorscope_ui._editors[key[0]].warp_tone
        warp_draws[selection] = trace
    elif key == (vectorscope_ui.editor.key(window, area), "output"):
        output_draws[:] = [trace]


vectorscope_ui.display._draw_trace = track_scope_trace


def checkpoint(step):
    report["step"] = step
    path = Path(report_path)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2))
    pending.replace(path)


def state():
    with bpy.context.temp_override(window=window, area=area, region=region):
        return vectorscope_ui.display_state(bpy.context)


def wait_for(predicate, step, timeout=90.0):
    checkpoint(step)
    deadline = clock.now() + timeout
    next_report = clock.now()
    while not predicate():
        value = state()
        now = clock.now()
        if now >= next_report:
            report["scope_status"] = None if value is None else value.status
            report["scope_error"] = None if value is None else value.error
            report["appearance_status"] = None if value is None else value.appearance_status
            report["appearance_error"] = None if value is None else value.appearance_error
            report["scope_bins"] = (
                None if value is None or value.brightness is None
                else int(np.count_nonzero(value.brightness))
            )
            if value is not None and value.brightness is not None:
                brightness = np.asarray(value.brightness)
                locations = np.argwhere(brightness > 0.0)
                report["scope_points"] = [
                    [int(y), int(x), float(brightness[y, x])]
                    for y, x in locations[:8]
                ]
            checkpoint(step)
            next_report = now + 2.0
        if value is not None:
            assert value.status not in {"error", "unavailable"}, (step, value.error)
        assert now < deadline, (step, value)
        yield 0.05


def appearance_current(previous=None):
    value = state()
    if value is None:
        return False
    assert value.appearance_status != "error", value.appearance_error
    return (value.appearance_status == "current" and value.appearance is not None
            and value.appearance.rgba[..., 3].any()
            and (previous is None or not np.array_equal(value.appearance.rgba, previous)))


def snapshot():
    value = state()
    assert value is not None, "The selected Grade has no vectorscope display state"
    trace = complete_trace(value)
    assert value.status != "error", value.error
    return value, trace[..., 3].copy()


def current(color):
    value = state()
    return (value is not None and value.status == "current"
            and peak_matches(value.brightness, color))


def changed(previous):
    value = state()
    return (value is not None and value.status == "current"
            and not np.array_equal(value.brightness, previous))


def image_frame(scene_value):
    if scene_value == scene:
        paint(GREEN if scene_value.frame_current % 2 else BLUE)


def playback(play):
    with bpy.context.temp_override(window=window, area=area, region=region):
        if play:
            bpy.ops.screen.animation_play()
        else:
            bpy.ops.screen.animation_cancel(restore_frame=False)


def cleanup():
    if window.screen is not None and window.screen.is_animation_playing:
        playback(False)
    if image_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(image_frame)


def exercise_mixed_trace(previous):
    # Add the same code value to every channel for the second color so both
    # colors contribute to the same chroma bin with unequal alpha.
    code = np.array(((0.43, 0.18, 0.27), (0.63, 0.38, 0.47)))
    linear = ((code + 0.099) / 1.099) ** (1 / 0.45)
    pixels = np.array(((*linear[0], 1.0), (*linear[1], 0.25), (*GREEN[:3], 0.0)),
                      dtype=np.float32)
    image.pixels.foreach_set(np.tile(pixels.reshape(-1), WIDTH * HEIGHT // len(pixels)))
    image.update()
    image.update_tag()
    yield from wait_for(lambda: changed(previous), "Mixed RGBA input did not refresh the scope")
    trace = complete_trace(state())
    active = trace[..., 3] > 0
    processed = expected_grade.analyze(pointer.settings(grade), pixels[None])[0]
    expected = vectorscope.analyze(processed, np.eye(3), pointer.settings(grade).space)
    assert np.count_nonzero(active) > 1, "Mixed trace is missing its Gaussian density"
    np.testing.assert_allclose(trace, expected, rtol=0, atol=1e-5)
    report["mixed_trace_rgb"] = True


@contextmanager
def offscreen_plot(width, height):
    import gpu
    from mathutils import Matrix

    saved_blend = gpu.state.blend_get()
    saved_depth = gpu.state.depth_test_get()
    saved_viewport = gpu.state.viewport_get()
    saved_scissor = gpu.state.scissor_get()
    key = object()
    offscreen = gpu.types.GPUOffScreen(width, height, format="RGBA32F")
    try:
        with offscreen.bind(), gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(Matrix.Identity(4))
            gpu.state.viewport_set(0, 0, width, height)
            gpu.state.scissor_set(0, 0, width, height)
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("ALPHA")
            yield offscreen, gpu.state.active_framebuffer_get(), key
    finally:
        gpu.state.blend_set(saved_blend)
        gpu.state.depth_test_set(saved_depth)
        gpu.state.viewport_set(*saved_viewport)
        gpu.state.scissor_set(*saved_scissor)
        vectorscope_ui.display.release(key)
        offscreen.free()


def check_additive_trace_pixels():
    import gpu

    background = 0.023
    mass = np.array([[0.0, 1.0, 1.0, 1.0, 997.0]])
    measured_rgb = np.array([[0.0, 0.0, 0.0],
                             [0.3, 0.12, 0.06],
                             [0.6, 0.24, 0.12],
                             [0.0, 0.0, 0.0],
                             [0.95, 0.95, 0.95]])
    trace = vectorscope.trace_rgba(mass, mass[..., None] * measured_rgb)
    original = trace.copy()
    assert not trace.flags.writeable
    width, height = 40, 8
    with offscreen_plot(width, height) as (_, framebuffer, key):
        framebuffer.clear(color=(background, background, background, 1.0))
        vectorscope_ui.display._draw_trace((-1, -1, 2, 2), trace, key)
        assert gpu.state.blend_get() == "ALPHA"
        pixels = np.asarray(framebuffer.read_color(0, 0, width, height, 4, 0, "FLOAT"))
        actual = pixels.reshape(height, width, 4)[height // 2, (4, 12, 20, 28, 36), :3]

    log_density = np.log1p(65535 * mass[0] / mass.sum()) / np.log(65536)
    density = (1.0 - np.exp(-log_density)) / (1.0 - np.exp(-1.0))
    tint = np.array([scope_tint(color) for color in measured_rgb])
    expected = background + tint * density[:, None]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-4)
    previous = background + tint * log_density[:, None]
    assert np.all(actual[1:3] > previous[1:3] + 5e-4)
    np.testing.assert_allclose(actual[1], actual[2], rtol=0, atol=5e-4)
    np.testing.assert_array_equal(trace, original)
    report["additive_trace_pixels"] = True


def exercise_warp_controls():
    before = pointer.settings(grade)
    yield from pointer.click_control("warp_tab", grade)
    preferences = vectorscope_ui._editors[vectorscope_ui.editor.key(window, area)]
    assert preferences.stage == "WARP" and preferences.warp_tone == 5
    original_position = preferences.position
    preferences.position = (88., 64.)
    box = pointer.box()
    assert box["rect"][:2] != (24., 24.)
    report["warp_page_switch"] = True
    for selection in range(6):
        yield from pointer.click_control(f"warp_tone_{selection}", grade)
        assert preferences.warp_tone == selection
        yield from wait_for(
            lambda: (view := state()) is not None and view.status == "current"
            and view.warp is not None and warp_draws.get(selection) is view.warp[selection],
            f"Warp filter {selection} did not draw its current density",
        )
    # The fixture contains one solid color. Only its band and All carry density.
    assert sum(bool(np.any(warp_draws[i][..., 3])) for i in range(5)) == 1
    assert np.any(warp_draws[5][..., 3])
    assert pointer.settings(grade) == before
    report["warp_tone_filters"] = True

    control = "warp_neutral_protection"
    was_set = grade.is_property_set(control)
    selected_anchor = preferences.warp_anchor
    assert before.warp.neutral_protection == .25
    yield from pointer.hover_control(control, grade, cursor="SCROLL_X")
    start = pointer.control_point(control, grade)
    yield from pointer.press_at(start, control, grade)
    rail_width = box[control][2]
    end = (start[0] + rail_width, start[1])
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert grade.warp_neutral_protection == 1.
    assert pointer.settings(grade) == replace(before, warp=replace(before.warp, neutral_protection=1.))
    pointer.reset_drag_at(end)
    assert pointer.settings(grade) == before
    pointer.event_at("MOUSEMOVE", "NOTHING", start)
    assert pointer.settings(grade).warp.neutral_protection == .05
    pointer.event_at("ESC", "PRESS", start)
    pointer.event_at("ESC", "RELEASE", start)
    pointer.event_at("LEFTMOUSE", "RELEASE", start)
    assert pointer.settings(grade) == before and grade.is_property_set(control) == was_set

    yield from pointer.click_control("warp_tone_1", grade)
    adjusted = yield from pointer.drag_control(control, grade, (15, 0), cancel=True)
    assert adjusted.warp.neutral_protection > before.warp.neutral_protection
    assert adjusted == replace(before, warp=replace(
        before.warp, neutral_protection=adjusted.warp.neutral_protection,
    ))
    assert preferences.warp_anchor == selected_anchor
    report["warp_neutral_protection"] = True

    _, _, width, height = pointer.box()["scope"]
    dx, dy = 15, 11
    adjusted = yield from pointer.drag_control("warp_center", grade, (dx, dy), cancel=True)
    ja = vectorscope_ui.display.warp_geometry.TONING_J[1]
    center = appearance_scope.saturation_coordinates(ja, adjusted.toning.targets[1])
    np.testing.assert_allclose(center, (2. * dx / width, 2. * dy / height), atol=1e-6)
    targets = list(before.toning.targets)
    targets[1] = adjusted.toning.targets[1]
    assert adjusted == replace(before, toning=replace(before.toning, targets=targets))
    assert pointer.settings(grade) == before
    report["warp_center_drag_offset_cancel"] = True

    center = pointer.control_point("warp_radial", grade)
    dx, dy = 11, -9
    adjusted = yield from pointer.drag_control("warp_radial", grade, (dx, dy), cancel=True)
    assert preferences.warp_anchor == 0
    assert adjusted.warp.radial_density[0] != before.warp.radial_density[0]
    assert adjusted.warp.radial_hue_offset[0] != before.warp.radial_hue_offset[0]
    assert adjusted == replace(before, warp=adjusted.warp)
    corner = vectorscope_ui.display.warp_geometry.radial_point(adjusted.warp, 0)
    x, y = pointer.box()["scope"][:2]
    np.testing.assert_allclose(
        (x + (1. + corner[0]) * width / 2., y + (1. + corner[1]) * height / 2.),
        (center[0] + dx, center[1] + dy), atol=1e-4,
    )
    assert pointer.settings(grade) == before
    report["warp_radial_drag_offset_cancel"] = True

    control = "warp_midpoint"
    delta = np.array((4, -3))
    for side in (-1, 1):
        diamond = np.array(pointer.control_point(control, grade))
        # Start slightly off-center to verify that the handle keeps the grab offset.
        start = tuple(diamond + (1, 1))
        yield from pointer.press_at(start, control, grade)
        end = tuple(start + side * delta)
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        moved = pointer.settings(grade).warp
        assert moved.midpoint_density[0] != before.warp.midpoint_density[0]
        assert moved.midpoint_hue[0] != before.warp.midpoint_hue[0]
        assert moved.radial_density == before.warp.radial_density
        assert moved.radial_hue_offset == before.warp.radial_hue_offset
        np.testing.assert_allclose(pointer.control_point(control, grade),
                                   diamond + side * delta, atol=1e-4)
        pointer.reset_drag_at(end)
        assert pointer.settings(grade) == before
        continued = tuple(end - side * delta)
        pointer.event_at("MOUSEMOVE", "NOTHING", continued)
        np.testing.assert_allclose(pointer.control_point(control, grade),
                                   diamond - side * delta, atol=1e-4)
        pointer.event_at("ESC", "PRESS", continued)
        pointer.event_at("ESC", "RELEASE", continued)
        pointer.event_at("LEFTMOUSE", "RELEASE", continued)
        assert pointer.settings(grade) == before
    report["warp_midpoint_drag_reset_cancel"] = True
    preferences.position = original_position


def saturation_handle_positions(box, stops):
    """Apply Saturation at neutral contrast, then offset both caps from their samples."""
    x, _, width, _ = box["appearance"]
    q = np.array((.25, .5, .75))
    scaled = 2.**stops * q
    positions = scaled / np.sqrt(1. - q*q + scaled*scaled)
    return x + width * positions + box["scale"] * np.array((-9., 0., 9.))


def check_tone_handles(rgb, box, tone, appearance, active):
    display = vectorscope_ui.display
    geometry = display.tone_geometry

    def colored(patch, highlighted):
        color = display._PALETTE["orange" if highlighted else "ivory"][:3]
        return np.max(np.abs(patch - color), axis=-1) < .1

    # Black Level has a dark center, a bright rim and two separate arrows.
    x, y = map(round, geometry.black_point(box["curve"], tone.merged_black_level))
    assert rgb[y - 3:y + 3, x - 3:x + 3].max() < .2
    for dx, dy in ((0, -6), (0, 6), (-11, 0), (11, 0)):
        patch = rgb[y + dy - 2:y + dy + 2, x + dx - 2:x + dx + 2]
        assert colored(patch, active == "merged_black_level").any(), (active, dx, dy)

    # Both cap faces and the span stay visible when only one end is active.
    _, ay, _, ah = box["appearance"]
    controls = display.distribution_geometry
    points = controls.contrast_handles(box["appearance"], appearance, box["scale"])
    if appearance.saturation_contrast == 1.:
        expected = saturation_handle_positions(box, appearance.saturation_stops)
        np.testing.assert_allclose([point[0] for point in points], expected)
    left, pivot, right = (round(point[0]) for point in points)
    y = round(ay + ah + 15)
    for x, leader in ((left, left + 6), (right, right - 6)):
        face = rgb[y - 4:y + 4, x - 3:x + 3]
        assert colored(face, active in controls.CONTRAST_HANDLES).sum() >= 36, (active, x)
        assert rgb[y - 11:y - 9, leader - 2:leader + 2].max() > .4, (active, leader)
    diamond = rgb[y - 1:y + 1, pivot - 1:pivot + 1]
    assert np.min(np.max(np.abs(diamond - display._PALETTE["muted"][:3]), axis=-1)) < .1
    for cap in (left, right):
        if abs(cap - pivot) > 16:
            x = (cap + pivot) // 2
            assert rgb[y - 2:y + 2, x - 1:x + 1].max() > .3, (active, x)


def follow_row(rect, tone, lightness):
    return round(rect[1] + rect[3] * appearance_scope.lightness_position(lightness, tone_scope.peak_j(tone)))


def check_follow_pixels(surface, framebuffer, key, box, settings):
    """Verify that both bends and the two hover-only contours reach the framebuffer."""
    display = vectorscope_ui.display
    geometry = display.distribution_geometry
    rect = box["appearance"]
    tone = replace(settings.tone, input_ev=(0., 1.5, 2.), color_follows_contrast=.75)
    appearance = replace(settings.appearance, saturation_stops=.25, saturation_knee=.95)
    curves = geometry.follow_contours(rect, tone, appearance)
    marks = geometry.contrast_samples(rect, appearance)
    pivot = marks[1][0]
    middle = follow_row(rect, tone, 75.)
    center = curves[1]
    point = np.interp(middle, center[:, 1], center[:, 0]), middle
    hover = geometry.follow_hit(rect, tone, appearance, point, box["scale"])
    assert hover is not None

    def render(active, sample):
        framebuffer.clear(color=(0., 0., 0., 1.))
        display.draw(surface, box, None, key, "TONE", settings.linear, tone, appearance, 1, active,
                     follow_sample=sample)
        pixels = framebuffer.read_color(0, 0, surface.width, surface.height, 4, 0, "FLOAT")
        return np.asarray(pixels).reshape(surface.height, surface.width, 4)[..., :3].copy()

    idle = render(None, None)
    active = render("color_follows_contrast", hover)
    # At this bend the three zero positions sit clear of all the moving lines.
    for mark, _ in marks:
        x = round(mark)
        patch = (active - idle)[middle - 12:middle + 12, x - 2:x + 2]
        lit = patch.max(axis=(1, 2)) > .05
        assert lit.any() and not lit.all(), ("Expected a dashed zero guide", x, lit)
        assert patch.max() < .5, ("Zero guide should remain translucent", x, patch.max())
    for dx in (-7, 7):
        x = round(point[0]) + dx
        grip = active[middle - 2:middle + 2, x - 2:x + 2]
        assert (grip[..., 0] - grip[..., 2]).max() > .4, ("Missing drag indicator", dx)
    for y, sign in ((middle, 1), (follow_row(rect, tone, 145.), -1)):
        for i, curve in enumerate(curves):
            x = round(np.interp(y, curve[:, 1], curve[:, 0]))
            before = idle[y - 3:y + 3, x - 3:x + 3]
            after = active[y - 3:y + 3, x - 3:x + 3]
            if i == 1:
                assert sign * (x - pivot) > 5, (x, y, pivot)
                assert before.max() > .3, ("Missing idle contour", x, y)
                assert (after[..., 0] - after[..., 2]).max() > .4, ("Missing active contour", x, y)
            else:
                assert (after - before).max() > .05, ("Missing side contour", i, x, y)
    report["follow_contour_pixels"] = True


def check_tone_pixels():
    """Check the idle key, active readouts, and handles even at high saturation."""
    import blf

    display = vectorscope_ui.display
    settings = pointer.settings(grade)
    for width, height in ((604, 412), (304, 256)):
        box = vectorscope_ui.editor.geometry.layout("TONE", width, height)
        with offscreen_plot(width, height) as (surface, framebuffer, key):
            if width == 604:
                check_follow_pixels(surface, framebuffer, key, box, settings)
            for active, tone, appearance in (
                    (None, settings.tone, settings.appearance),
                    ("contrast_left", settings.tone, settings.appearance),
                    ("contrast_right", settings.tone, replace(settings.appearance, saturation_stops=1.)),
                    ("contrast_left", settings.tone, replace(settings.appearance, saturation_stops=2.,
                                                              saturation_contrast=.1)),
                    ("compression", settings.tone, replace(settings.appearance, compression_slope=.5)),
                    ("color_follows_contrast", replace(settings.tone, input_ev=(0., 1.5, 2.),
                                                        color_follows_contrast=.5), settings.appearance),
                    ("merged_black_level", replace(settings.tone, merged_black_level=12.), settings.appearance)):
                framebuffer.clear(color=(0., 0., 0., 1.))
                display.draw(surface, box, None, key, "TONE", settings.linear, tone, appearance, 1, active)
                pixels = np.asarray(framebuffer.read_color(0, 0, width, height, 4, 0, "FLOAT"))
                rgb = pixels.reshape(height, width, 4)[..., :3]
                check_tone_handles(rgb, box, tone, appearance, active)
                x, y, w, h = map(round, box["tone_readout"])
                readout = rgb[y:y + h, x:x + w]
                if active is None:
                    assert all(part.max() > .55 for part in np.array_split(readout, 4, axis=1)), box["size"]
                    continue
                label = display._tone_readout(active, settings.linear, tone, appearance)
                blf.size(0, 10)
                assert blf.dimensions(0, label)[0] <= w, (box["size"], label)
                assert readout.max() > .55, box["size"]
    report["tone_panel_pixels"] = True


def check_output_pixels():
    import blf

    display = vectorscope_ui.display
    space, defaults, _ = nodes._scope_output_settings(grade)
    border = replace(defaults, cyan_threshold=1., magenta_threshold=1., yellow_threshold=1.)
    mixed = replace(defaults, cyan_threshold=0., magenta_threshold=.15, yellow_threshold=0., shared_limit=1.5)
    for width, height, settings, active in (
        (584, 524, defaults, None), (304, 256, defaults, None),
        (304, 256, border, None), (304, 256, border, "magenta_threshold"),
        (584, 524, mixed, None),
    ):
        box = vectorscope_ui.editor.geometry.layout("OUTPUT", width, height)
        if box["size"] == vectorscope_ui.editor.geometry.DEFAULT_OUTPUT_SIZE:
            blf.size(0, 10)
            wordmark = blf.dimensions(0, display.localization.tr("gizmo.wordmark"))[0]
            assert wordmark <= box["linear_tab"][0] - box["header"][0] - 16
        with offscreen_plot(width, height) as (surface, framebuffer, key):
            framebuffer.clear(color=(0., 0., 0., 1.))
            display.draw(surface, box, state(), key, "OUTPUT", None, None, None, None, active,
                         output=(space, settings, False))
            pixels = np.asarray(framebuffer.read_color(0, 0, width, height, 4, 0, "FLOAT"))
            rgb = pixels.reshape(height, width, 4)[..., :3].copy()

        def check_color(point, name):
            x, y = map(round, point)
            patch = rgb[y - 2:y + 3, x - 2:x + 3]
            color = display._PALETTE[name][:3]
            error = np.min(np.max(np.abs(patch - color), axis=-1))
            assert error < .2, (box["size"], name, point, error)

        for guide in display.output_geometry.guides(box["output"], space, settings, box["scale"]):
            for tick in (guide.threshold, guide.limit):
                check_color(tick.center, guide.name[0].upper())
                if tick.field == "shared_limit":
                    continue
                x, y, w, h = map(round, box["output_values"][tick.field])
                cell = rgb[y:y + h, x:x + w]
                assert cell[2:].max() > .55, (box["size"], tick.field)
                if tick.field == active:
                    blf.size(0, 9)
                    length = round(blf.dimensions(0, f"{getattr(settings, active):.3f}")[0])
                    # The underline spans the digits and leaves the rest of the cell clear.
                    assert cell[:2, 1:length - 1].max(axis=(0, 2)).min() > .4
                    assert np.allclose(cell[:, length + 2:], display._PALETTE["panel"][:3], atol=.01)
        x, y, w, h = box["shared_limit"]
        if settings.shared_limit > 1.:
            check_color((x + w * .2, y + h / 2), "orange")
    report["output_panel_pixels"] = True


def drawn_output():
    view = state()
    if (view is not None and view.status == "current" and view.output is not None
            and output_draws and output_draws[0] is view.output.rgba):
        return view.output.rgba
    return None


def output_delta(node, field, fraction):
    box = pointer.box()
    if field == "shared_limit":
        return fraction * box["shared_limit"][2], 0.
    space, settings, _ = nodes._scope_output_settings(node)
    guides = vectorscope_ui.display.output_geometry.guides(box["output"], space, settings, box["scale"])
    name = field.removesuffix("_threshold")
    guide = next(g for g in guides if g.name == name)
    value = getattr(settings, field)
    target = replace(settings, **{field: min(1., max(0., value + fraction))})
    guides = vectorscope_ui.display.output_geometry.guides(box["output"], space, target, box["scale"])
    other = next(g for g in guides if g.name == name)
    return tuple(np.subtract(other.threshold.anchor, guide.threshold.anchor))


def exercise_output_ticks():
    interaction = vectorscope_ui._interaction
    key = vectorscope_ui.editor.key(window, area)
    baseline = pointer.settings(grade)
    initial = nodes._output_settings(grade)
    assert initial == nodes.OutputSettings()
    original = nodes._property_values(grade, nodes.OUTPUT_LIMITS)
    for field in nodes.OUTPUT_LIMITS:
        start = pointer.control_point(field, grade)
        yield from pointer.move_to(start)
        assert interaction.active_output_control(key, pointer.box(), baseline.space, initial) == field
        cursor = "SCROLL_X" if field == "shared_limit" else "SCROLL_XY"
        assert interaction.hover_cursors[key[0]][1] == cursor
        fraction = -.35 if field.endswith("_threshold") else .35
        edited = yield from pointer.drag_control(field, grade, output_delta(grade, field, fraction), cancel=True)
        value = getattr(edited, field)
        expected = getattr(initial, field) + fraction
        # Both ends of the stroke are dispatched at integer window coordinates.
        assert abs(value - expected) < .05, (field, value, expected)
        assert edited == replace(initial, **{field: value})
        assert pointer.settings(grade) == baseline
        assert nodes._property_values(grade, nodes.OUTPUT_LIMITS) == original
    # All three outer ticks adjust the same limit along their own rays.
    box = pointer.box()
    guides = vectorscope_ui.display.output_geometry.guides(box["output"], baseline.space, initial, box["scale"])
    for guide in guides:
        start = guide.limit.center
        yield from pointer.press_at(start, "shared_limit", grade)
        end = tuple(np.add(start, np.subtract(guide.end, guide.boundary)))
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        assert 1.8 < grade.shared_limit <= 2., (guide, grade.shared_limit)
        pointer.event_at("ESC", "PRESS", end)
        pointer.event_at("ESC", "RELEASE", end)
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        assert nodes._property_values(grade, nodes.OUTPUT_LIMITS) == original
    report["output_shared_limit_and_thresholds"] = True

    # A sidebar edit puts both ticks at the border. Grab the shorter, offset
    # stroke and check that reset rebases motion but keeps the original undo value.
    grade.cyan_threshold = 1.
    assert nodes._scope_output_settings(grade)[1].cyan_threshold == 1.
    start = pointer.control_point("cyan_threshold", grade)
    assert start != vectorscope_ui.display.output_geometry.guides(
        box["output"], baseline.space, nodes._output_settings(grade), box["scale"],
    )[0].limit.center
    delta = output_delta(grade, "cyan_threshold", -.25)
    yield from pointer.press_at(start, "cyan_threshold", grade)
    assert grade.cyan_threshold == 1. and nodes._gesture_token(key[0]) is None
    moved = tuple(np.add(start, delta))
    pointer.event_at("MOUSEMOVE", "NOTHING", moved)
    assert np.isclose(grade.cyan_threshold, .75, atol=.03)
    pointer.reset_drag_at(moved)
    assert np.isclose(grade.cyan_threshold, .8)
    end = tuple(np.add(moved, output_delta(grade, "cyan_threshold", -.25)))
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert np.isclose(grade.cyan_threshold, .55, atol=.03)
    current = nodes._scope_output_settings(grade)
    assert interaction.active_output_control(key, pointer.box(), *current[:2]) == "cyan_threshold"
    pointer.event_at("RIGHTMOUSE", "PRESS", end)
    pointer.event_at("RIGHTMOUSE", "RELEASE", end)
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    assert grade.cyan_threshold == 1. and grade.is_property_set("cyan_threshold")
    assert nodes._gesture_token(key[0]) is None
    grade.cyan_threshold = initial.cyan_threshold
    if dict(original)["cyan_threshold"] is None:
        grade.property_unset("cyan_threshold")
    assert pointer.settings(grade) == baseline
    report["output_sidebar_reset_cancel"] = True


def exercise_stale_output_drags():
    initial = nodes._output_settings(grade)
    baseline = pointer.settings(grade)
    key = vectorscope_ui.editor.key(window, area)
    window_key = key[0]
    frame, subframe = scene.frame_current, scene.frame_subframe
    # Blender refuses working-space changes while the generated input is dirty.
    image.pack()
    for change in ("limiting", "space", "frame", "stage", "selection"):
        start = pointer.control_point("shared_limit", grade)
        yield from pointer.press_at(start, "shared_limit", grade)
        end = start[0] + 30, start[1]
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        assert grade.shared_limit > initial.shared_limit and nodes._gesture_token(window_key) is not None
        if change == "limiting":
            grade.limit_to_gamut = False
        elif change == "space":
            assert bpy.ops.wm.set_working_color_space(working_space="ACEScg") == {"FINISHED"}
            assert nodes._working_space() == "ACEScg"
        elif change == "frame":
            scene.frame_set(frame + 1)
        elif change == "stage":
            vectorscope_ui._change_stage(key, "TONE")
        else:
            select(tree, source)
        yield from wait_for(lambda: window_key not in vectorscope_ui._interaction.drags,
                            f"Output drag survived a change of {change}", 5.)
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        assert nodes._gesture_token(window_key) is None
        assert np.isclose(grade.shared_limit, initial.shared_limit)
        if change == "limiting":
            assert not grade.limit_to_gamut
            grade.limit_to_gamut = True
        elif change == "space":
            assert bpy.ops.wm.set_working_color_space(working_space=baseline.space) == {"FINISHED"}
        elif change == "frame":
            scene.frame_set(frame, subframe=subframe)
        elif change == "stage":
            yield from pointer.click_control("output_tab", grade)
        else:
            select(tree, grade)
        assert pointer.settings(grade) == baseline
        yield from wait_for(lambda: drawn_output() is not None, f"Output did not recover after {change}")
    report["output_stale_cancel"] = True


def exercise_output_controls():
    def paint_samples(red):
        samples = np.array([[(red, 1., 1., .625), (.45, .45, .45, .375)]], dtype=np.float32)
        image.pixels.foreach_set(np.tile(samples.ravel(), WIDTH * HEIGHT // 2))
        image.update()
        image.update_tag()
        return samples

    def drawn_with_density(expected):
        trace = drawn_output()
        return trace is not None and bool(np.any(trace[..., 3])) == expected

    def wait_for_trace(expected, step):
        yield from wait_for(
            lambda: (trace := drawn_output()) is not None and np.allclose(trace, expected, atol=1e-5), step)
        assert nodes._inspecting(grade) and grade.inputs["Affected Only"].default_value == 1.

    baseline = pointer.settings(grade)
    original = nodes._property_values(grade, ("limit_to_gamut", *nodes.OUTPUT_LIMITS))
    yield from pointer.click_control("output_tab", grade)
    yield from wait_for(lambda: drawn_with_density(True), "Output did not draw the red sample")
    assert grade.limit_to_gamut and not nodes._inspecting(grade)
    check_output_pixels()
    yield from exercise_output_ticks()
    yield from exercise_stale_output_drags()
    # Both samples are inside the gamut. Only cyan enters the soft shoulder.
    samples = paint_samples(.08)
    scope = vectorscope_ui.display.output_scope
    full = scope.analyze(samples, baseline.space)
    yield from wait_for(lambda: (trace := drawn_output()) is not None
                        and np.allclose(trace, full.rgba, atol=1e-5), "Output did not draw cyan and neutral")
    button = pointer.control_point("affected_only", grade)
    yield from pointer.press_at(button, "affected_only", grade)
    pointer.event_at("LEFTMOUSE", "RELEASE", button)
    assert nodes._inspecting(grade)
    assert state().status == "updating", "Full trace was still current after switching to Affected Only"
    yield from wait_for(lambda: drawn_with_density(False), "Affected Only retained an in-gamut color")
    for field, fraction in (("cyan_threshold", -.45), ("shared_limit", .7)):
        edited = yield from pointer.drag_control(field, grade, output_delta(grade, field, fraction))
    opened, limited, affected = expected_grade.output.inspect_output_rgb(samples, edited)
    np.testing.assert_array_equal(affected, [[True, False]])
    np.testing.assert_allclose(opened, samples, rtol=0., atol=1e-7)
    np.testing.assert_array_equal(limited[..., 3], samples[..., 3])
    compressed = scope.analyze(limited, baseline.space, affected)
    uncompressed = scope.analyze(opened, baseline.space, affected)
    assert not np.allclose(compressed.rgba, uncompressed.rgba)
    yield from wait_for_trace(compressed.rgba, "Affected Only did not show compressed cyan")
    yield from pointer.click_control("limit_to_gamut", grade)
    assert not grade.limit_to_gamut and nodes._inspecting(grade)
    yield from wait_for_trace(uncompressed.rgba, "Bypassed inspection did not show original cyan")
    disabled = pointer.settings(grade)
    for field in nodes.OUTPUT_LIMITS:
        point = pointer.control_point(field, grade)
        yield from pointer.press_at(point, "body", grade)
        end = point[0] + 20, point[1] + 15
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        assert pointer.settings(grade) == disabled and nodes._gesture_token(window.as_pointer()) is None
    report["output_disabled"] = True
    yield from pointer.click_control("limit_to_gamut", grade)
    yield from wait_for_trace(compressed.rgba, "Re-enabling limiting did not restore compressed cyan")
    for field in ("shared_limit", "cyan_threshold"):
        point = pointer.control_point(field, grade)
        yield from pointer.press_at(point, field, grade)
        pointer.reset_drag_at(point)
        pointer.event_at("LEFTMOUSE", "RELEASE", point)
    assert pointer.settings(grade) == baseline
    yield from wait_for(lambda: drawn_with_density(False), "Hard clipping retained compressed cyan")
    report["output_soft_inspection"] = True
    # With the original settings, only out-of-gamut cyan should appear.
    samples = paint_samples(-.2)
    _, clipped, affected = expected_grade.output.inspect_output_rgb(samples, nodes._output_settings(grade))
    np.testing.assert_array_equal(affected, [[True, False]])
    yield from wait_for_trace(scope.analyze(clipped, baseline.space, affected).rgba,
                              "Affected Only did not show hard-clipped cyan")
    for field, value in original:
        if value is None and grade.is_property_set(field):
            grade.property_unset(field)
    assert nodes._property_values(grade, ("limit_to_gamut", *nodes.OUTPUT_LIMITS)) == original
    paint(RED)
    yield from pointer.click_control("tone_tab", grade)
    assert not nodes._inspecting(grade) and grade.inputs["Affected Only"].default_value == 0.
    report["output_gizmo_controls"] = True


def exercise_gizmo_controls():
    baseline = pointer.settings(grade)
    yield from pointer.hover_control("R", grade)
    resized = yield from pointer.resize_control("resize_e", grade, (12, 0))
    assert resized > 300.
    report["gizmo_hover_and_resize"] = True

    geometry = vectorscope_ui.editor.geometry
    axes = (("R", "C", 0, -1.), ("C", "R", 0, 1.),
            ("B", "Y", 1, -1.), ("Y", "B", 1, 1.))
    for label, _opposite, index, _reference_sign in axes:
        directed = yield from pointer.drag_control(label, grade, (13, 19), cancel=True)
        assert directed.linear.spread[index] != baseline.linear.spread[index]
        assert directed.linear.heading[index] != baseline.linear.heading[index]
        assert directed.linear.spread[1 - index] == baseline.linear.spread[1 - index]
        assert directed.linear.heading[1 - index] == baseline.linear.heading[1 - index]
    for label, opposite, index, reference_sign in axes:
        control = "balance_" + label
        yield from pointer.hover_control(control, grade, cursor="SCROLL_Y")
        balanced = yield from pointer.drag_control(
            control, grade, (0, 12), cancel=True,
        )
        value = geometry.handle_balance(balanced.linear, label)
        assert value > geometry.handle_balance(baseline.linear, label)
        assert value == reference_sign * balanced.linear.balance[index]
        assert geometry.handle_balance(balanced.linear, opposite) == -value
        assert balanced.linear.balance[1 - index] == baseline.linear.balance[1 - index]
    report["linear_gizmo_controls"] = True

    yield from exercise_warp_controls()
    yield from exercise_output_controls()
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.tone_histogram is not None,
        "Tone Gizmo did not publish its histogram",
    )
    histogram = complete_tone_histogram(state())
    yield from wait_for(lambda: report.get("tone_gizmo_drawn"), "Tone Gizmo failed to draw", 5.)
    yield from wait_for(appearance_current,
                        "Tone Gizmo did not publish final appearance")
    check_tone_pixels()
    tone = pointer.settings(grade).tone
    model = geometry.tone_model(tone)
    white = geometry.curve_point(pointer.box()["curve"], model.source[3], model.target[3],
                                 geometry.tone_peak_j(tone))
    before_white = pointer.settings(grade)
    yield from pointer.press_at(white, "body", grade)
    end = white[0] + 20, white[1]
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    assert pointer.settings(grade) == before_white
    report["fixed_white_marker_is_read_only"] = True
    box = pointer.box()
    assert box["curve"][2] == box["curve"][3]
    assert "exposure" not in box and "exposure_track" not in box
    adjusted = yield from pointer.drag_control("exposure", grade, (25, 0), cancel=True)
    assert adjusted.linear.exposure > baseline.linear.exposure
    assert adjusted == replace(baseline, linear=replace(baseline.linear, exposure=adjusted.linear.exposure))
    adjusted = yield from pointer.drag_control("curve", grade, (-20, 0), cancel=True)
    assert adjusted.tone.input_nits[2] < baseline.tone.input_nits[2]
    assert adjusted.tone.input_nits[:2] == baseline.tone.input_nits[:2]
    for field in ("tone_tangent_stops", "shadow_contrast", "merged_black_level"):
        assert field not in box
        horizontal = field == "merged_black_level"
        start = yield from pointer.hover_tone_control(field, grade, "SCROLL_X" if horizontal else "SCROLL_Y")
        delta = (15, 0) if horizontal else (0, 15)
        adjusted = yield from pointer.drag_control(field, grade, delta, cancel=True, start=start)
        value = getattr(adjusted.tone, field)
        assert value > getattr(baseline.tone, field)
        if horizontal:
            moved = pointer.tone_point(box, field, adjusted)
            travel = [round(v + d) - round(v) for v, d in zip(start, delta)]
            np.testing.assert_allclose(np.subtract(moved, start), travel, atol=1e-4)
        assert adjusted == replace(baseline, tone=replace(baseline.tone, **{field: value}))
        assert pointer.settings(grade) == baseline
    report["tone_curve_gestures"] = True
    yield from exercise_tangent_reset()
    yield from exercise_saturation_knee()
    yield from exercise_distribution_controls()
    yield from exercise_follow_contour()
    grade.input_highlights_ev = 1.
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.tone_histogram is not None and value.tone_histogram is not histogram,
        "Highlights edit did not update the Tone histogram",
    )
    settings = pointer.settings(grade)
    assert settings.tone.input_nits[2] == 2000.
    peak_j = tone_scope.peak_j(settings.tone)
    pixels = np.broadcast_to(np.asarray(RED, dtype=np.float32), (HEIGHT, WIDTH, 4))
    chart = expected_grade.analyze(settings, pixels)[1]
    expected_appearance = appearance_scope.analyze(chart, peak_j)
    yield from wait_for(
        lambda: (value := state()) is not None
        and value.status == value.appearance_status == "current"
        and value.tone_histogram is not None
        and value.appearance is not None
        and value.appearance.peak_j == peak_j
        and np.allclose(value.appearance.rgba, expected_appearance.rgba, atol=1e-6),
        "Highlights edit did not publish both final plots",
    )
    peak_state = state()
    tone_appearance = peak_state.appearance.rgba
    tone_histogram = complete_tone_histogram(peak_state)
    appearance_jobs = report.get("appearance_jobs", 0)
    grade.warp_exposure_stops_0 = -.5
    settings = pointer.settings(grade)
    processed, chart = expected_grade.analyze(settings, pixels)
    expected_histogram = tone_scope.histogram(chart, settings.tone)
    expected_trace = vectorscope.analyze(processed, np.eye(3), settings.space)
    yield from wait_for(lambda: appearance_current(tone_appearance),
                        "Warp edit did not change the final Appearance Distribution")
    assert complete_tone_histogram(state()) is not tone_histogram
    np.testing.assert_array_equal(state().tone_histogram, expected_histogram)
    yield from pointer.click_control("linear_tab", grade)
    yield from wait_for(lambda: current(RED), "Warp did not update the Linear vectorscope")
    np.testing.assert_allclose(complete_trace(state()), expected_trace, rtol=0., atol=1e-5)
    report["vectorscope_final_tracks_warp"] = True
    yield from pointer.click_control("tone_tab", grade)
    yield from wait_for(appearance_current, "The Tone display did not return after Warp")
    assert report.get("appearance_jobs", 0) == appearance_jobs == 0
    grade.warp_exposure_stops_0 = 0.

    # R resets an off-plot source to zero EV at the shared 1,000-nit destination.
    before = pointer.settings(grade)
    point = pointer.control_point("curve", grade)
    yield from pointer.press_at(point, "curve", grade)
    pointer.reset_drag_at(point)
    reset_settings = pointer.settings(grade)
    assert reset_settings.linear == before.linear
    assert reset_settings.tone.input_nits[:2] == before.tone.input_nits[:2]
    assert reset_settings.tone.input_ev[2] == 0.
    assert reset_settings.tone.input_nits[2] == 1000.
    pointer.event_at("LEFTMOUSE", "RELEASE", point)
    yield from wait_for(lambda: nodes._gesture_token(window.as_pointer()) is None,
                        "Highlights reset gesture did not finish", 5.)
    assert pointer.settings(grade) == reset_settings
    report["highlight_reset_to_peak"] = True

    # Match the complete Grade, including the Export treatment of high luminance.
    settings = pointer.settings(grade)
    for endpoint in ((-1., -1., -1., .25), (2048., 2048., 2048., .75)):
        previous = state().appearance.rgba
        paint(endpoint)
        pixels = np.asarray(endpoint).reshape(1, 1, 4)
        chart = expected_grade.analyze(settings, pixels)[1]
        expected = appearance_scope.analyze(chart, tone_scope.peak_j(settings.tone))
        yield from wait_for(
            lambda: (value := state()) is not None and value.appearance_status == "current"
            and value.appearance is not None and value.appearance.rgba is not previous
            and np.allclose(value.appearance.rgba, expected.rgba, atol=1e-6),
            "Final Appearance Distribution did not match the endpoint",
        )
    report["appearance_final_warp_and_endpoints"] = True
    paint(RED)
    yield from pointer.click_control("linear_tab", grade)
    yield from wait_for(lambda: current(RED), "Linear trace did not return from Tone")
    assert report.get("helper_jobs", 0) == 0
    report["tone_gizmo_controls"] = True


def exercise_tangent_reset():
    window_key = window.as_pointer()
    grade.tone_tangent_stops = 1
    before = pointer.settings(grade)
    reset = replace(before, tone=replace(before.tone, tone_tangent_stops=0.))
    start = pointer.control_point("tone_tangent_stops", grade)
    yield from pointer.press_at(start, "tone_tangent_stops", grade)
    assert nodes._gesture_token(window_key) is None
    pointer.reset_drag_at(start)
    assert nodes._gesture_token(window_key) is not None
    assert pointer.settings(grade) == reset
    pointer.event_at("LEFTMOUSE", "RELEASE", start)
    yield from wait_for(lambda: nodes._gesture_token(window_key) is None,
                        "Tangent reset gesture did not finish", 5.)
    assert pointer.settings(grade) == reset
    report["tangent_reset_before_motion"] = True

    grade.tone_tangent_stops = before.tone.tone_tangent_stops
    yield from pointer.press_at(start, "tone_tangent_stops", grade)
    end = start[0], start[1] + 30
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    yield from wait_for(lambda: grade.tone_tangent_stops > before.tone.tone_tangent_stops,
                        "Tangent drag did not move before reset", 5.)
    pointer.reset_drag_at(end)
    assert pointer.settings(grade) == reset
    continued = end[0], end[1] - 30
    pointer.event_at("MOUSEMOVE", "NOTHING", continued)
    yield from wait_for(lambda: grade.tone_tangent_stops < 0., "Tangent drag did not rebase on reset", 5.)
    pointer.event_at("ESC", "PRESS", continued)
    pointer.event_at("ESC", "RELEASE", continued)
    pointer.event_at("LEFTMOUSE", "RELEASE", continued)
    yield from wait_for(lambda: nodes._gesture_token(window_key) is None,
                        "Tangent reset gesture did not cancel", 5.)
    assert pointer.settings(grade) == before
    report["tangent_reset_continues_and_cancels"] = True
    grade.tone_tangent_stops = reset.tone.tone_tangent_stops


def exercise_saturation_knee():
    """Exercise the Appearance Distribution's saturation knee."""
    window_key = window.as_pointer()
    geometry = vectorscope_ui.display.distribution_geometry
    original = pointer.settings(grade).appearance
    grade.saturation_knee = .7
    handle = pointer.control_point("saturation_knee", grade)
    grade.saturation_contrast = .5
    before = pointer.settings(grade)
    rect = pointer.box()["appearance"]
    _, y, width, height = rect
    guide_x = geometry.knee_point(rect, before.appearance.saturation_knee)[0]
    assert abs(guide_x - handle[0]) < 1e-6
    assert pointer.control_point("saturation_knee", grade) == handle

    # The knee guide tracks the compressed saturation coordinate.
    edited = yield from pointer.drag_control("saturation_knee", grade, (12, 0), cancel=True)
    expected_value = before.appearance.saturation_knee + 12 / width
    assert abs(edited.appearance.saturation_knee - expected_value) < 1e-6
    assert edited == replace(before, appearance=replace(
        before.appearance, saturation_knee=edited.appearance.saturation_knee,
    ))

    # Grabbing the guide keeps the pointer offset from the line.
    start = guide_x + 2, y + height / 2
    yield from pointer.press_at(start, "saturation_knee", grade)
    assert vectorscope_ui._interaction.hover_cursors[window_key][1] == "SCROLL_X"
    assert pointer.settings(grade) == before
    moved = start[0] - 24, start[1]
    pointer.event_at("MOUSEMOVE", "NOTHING", moved)
    yield from wait_for(lambda: grade.saturation_knee < before.appearance.saturation_knee,
                        "Saturation knee drag did not update the sidebar property", 5.)
    edited = pointer.settings(grade)
    assert abs(geometry.knee_point(rect, edited.appearance.saturation_knee)[0] - (guide_x - 24)) < 1e-4
    assert edited == replace(before, appearance=replace(
        before.appearance, saturation_knee=edited.appearance.saturation_knee,
    ))
    report["saturation_knee_sidebar_sync"] = True

    pointer.reset_drag_at(moved)
    assert np.isclose(grade.saturation_knee, original.saturation_knee)
    reset_guide_x = geometry.knee_point(rect, pointer.settings(grade).appearance.saturation_knee)[0]
    continued = moved[0] + 12, moved[1]
    pointer.event_at("MOUSEMOVE", "NOTHING", continued)
    yield from wait_for(lambda: grade.saturation_knee > original.saturation_knee,
                        "Saturation knee drag did not rebase on reset", 5.)
    continued_guide_x = geometry.knee_point(rect, pointer.settings(grade).appearance.saturation_knee)[0]
    assert abs(continued_guide_x - (reset_guide_x + 12)) < 1e-4
    pointer.event_at("ESC", "PRESS", continued)
    pointer.event_at("ESC", "RELEASE", continued)
    pointer.event_at("LEFTMOUSE", "RELEASE", continued)
    yield from wait_for(lambda: nodes._gesture_token(window_key) is None,
                        "Saturation knee drag did not cancel", 5.)
    assert pointer.settings(grade) == before
    grade.saturation_knee = original.saturation_knee
    grade.saturation_contrast = original.saturation_contrast
    report["saturation_knee_reset_and_cancel"] = True


def exercise_saturation_marks():
    """The moved center bounds Saturation and stays put during contrast edits."""
    box = pointer.box()
    rect, scale = box["appearance"], box["scale"]
    x, y, width, height = rect
    key = vectorscope_ui.editor.key(window, area)
    geometry = vectorscope_ui.display.distribution_geometry
    original = pointer.settings(grade)

    def marks():
        handles = geometry.contrast_handles(rect, pointer.settings(grade).appearance, scale)
        return np.array([point[0] for point in handles])

    raised = yield from pointer.drag_control("saturation_stops", grade, (round(width / 4), 0))
    expected = saturation_handle_positions(box, raised.appearance.saturation_stops)
    np.testing.assert_allclose(marks(), expected)
    assert expected[1] > x + .7 * width
    center = expected[1], y + height + 15 * scale
    yield from pointer.press_at(center, "body", grade)
    pointer.event_at("LEFTMOUSE", "RELEASE", center)

    # A point in the old gap now changes Saturation. The knee still wins
    # when it falls to the left of the new center.
    for knee, fraction, mode in ((.65, .575, "saturation_stops"), (.65, .65, "saturation_knee"),
                                  (.65, .7, "compression"), (.9, .7, "saturation_stops"), (.9, .82, None)):
        grade.saturation_knee = knee
        point = x + fraction * width, y + height / 2
        yield from pointer.move_to(point)
        settings = pointer.settings(grade)
        active, _ = vectorscope_ui._interaction.active_tone_feedback(key, box, settings.tone, settings.appearance)
        assert active == mode, (knee, fraction, active)
        yield from pointer.press_at(point, mode or "body", grade)
        pointer.event_at("LEFTMOUSE", "RELEASE", point)

    grade.saturation_knee = original.appearance.saturation_knee
    grade.saturation_contrast = 1.125
    before = pointer.settings(grade)
    for control, index, sign in (("contrast_left", 0, -1), ("contrast_right", 2, 1)):
        start = yield from pointer.hover_tone_control(control, grade, "SCROLL_X")
        at_press = marks()
        yield from pointer.press_at(start, control, grade)
        dx = sign * round(max(4 * scale, .025 * width))
        moved = start[0] + dx, start[1]
        pointer.event_at("MOUSEMOVE", "NOTHING", moved)
        current = marks()
        assert grade.saturation_contrast > before.appearance.saturation_contrast
        assert current[0] < at_press[0] and current[2] > at_press[2]
        np.testing.assert_allclose(current[[index, 1]], (at_press[index] + dx, expected[1]), atol=1e-4)
        pointer.reset_drag_at(moved)
        assert pointer.settings(grade) == raised
        np.testing.assert_allclose(marks(), expected)
        pointer.event_at("MOUSEMOVE", "NOTHING", start)
        assert grade.saturation_contrast < 1.
        np.testing.assert_allclose(marks()[index], expected[index] - dx, atol=1e-4)
        pointer.event_at("ESC", "PRESS", start)
        pointer.event_at("ESC", "RELEASE", start)
        pointer.event_at("LEFTMOUSE", "RELEASE", start)
        assert pointer.settings(grade) == before
    grade.saturation_contrast = original.appearance.saturation_contrast
    grade.saturation_stops = original.appearance.saturation_stops
    assert pointer.settings(grade) == original
    report["saturation_marks_follow_gain"] = True


def exercise_distribution_controls():
    box = pointer.box()
    x, y, width, height = box["appearance"]
    original = pointer.settings(grade)
    # The center diamond, gap before the default knee, and legend are inert.
    for point in ((x + .5 * width, y + height + 15 * box["scale"]),
                  (x + .575 * width, y + height * .5), pointer.control_point("tone_readout", grade)):
        yield from pointer.press_at(point, "body", grade)
        end = point[0] - 12, point[1] + 12
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        assert pointer.settings(grade) == original

    for control, field, dx in (("saturation_stops", "saturation_stops", 12),
                               ("contrast_left", "saturation_contrast", -12),
                               ("contrast_right", "saturation_contrast", 12)):
        start = yield from pointer.hover_tone_control(control, grade, "SCROLL_X")
        yield from pointer.press_at(start, control, grade)
        vertical_only = start[0], start[1] + 4
        result = pointer.event_at("MOUSEMOVE", "NOTHING", vertical_only)
        assert "RUNNING_MODAL" in result, (field, result)
        drag = vectorscope_ui._interaction.drags.get(window.as_pointer())
        assert drag is not None and drag.mode == control and drag.token is None
        assert pointer.settings(grade) == original
        assert nodes._gesture_token(window.as_pointer()) is None
        result = pointer.event_at("LEFTMOUSE", "RELEASE", vertical_only)
        assert "RUNNING_MODAL" in result, (field, result)
        assert window.as_pointer() not in vectorscope_ui._interaction.drags
        edited = yield from pointer.drag_control(control, grade, (dx, 0), cancel=True)
        value = getattr(edited.appearance, field)
        assert value > getattr(original.appearance, field)
        assert edited == replace(original, appearance=replace(original.appearance, **{field: value}))
        assert pointer.settings(grade) == original
    report["appearance_distribution_drag_and_vertical_lock"] = True
    yield from exercise_saturation_marks()

    # The narrowest strip remains usable, with slope bounded by the current knee.
    grade.saturation_knee = .95
    start = yield from pointer.hover_tone_control("compression", grade, "SCROLL_XY")
    edited = yield from pointer.drag_control("compression", grade, (-12, height), cancel=True, start=start)
    assert edited.appearance.sqrt_chroma_compression_strength > 0.
    assert -1. < edited.appearance.compression_slope < 0.
    assert edited.appearance.saturation_knee == .95
    report["compression_slope_constrained"] = True

    grade.saturation_knee = .25
    grade.sqrt_chroma_compression_strength = .75
    grade.compression_slope = .25
    before = pointer.settings(grade)
    # Compression owns the overlap with the left half, even on hover.
    start = x + .375 * width, y + height * .5
    yield from pointer.move_to(start)
    key = vectorscope_ui.editor.key(window, area)
    assert vectorscope_ui._interaction.active_tone_feedback(
        key, box, before.tone, before.appearance) == ("compression", None)
    yield from pointer.press_at(start, "compression", grade)
    end = start[0] - 12, start[1] + 12
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert grade.sqrt_chroma_compression_strength > .75 and grade.compression_slope < .25
    assert pointer.settings(grade).appearance.saturation_stops == before.appearance.saturation_stops
    pointer.reset_drag_at(end)
    assert grade.sqrt_chroma_compression_strength == grade.compression_slope == 0.
    end = end[0] - 8, end[1] - 8
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert grade.sqrt_chroma_compression_strength > 0. and grade.compression_slope > 0.
    pointer.event_at("ESC", "PRESS", end)
    pointer.event_at("ESC", "RELEASE", end)
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    yield from wait_for(lambda: nodes._gesture_token(window.as_pointer()) is None,
                        "Paired compression gesture did not cancel", 5.)
    assert pointer.settings(grade) == before
    grade.sqrt_chroma_compression_strength = original.appearance.sqrt_chroma_compression_strength
    grade.compression_slope = original.appearance.compression_slope
    grade.saturation_knee = original.appearance.saturation_knee
    report["appearance_distribution_reset_and_cancel"] = True


def exercise_follow_contour():
    """Pull the same contour right where positive Follow has opposite effects."""
    interaction = vectorscope_ui._interaction
    key = vectorscope_ui.editor.key(window, area)
    box = pointer.box()
    rect, scale = box["appearance"], box["scale"]
    original = pointer.settings(grade)
    center = rect[0] + .5 * rect[2]
    middle = follow_row(rect, original.tone, 75.)
    start = round(center + 2 * scale), middle

    # A flat tone response leaves the ordinary region gesture available.
    grade.saturation_knee = .25
    yield from pointer.press_at(start, "compression", grade)
    pointer.event_at("LEFTMOUSE", "RELEASE", start)
    grade.input_midtones_ev = 1.5
    grade.input_highlights_ev = 2.
    grade.saturation_knee = .5
    yield from pointer.press_at(start, "saturation_knee", grade)
    pointer.event_at("LEFTMOUSE", "RELEASE", start)
    grade.saturation_knee = .35
    before = pointer.settings(grade)
    field = "color_follows_contrast"
    for fraction, region in ((.25, "saturation_stops"), (.75, "compression")):
        point = rect[0] + fraction * rect[2], middle
        yield from pointer.press_at(point, region, grade)
        pointer.event_at("LEFTMOUSE", "RELEASE", point)
    dx = round(8 * scale)
    high = follow_row(rect, before.tone, 145.)
    for y, other_y, sign in ((middle, high, 1), (high, middle, -1)):
        start = round(center + 2 * scale), y
        yield from pointer.move_to(start)
        active, sample = interaction.active_tone_feedback(key, box, before.tone, before.appearance)
        assert active == field and sample is not None, (active, sample)
        assert interaction.hover_cursors[key[0]][1] == "SCROLL_X"
        yield from pointer.press_at(start, field, grade)
        # Crossing the other bend must neither start a gesture nor switch its direction.
        pointer.event_at("MOUSEMOVE", "NOTHING", (start[0], other_y))
        assert nodes._gesture_token(key[0]) is None and pointer.settings(grade) == before
        end = start[0] + dx, other_y
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        moved = pointer.settings(grade)
        value = moved.tone.color_follows_contrast
        assert 0. < sign * value < 1., (start, end, value)
        assert moved == replace(before, tone=replace(before.tone, color_follows_contrast=value))
        assert interaction.active_tone_feedback(key, box, moved.tone, moved.appearance) == (field, sample)
        controls = vectorscope_ui.display.distribution_geometry
        curve = controls.follow_contours(rect, moved.tone, moved.appearance)[1]
        assert abs(np.interp(y, curve[:, 1], curve[:, 0]) - center - dx) < .5
        pointer.reset_drag_at(end)
        assert pointer.settings(grade) == before
        pointer.event_at("MOUSEMOVE", "NOTHING", start)
        assert sign * grade.color_follows_contrast < 0.
        pointer.event_at("ESC", "PRESS", start)
        pointer.event_at("ESC", "RELEASE", start)
        pointer.event_at("LEFTMOUSE", "RELEASE", start)
        assert pointer.settings(grade) == before
    grade.input_midtones_ev, grade.input_highlights_ev = original.tone.input_ev[1:]
    grade.saturation_knee = original.appearance.saturation_knee
    assert pointer.settings(grade) == original
    report["follow_contour_drag_reset_cancel"] = True


def exercise_drags():
    cleanup()
    tree.links.new(source.outputs["Image"], grade.inputs["Color"])
    paint(RED)
    yield from wait_for(lambda: current(RED), "Restore direct Image for gestures")

    baseline = pointer.settings(grade)
    yield from pointer.inert_drag()
    assert pointer.settings(grade) == baseline
    report["click_unchanged"] = True
    paint((*RED[:3], 0.0))
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.brightness is not None and not np.any(value.brightness),
        "Transparent Image did not produce an empty vectorscope",
    )
    yield from pointer.inert_drag((25, 25))
    assert pointer.settings(grade) == baseline
    report["empty_plot_inert"] = True
    paint(RED)
    yield from wait_for(lambda: current(RED), "Restore opaque Image for gestures")

    shared = nodes._make_grade()
    first = nodes.create_node(tree)
    second = nodes.create_node(tree)
    first.pg_grade = second.pg_grade = shared
    tree.links.new(source.outputs["Image"], first.inputs["Color"])
    second_source = tree.nodes.new("CompositorNodeImage")
    second_image = bpy.data.images.new(
        "Second vectorscope source", width=WIDTH, height=HEIGHT, alpha=True, float_buffer=True,
    )
    second_image.colorspace_settings.name = "Non-Color"
    second_image.alpha_mode = "CHANNEL_PACKED"
    second_image.pixels.foreach_set(np.tile(np.asarray(BLUE, dtype=np.float32), WIDTH * HEIGHT))
    second_image.update()
    second_source.image = second_image
    tree.links.new(second_source.outputs["Image"], second.inputs["Color"])
    select(tree, second)
    yield from wait_for(lambda: current(BLUE), "Second shared Grade did not plot its blue input")
    _, peer_initial = snapshot()
    select(tree, first)
    yield from wait_for(lambda: current(RED), "First shared Grade did not plot its red input")
    yield from pointer.drag(first, (24, 20), cancel=lambda: select(tree, second))
    report["selection_cancelled"] = True
    yield from wait_for(lambda: current(BLUE), "Selection change did not restore the shared Grade")
    select(tree, first)
    yield from wait_for(lambda: current(RED), "First shared Grade did not restore its trace")
    jobs = report.get("helper_jobs", 0)
    xy = yield from pointer.drag(first, (24, 20))
    first_peak = pointer.peak()
    assert (shared.pg_linear.source_x, shared.pg_linear.source_y) == xy
    assert report.get("helper_jobs", 0) == jobs, "Shared Linear drag recaptured the direct Image"
    assert first.pg_grade == second.pg_grade
    select(tree, second)
    yield from wait_for(lambda: changed(peer_initial), "Second shared consumer did not receive the edit")
    assert pointer.peak() != first_peak, "Two shared consumers reused the same trace"
    report["shared_drag"] = True
    report["shared_consumer_input"] = True

    select(tree, grade)
    scene.frame_set(27, subframe=.25)
    scene.tool_settings.use_keyframe_insert_auto = True
    yield from wait_for(lambda: current(RED), "Per-node plot did not recover after shared edits")
    yield from pointer.drag(grade, (24, 20), cancel="ESC")
    report["escape_cancelled"] = True
    yield from wait_for(lambda: current(RED), "Escape did not restore the per-node trace")
    yield from pointer.drag(
        grade, (24, 20), cancel=lambda: scene.frame_set(scene.frame_current + 1),
    )
    assert not keyframes(tree), "Cancelled vectorscope gestures inserted keys"
    report["frame_change_cancelled"] = True
    scene.frame_set(27, subframe=.25)
    yield from wait_for(lambda: current(RED), "Per-node plot did not recover after frame change")
    pixel_cancel_before = pointer.settings(grade)
    yield from pointer.drag(
        grade, (24, 20), cancel=lambda: paint(GREEN),
    )
    yield from wait_for(
        lambda: current(GREEN),
        "Changing captured pixels did not cancel the drag and refresh the vectorscope",
    )
    assert pointer.settings(grade) == pixel_cancel_before
    assert not keyframes(tree), "A capture-change cancellation inserted Auto Key curves"
    report["capture_change_cancelled"] = True
    paint(RED)
    yield from wait_for(lambda: current(RED), "Per-node plot did not recover after pixel change")

    yield from exercise_animated_frame_cancel()
    tree.animation_data_clear()
    grade.property_unset("source_x")
    grade.property_unset("source_y")
    scene.frame_set(27, subframe=.25)
    yield from wait_for(lambda: current(RED), "Per-node plot did not recover after animation test")
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo_push(message="Before vectorscope drag") == {"FINISHED"}
    scene.tool_settings.use_keyframe_insert_auto = True
    press_frame = scene.frame_current + scene.frame_subframe
    xy = yield from pointer.drag(grade, (24, 20))
    assert all(a != b for a, b in zip(xy, baseline.linear.source_xy)), xy
    assert keyframes(tree) == {
        grade.path_from_id("source_x"): ((press_frame, xy[0]),),
        grade.path_from_id("source_y"): ((press_frame, xy[1]),),
    }
    report["autokey_at_press_frame"] = True
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo() == {"FINISHED"}
    restored_tree = bpy.data.node_groups[TREE_NAME]
    assert pointer.settings(restored_tree.nodes[NODE_NAME]) == baseline
    assert not keyframes(restored_tree), "Undo left Auto Key curves from the drag"
    gizmo_key = vectorscope_ui.editor.key(window, area)
    assert gizmo_key in vectorscope_ui._editors, "Undo hid the Gizmo"
    yield from wait_for(lambda: current(RED), "Undo did not restore the vectorscope")
    report["per_node_drag"] = True
    report["source_keys_undone"] = True
    report["undo_preserved_gizmo"] = True

    # Undo may replace the node wrapper while preserving the open Gizmo.
    checkpoint("native Tone controls Auto Key and undo")
    yield from pointer.click_control("tone_tab", restored_tree.nodes[NODE_NAME])
    for control, delta, fields in (
            ("exposure", (12, 0), ("exposure",)),
            ("saturation_knee", (12, 0), ("saturation_knee",)),
            ("contrast_right", (12, 0), ("saturation_contrast",)),
            ("saturation_stops", (12, 0), ("saturation_stops",)),
            ("compression", (0, 12), ("compression_slope",)),
            ("compression", (-12, 0), ("sqrt_chroma_compression_strength",)),
            ("compression", (-12, 12), ("sqrt_chroma_compression_strength", "compression_slope")),
            ("shadow_contrast", (0, 12), ("shadow_contrast",)),
            ("tone_tangent_stops", (0, 12), ("tone_tangent_stops",)),
            ("merged_black_level", (12, 0), ("merged_black_level",)),
            ("color_follows_contrast", (12, 0), ("color_follows_contrast",))):
        tone_node = restored_tree.nodes[NODE_NAME]
        start = None
        if control == "color_follows_contrast":
            tone_node.input_midtones_ev = 1.5
            rect = pointer.box()["appearance"]
            start = rect[0] + rect[2] * .5, follow_row(rect, pointer.settings(tone_node).tone, 75.)
        before = pointer.settings(tone_node)
        previous = {field: getattr(tone_node, field) for field in fields}
        press_frame = window.scene.frame_current + window.scene.frame_subframe
        assert window.scene.tool_settings.use_keyframe_insert_auto
        with bpy.context.temp_override(window=window, area=area, region=region):
            assert bpy.ops.ed.undo_push(message=f"Before {control} Auto Key") == {"FINISHED"}
        yield from pointer.drag_control(control, tone_node, delta, start=start)
        changes = {field: getattr(tone_node, field) for field in fields}
        assert all(changes[field] != previous[field] for field in fields)
        assert keyframes(restored_tree) == {
            tone_node.path_from_id(name): ((press_frame, value),) for name, value in changes.items()
        }, keyframes(restored_tree)
        with bpy.context.temp_override(window=window, area=area, region=region):
            assert bpy.ops.ed.undo() == {"FINISHED"}
        restored_tree = bpy.data.node_groups[TREE_NAME]
        assert pointer.settings(restored_tree.nodes[NODE_NAME]) == before
        assert not keyframes(restored_tree), "Undo left Tone Auto Key data behind"
        assert vectorscope_ui._editors[gizmo_key].stage == "TONE"
        if control == "color_follows_contrast":
            restored_tree.nodes[NODE_NAME].input_midtones_ev = baseline.tone.input_ev[1]
        case = fields[0] if len(fields) == 1 else "compression_pair"
        report[case + "_autokey_undo"] = True

    checkpoint("native Output Auto Key, undo and redo")
    output_node = restored_tree.nodes[NODE_NAME]
    yield from pointer.click_control("output_tab", output_node)
    before = nodes._output_settings(output_node)
    assert window.scene.tool_settings.use_keyframe_insert_auto
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo_push(message="Before Output Auto Key") == {"FINISHED"}
    field = "shared_limit"
    edited = yield from pointer.drag_control(field, output_node, output_delta(output_node, field, .5))
    assert edited.shared_limit > before.shared_limit
    assert not keyframes(restored_tree)
    for action, expected in (("undo", before), ("redo", edited), ("undo", before)):
        with bpy.context.temp_override(window=window, area=area, region=region):
            assert getattr(bpy.ops.ed, action)() == {"FINISHED"}
        restored_tree = bpy.data.node_groups[TREE_NAME]
        assert nodes._output_settings(restored_tree.nodes[NODE_NAME]) == expected
        assert not keyframes(restored_tree)
        assert vectorscope_ui._editors[gizmo_key].stage == "OUTPUT"
        yield from wait_for(lambda: drawn_output() is not None, f"Output did not redraw after {action}")
    report["output_static_undo_redo"] = True

    warp_node = restored_tree.nodes[NODE_NAME]
    yield from pointer.click_control("warp_tab", warp_node)
    before = pointer.settings(warp_node)
    field = "warp_neutral_protection"
    press_frame = window.scene.frame_current + window.scene.frame_subframe
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo_push(message="Before Neutral Protection drag") == {"FINISHED"}
    edited = yield from pointer.drag_control(field, warp_node, (15, 0))
    assert edited.warp.neutral_protection > before.warp.neutral_protection
    assert keyframes(restored_tree) == {
        warp_node.path_from_id(field): ((press_frame, edited.warp.neutral_protection),),
    }
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo() == {"FINISHED"}
    restored_tree = bpy.data.node_groups[TREE_NAME]
    warp_node = restored_tree.nodes[NODE_NAME]
    assert pointer.settings(warp_node) == before
    assert not keyframes(restored_tree)
    assert vectorscope_ui._editors[gizmo_key].stage == "WARP"
    report["warp_neutral_protection_autokey_undo"] = True

    positive = np.array(pointer.control_point("warp_midpoint", warp_node))
    # A different anchor may change after selection but before the first
    # movement. Even an explicit zero differs from its previously unset RNA.
    neighbor = "warp_radial_hue_offset_3"
    assert not warp_node.is_property_set(neighbor)
    for value, control in ((0., "warp_midpoint"), (7., "warp_field")):
        if control == "warp_midpoint":
            start = positive
        else:
            x, y, width, height = pointer.box()["warp_sliders"]["radial_density"]
            start = np.array((x + .5 * width, y + .5 * height))
        yield from pointer.press_at(tuple(start), control, warp_node)
        assert vectorscope_ui._interaction.drags[window.as_pointer()].token is None
        setattr(warp_node, neighbor, value)
        external = pointer.settings(warp_node)
        end = tuple(start + (12., 0.))
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        assert window.as_pointer() not in vectorscope_ui._interaction.drags
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        assert pointer.settings(warp_node) == external
        assert warp_node.is_property_set(neighbor) and getattr(warp_node, neighbor) == value
        assert not keyframes(restored_tree)
        warp_node.property_unset(neighbor)
    assert pointer.settings(warp_node) == before
    x, y, width, height = pointer.box()["scope"]
    offset = positive - np.array([x + width / 2, y + height / 2])
    # Request a point outside the transition sector to check its clamp.
    delta = .65 * np.array((-offset[1], offset[0])) - .45 * offset
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo_push(message="Before Warp midpoint drag") == {"FINISHED"}
    yield from pointer.press_at(tuple(positive), "warp_midpoint", warp_node)
    fields = [f"warp_{field}_{index}"
              for field in ("radial_density", "radial_hue_offset",
                            "midpoint_density", "midpoint_hue")
              for index in range(6)]
    before_values = {field: getattr(warp_node, field) for field in fields}
    before_properties = {field: warp_node.is_property_set(field) for field in fields}
    end = tuple(positive + delta)
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    projected = pointer.settings(warp_node).warp
    assert projected.midpoint_hue[0] == 90.
    assert projected.radial_hue_offset == before.warp.radial_hue_offset
    assert projected.radial_density == before.warp.radial_density
    changed_anchors = {
        index for index in range(6)
        if any(getattr(warp_node, f"warp_{field}_{index}") != before_values[
                f"warp_{field}_{index}"]
               for field in ("radial_density", "radial_hue_offset",
                             "midpoint_density", "midpoint_hue"))
    }
    assert changed_anchors == {0}, changed_anchors
    for index in range(1, 6):
        for field in ("radial_density", "radial_hue_offset",
                      "midpoint_density", "midpoint_hue"):
            name = f"warp_{field}_{index}"
            assert getattr(warp_node, name) == before_values[name], (name, projected)
            assert warp_node.is_property_set(name) == before_properties[name], name
    # The same pointer position must restore the same settings regardless of
    # the number of intermediate events. Returning to the grab point also
    # restores originally unset RNA properties before the mouse is released.
    pointer.event_at("MOUSEMOVE", "NOTHING", tuple(positive))
    assert pointer.settings(warp_node) == before
    assert {field: warp_node.is_property_set(field) for field in fields} == before_properties
    for fraction in (.25, .5, .75):
        pointer.event_at("MOUSEMOVE", "NOTHING", tuple(positive + fraction * delta))
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert pointer.settings(warp_node).warp == projected
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    assert pointer.settings(warp_node).warp == projected
    changed_fields = {name for name in fields if getattr(warp_node, name) != before_values[name]}
    assert set(keyframes(restored_tree)) == {warp_node.path_from_id(name) for name in changed_fields}
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.ed.undo() == {"FINISHED"}
    restored_tree = bpy.data.node_groups[TREE_NAME]
    assert pointer.settings(restored_tree.nodes[NODE_NAME]) == before
    assert not keyframes(restored_tree)
    report["warp_midpoint_clamp_undo"] = True
    yield from exercise_stack_output(restored_tree)


def exercise_stack_output(restored_tree):
    # Undo defers kernel recovery. New nodes acquire their sockets once it finishes.
    yield from wait_for(lambda: not nodes._lifecycle.reset_pending, "Warp undo did not finish recovery")
    local = restored_tree.nodes[NODE_NAME]
    source_socket = local.inputs["Color"].links[0].from_socket
    stack = nodes.create_stack_node(restored_tree)
    restored_tree.links.new(source_socket, stack.inputs["Color"])
    select(restored_tree, stack)
    yield from wait_for(lambda: drawn_output() is not None, "Empty Stack did not draw its own Output")
    assert "linear_tab" not in pointer.box()
    point = pointer.control_point("shared_limit", stack)
    yield from pointer.press_at(point, "shared_limit", stack)
    end = tuple(np.add(point, output_delta(stack, "shared_limit", .5)))
    pointer.event_at("MOUSEMOVE", "NOTHING", end)
    assert stack.shared_limit > 1. and local.shared_limit == 1.
    assert state().status == "updating", "Stack edit left old Output marked current"
    pointer.event_at("ESC", "PRESS", end)
    pointer.event_at("ESC", "RELEASE", end)
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    assert stack.shared_limit == 1. and not stack.is_property_set("shared_limit")
    assert not keyframes(restored_tree)
    yield from wait_for(lambda: drawn_output() is not None, "Stack Output did not recover after cancellation")
    select(restored_tree, local)
    restored_tree.nodes.remove(stack)
    report["output_stack_drag"] = True


def exercise_animated_frame_cancel():
    initial, destination = (0.30, 0.34), (0.32, 0.31)
    for frame, (source_x, source_y) in ((27, initial), (28, destination)):
        scene.frame_set(frame)
        grade.source_x, grade.source_y = source_x, source_y
        assert grade.keyframe_insert(data_path="source_x", frame=frame)
        assert grade.keyframe_insert(data_path="source_y", frame=frame)
    animated_keys = keyframes(tree)
    scene.frame_set(27)
    yield from wait_for(
        lambda: pointer.peak() is not None,
        "Animated frame 27 did not produce a current vectorscope",
    )
    window_key = window.as_pointer()
    animated_start = (grade.source_x, grade.source_y)
    assert np.allclose(animated_start, initial, rtol=0, atol=1e-6), animated_start
    pushed_undo = []
    push_undo = nodes._push_gesture_undo

    def record_undo(key):
        pushed_undo.append(key)
        return push_undo(key)

    nodes._push_gesture_undo = record_undo
    try:
        yield from pointer.press()
        pointer.event("MOUSEMOVE", "NOTHING", (24, 20))
        yield from wait_for(
            lambda: nodes._gesture_token(window_key) is not None
            and (grade.source_x, grade.source_y) != animated_start,
            "Animated source-white drag did not activate before the frame switch",
        )
        scene.frame_set(28)
        yield from wait_for(
            lambda: nodes._gesture_token(window_key) is None and pointer.peak() is not None,
            "Frame change did not cancel the drag and refresh the scope",
        )
        assert window_key not in vectorscope_ui._interaction.drags
        pointer.event("LEFTMOUSE", "RELEASE", (24, 20))
        yield .1
        animated_end = (grade.source_x, grade.source_y)
        assert np.allclose(animated_end, destination, rtol=0, atol=1e-6), animated_end
        assert keyframes(tree) == animated_keys, (
            "Frame-change cancellation changed existing Auto Key curves",
            animated_keys, keyframes(tree),
        )
        assert pushed_undo == [], pushed_undo
        report["animated_destination_preserved"] = True
    finally:
        nodes._push_gesture_undo = push_undo


def scenario():
    checkpoint("enable vectorscope")
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.perceptual_grade.toggle_vectorscope() == {"FINISHED"}

    yield from wait_for(lambda: current(RED), "Direct Image input did not plot red")
    initial_state, initial = snapshot()
    assert_solid_trace(initial_state, final_pixel(RED))
    checkpoint("draw additive trace into framebuffer")
    check_additive_trace_pixels()
    assert np.sum(initial) > 0.0, "The direct Image input produced an empty plot"
    report["initial_shape"] = list(initial.shape)
    report["direct_image_visible"] = True
    report["direct_sampling_avoids_helper"] = report.get("helper_jobs", 0) == 0
    assert report["direct_sampling_avoids_helper"], "Direct Image sampling started a helper job"

    # Stable names, dimensions and sampling settings can refer to a new Image ID.
    original_name = image.name
    image.name = "Old vectorscope source"
    replacement = bpy.data.images.new(
        original_name, width=WIDTH, height=HEIGHT, alpha=True, float_buffer=True,
    )
    replacement.colorspace_settings.name = image.colorspace_settings.name
    replacement.alpha_mode = image.alpha_mode
    replacement.pixels.foreach_set(np.tile(np.asarray(GREEN, dtype=np.float32), WIDTH * HEIGHT))
    replacement.update()
    source.image = replacement
    yield from wait_for(lambda: current(GREEN), "Same-name Image replacement kept old pixels")
    source.image = image
    bpy.data.images.remove(replacement)
    image.name = original_name
    yield from wait_for(lambda: current(RED), "Restoring the original Image kept replaced pixels")

    checkpoint("native Linear and Tone Gizmo controls")
    yield from exercise_gizmo_controls()

    grade.exposure = -6.0
    yield from wait_for(lambda: current(RED), "Linear exposure did not move the red peak")
    exposed_state, exposed = snapshot()
    assert_solid_trace(exposed_state, final_pixel(RED))
    report["linear_edit_refreshed"] = not np.array_equal(initial, exposed)
    assert report["linear_edit_refreshed"]
    grade.exposure = 0.0
    yield from wait_for(lambda: current(RED), "Restoring exposure did not refresh the plot")
    yield from exercise_mixed_trace(initial)

    paint(GREEN)
    yield from wait_for(lambda: current(GREEN), "Image pixel edit did not move the peak to green")
    report["image_pixels_refreshed"] = True
    _, unprocessed = snapshot()
    checkpoint("spatial image pixel refresh")
    paint_grid()
    yield from wait_for(lambda: changed(unprocessed),
                        "Spatially varying Image edit did not refresh the plot")
    _, spatial = snapshot()

    tree.links.remove(next(link for link in tree.links
                           if link.to_socket == grade.inputs["Color"]))
    transform = tree.nodes.new("CompositorNodeTransform")
    transform.inputs["X"].default_value = 9.0
    transform.inputs["Scale"].default_value = 0.82
    tree.links.new(source.outputs["Image"], transform.inputs["Image"])
    tree.links.new(transform.outputs["Image"], grade.inputs["Color"])
    yield from wait_for(lambda: changed(spatial),
                        "Processed Compositor input did not produce a changed current plot")
    _, processed = snapshot()
    report["processed_input_visible"] = bool(np.count_nonzero(processed) > 1)
    assert report["processed_input_visible"], "Transform should interpolate the image edges"
    report["processed_input_uses_helper"] = report.get("helper_jobs", 0) > 0
    assert report["processed_input_uses_helper"], "Processed input skipped evaluation capture"
    helper_jobs = report["helper_jobs"]
    grade.exposure = 1.0
    yield from wait_for(lambda: changed(processed), "Processed input Linear edit did not refresh")
    assert report["helper_jobs"] == helper_jobs, "Processed input Linear edit started a capture"
    _, exposed = snapshot()
    transform.inputs["Scale"].default_value = 0.53
    yield from wait_for(lambda: changed(exposed), "Upstream Color edit did not refresh the plot")
    assert report["helper_jobs"] > helper_jobs, "Upstream Color edit reused stale samples"
    grade.exposure = 0.0

    bpy.app.handlers.frame_change_post.append(image_frame)
    checkpoint("playback refresh")
    playback(True)
    deadline = clock.now() + 1.25
    saw_updating = False
    while clock.now() < deadline:
        assert window.screen.is_animation_playing, "Timeline playback stopped unexpectedly"
        report["playback_frames"].append(int(scene.frame_current))
        displayed, density = snapshot()
        assert displayed.status in {"updating", "current"}, displayed
        assert np.any(density > 0.0), "Playback discarded the last complete plot"
        saw_updating |= displayed.status == "updating"
        yield 0.03
    playback(False)
    stopped_frame = int(scene.frame_current)
    report["retained_complete_during_updates"] = saw_updating

    expected = GREEN if stopped_frame % 2 else BLUE
    yield from wait_for(lambda: current(expected),
                        "Playback did not publish the latest stopped-frame plot")
    report["latest_frame_published"] = True
    assert_solid_trace(state(), final_pixel(expected))
    report["stopped_frame"] = stopped_frame
    checkpoint("native compositor gestures")
    yield from exercise_drags()


sequence = scenario()
started = clock.now()


def request_quit():
    with bpy.context.temp_override(window=window):
        assert bpy.ops.wm.quit_blender("EXEC_DEFAULT") == {"FINISHED"}
    return None


def advance():
    try:
        assert clock.now() - started < 285.0, "Vectorscope acceptance exceeded its budget"
        return clock.advance(sequence)
    except StopIteration:
        pointer.close()
        cleanup()
        report["passed"] = True
        checkpoint("passed")
        bpy.app.timers.register(request_quit, first_interval=0.1, persistent=True)
        return None
    except BaseException:
        report["error"] = traceback.format_exc()
        report["pointer_trace"] = pointer.diagnostics()
        try:
            pointer.close()
            cleanup()
        except BaseException as error:
            report["cleanup_error"] = str(error)
        checkpoint("failed")
        print(report["error"], flush=True)
        os._exit(1)


bpy.app.timers.register(advance, first_interval=0.2, persistent=True)
