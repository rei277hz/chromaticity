"""Record native Blender source-white gestures and their viewport pixel receipts."""

from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import addon_utils
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector


SPACE = "Linear Rec.2020"
SIZE = (3840, 2160)
REQUEST_ID = 1
CALIBRATION_REQUEST_ID = 2
DRAG_OFFSETS = (
    (-.20, -.07), (-.14, .14), (.06, .22), (.22, .16),
    (.24, -.05), (.12, -.22), (-.09, -.24), (-.24, -.19),
)
FINAL_OFFSET = (.27, .25)


def _wait(condition, description, timeout=45., interval=.01):
    deadline = time.monotonic() + timeout
    while not (result := condition()):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {description}")
        yield interval
    return result


def _sleep_until(deadline):
    while (remaining := (deadline - time.perf_counter_ns()) / 1e9) > 0:
        yield min(.01, remaining)


def _window_region(area):
    return next(region for region in area.regions if region.type == "WINDOW")


def _make_fixture(window, viewport, editor, nodes, path, *, size=SIZE):
    scene = window.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.use_compositing = False
    scene.eevee.taa_samples = 1
    scene.eevee.taa_render_samples = 1
    scene.eevee.use_taa_reprojection = False
    scene.render.dither_intensity = 0.
    scene.render.filter_size = .01
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.
    scene.view_settings.gamma = 1.
    if hasattr(scene.view_settings, "use_white_balance"):
        scene.view_settings.use_white_balance = False
    for obj in tuple(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    plane_height = 4. * size[1] / size[0]
    half_height = plane_height / 2.
    mesh = bpy.data.meshes.new("Source white benchmark plane")
    mesh.from_pydata([(-2., -half_height, 0.), (2., -half_height, 0.),
                      (2., half_height, 0.), (-2., half_height, 0.)], [], [(0, 1, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new()
    for loop, value in zip(uv.data, ((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
        loop.uv = value
    obj = bpy.data.objects.new("Source white benchmark plane", mesh)
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.name = SPACE
    image.use_half_precision = False
    if tuple(image.size) != size or image.source != "FILE" or not image.is_float:
        raise ValueError(f"Expected a static float {size[0]}x{size[1]} EXR, got {tuple(image.size)}")

    material = bpy.data.materials.new("Source white benchmark material")
    material.use_nodes = True
    mesh.materials.append(material)
    tree = material.node_tree
    tree.nodes.clear()
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    texture = tree.nodes.new("ShaderNodeTexImage")
    grade = nodes.create_node(tree)
    grade.pg_grade = nodes._make_grade()
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    for node, x in zip((coordinates, texture, grade, emission, output), (-600, -360, -60, 210, 440)):
        node.location.x = x
        node.select = node == grade
    tree.nodes.active = grade
    texture.image = image
    texture.interpolation = "Closest"
    tree.links.new(coordinates.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], grade.inputs["Color"])
    tree.links.new(grade.outputs["Color"], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], output.inputs["Surface"])

    editor.ui_type = nodes.SHADER_TREE
    editor.spaces.active.node_tree = tree
    editor.spaces.active.shader_type = "OBJECT"
    editor.spaces.active.show_region_ui = False
    editor.spaces.active.show_region_toolbar = False
    space = viewport.spaces.active
    space.overlay.show_overlays = False
    space.show_gizmo = False
    space.show_region_ui = False
    space.show_region_toolbar = False
    space.region_3d.view_perspective = "ORTHO"
    space.region_3d.view_rotation = Quaternion((1., 0., 0., 0.))
    space.region_3d.view_location = (0., 0., 0.)
    space.region_3d.view_distance = 6.
    space.shading.type = "MATERIAL"
    return grade, plane_height


def _capture_points(window, viewport, plane_height, centers):
    region = _window_region(viewport)
    region_3d = viewport.spaces.active.region_3d
    projected = [location_3d_to_region_2d(
        region, region_3d, Vector((4. * (x / SIZE[0] - .5), plane_height * (y / SIZE[1] - .5), 0.)),
    ) for x, y in centers]
    if any(point is None or not (5 < point.x < region.width - 5
                                 and 5 < point.y < region.height - 5) for point in projected):
        raise RuntimeError(f"Source swatches fall outside the Material Preview: {projected}")
    return [[round(region.x + point.x), window.height - 1 - round(region.y + point.y)]
            for point in projected]


def _capture_request(path, request_id, points, enabled=True):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"enabled": enabled, "request_id": request_id, "points": points}),
                         encoding="utf8")
    temporary.replace(path)


class _CaptureReader:
    def __init__(self, path):
        self.path = path
        self.position = 0

    def read(self):
        try:
            source = self.path.open(encoding="utf8")
        except FileNotFoundError:
            return
        with source:
            source.seek(self.position)
            while line := source.readline():
                if not line.endswith("\n"):
                    break
                self.position = source.tell()
                yield json.loads(line)


def _is_fixture_palette(colors):
    ramp = tuple(map(sum, colors[:8]))
    return (len(colors) == 9 and ramp[-1] - ramp[0] > 200
            and all(first < second for first, second in zip(ramp, ramp[1:])))


def _stable_pixels(reader, request_id, after_ns):
    evidence = []

    def stable():
        for capture in reader.read():
            if capture["request_id"] != request_id or capture["start_ns"] < after_ns:
                continue
            observed = capture["observed"]
            if not _is_fixture_palette(observed):
                evidence.clear()
                continue
            if evidence and evidence[-1]["observed"] != observed:
                evidence.clear()
            evidence.append(capture)
            if len(evidence) >= 3 and capture["start_ns"] - evidence[0]["start_ns"] >= 20_000_000:
                return evidence
        return None

    return (yield from _wait(stable, f"stable Material Preview pixels for capture {request_id}"))


def _native_event(window, kind, value, point, *, events=None, requested_ns=None):
    stamp = time.perf_counter_ns()
    if events is not None:
        events.append({"type": kind, "value": value, "point": point, "time_ns": stamp,
                       "requested_ns": stamp if requested_ns is None else requested_ns})
    window.event_simulate(type=kind, value=value, x=point[0], y=point[1])
    return stamp


def run(config, report):
    from tools.perceptual_grade.reports.preview_fps_source import calibration_centers
    from tools.perceptual_grade.reports.white_drag_timing_probes import collect_probes

    options = config["white_drag"]
    mode = options["mode"]
    native = mode in {"drag", "trace"}
    scope_open = native or mode == "replay_scope"
    if mode not in {"drag", "trace", "replay", "replay_scope"} or tuple(options["source_size"]) != SIZE:
        raise ValueError(f"Invalid white-drag options {options}")
    duration_ns = round(config["drag_duration"] * 1e9)
    interval_ns = round(config["interval_ms"] * 1e6)
    if duration_ns <= 0 or interval_ns <= 0:
        raise ValueError("White drag duration and input interval must be positive")
    request_path = Path(config["capture_request"])
    capture_reader = _CaptureReader(Path(config["capture_trace"]))
    report["white_drag"] = result = {"mode": mode, "input_events": [], "accepted": [],
                                     "published": [], "spans": [], "palettes": {}, "calibrations": {}}

    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.edit.use_global_undo = True
    if bpy.ops.wm.set_working_color_space(working_space=SPACE) != {"FINISHED"}:
        raise RuntimeError(f"Could not set the {SPACE} working space")
    bpy.context.preferences.extensions.repos.new(
        name="Perceptual Grade white drag benchmark", module="pg_white_drag",
        custom_directory=config["repository"],
    )
    extension = importlib.import_module("bl_ext.pg_white_drag.perceptual_grade")
    errors = []
    if addon_utils.enable(extension.__name__, default_set=False,
                          handle_error=errors.append) is not extension or errors:
        raise RuntimeError(f"Could not enable installed Grade: {errors}")
    nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
    yield from _wait(lambda: nodes._scheduler.phase == "ready" and not nodes._lifecycle.reset_pending,
                     "installed Grade startup")
    if nodes._working_space() != SPACE:
        raise RuntimeError(f"Unexpected working space {nodes._working_space()}")
    window = bpy.context.window_manager.windows[0]
    _native_event(window, "ESC", "PRESS", (20, 20))
    _native_event(window, "ESC", "RELEASE", (20, 20))
    workspace = bpy.data.workspaces.get("Shading")
    if workspace is None:
        raise RuntimeError("Factory Blender has no Shading workspace")
    window.workspace = workspace
    yield from _wait(lambda: window.workspace == workspace, "Shading workspace")
    viewport = max((area for area in window.screen.areas if area.type == "VIEW_3D"),
                   key=lambda area: area.width * area.height)
    editor = max((area for area in window.screen.areas if area.type == "NODE_EDITOR"),
                 key=lambda area: area.width * area.height)
    # Switching workspaces can start shader compilation. Until publication is
    # admitted, a newly created Grade may have no Color sockets to link.
    yield from _wait(lambda: not nodes._grade_resources.gate.blocked(),
                     "shader compilation before building the fixture", timeout=60.)
    grade, plane_height = _make_fixture(window, viewport, editor, nodes, options["source_path"])
    editor_region = _window_region(editor)
    viewport_region = _window_region(viewport)
    ui = nodes.vectorscope_ui
    key = ui.editor.key(window, editor)
    window_key = window.as_pointer()
    owner = grade.pg_grade
    controls = nodes._linear_controls(owner)
    original_changed = nodes._linear_changed

    gpu.init()
    report["environment"] = {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "gpu": {"backend": gpu.platform.backend_type_get(), "renderer": gpu.platform.renderer_get(),
                "vendor": gpu.platform.vendor_get(), "version": gpu.platform.version_get()},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }
    result.update(workspace=workspace.name, viewport_shading=viewport.spaces.active.shading.type,
                  viewport_region=[viewport_region.x, viewport_region.y,
                                   viewport_region.width, viewport_region.height],
                  window_size=[window.width, window.height], source_size=list(SIZE), working_space=SPACE,
                  input_interval_ns=interval_ns)

    def signature():
        value = nodes._settings_signature_for(grade)
        if value is None:
            raise RuntimeError("Could not observe the authored Grade settings")
        return value

    def current(wanted):
        state = nodes._record_for(grade)["state"]
        if state.error:
            raise RuntimeError(f"Grade failed: {state.error}")
        return signature() == wanted and nodes._node_kernel_current(grade)

    def observe_xy():
        return float(controls.source_x), float(controls.source_y)

    def apply_xy(xy):
        if observe_xy() != tuple(xy):
            with nodes._suspend(controls):
                controls.source_x, controls.source_y = xy
            nodes._linear_changed(controls, bpy.context)

    def scope_current():
        with bpy.context.temp_override(window=window, area=editor, region=editor_region):
            state = ui.display_state(bpy.context)
        return state is not None and state.status == "current" and state.rgba is not None

    def toggle_scope():
        with bpy.context.temp_override(window=window, area=editor, region=editor_region):
            if bpy.ops.perceptual_grade.toggle_vectorscope() != {"FINISHED"}:
                raise RuntimeError("Could not toggle the installed Grade Gizmo")

    def check_scope():
        visible = key in ui._editors
        if visible != scope_open or (visible and ui._editors[key].stage != "LINEAR"):
            raise RuntimeError(f"Unexpected Linear Gizmo visibility during {mode}")
        return visible

    yield from _wait(lambda: current(signature()), "the initial Grade kernel")
    if scope_open:
        # The material scope uses the viewport where the native pointer was last seen.
        region_center = (viewport_region.x + viewport_region.width // 2,
                         viewport_region.y + viewport_region.height // 2)
        yield from _wait(lambda: nodes._gesture_observer_token(window_key) is not None,
                         "the native Grade gesture observer")
        _native_event(window, "MOUSEMOVE", "NOTHING", region_center)
        yield .1
        toggle_scope()
        yield from _wait(scope_current, "the initial Linear Gizmo scope")
    yield from _sleep_until(time.perf_counter_ns() + round(config["warmup"] * 1e9))

    result["scope_open"] = check_scope()
    points = _capture_points(window, viewport, plane_height, calibration_centers(*SIZE))
    result.update(capture_points=points, request_id=REQUEST_ID, initial_signature=signature())
    baseline_xy = observe_xy()
    baseline_settings = nodes._raw_grade_settings(owner, SPACE)
    if grade.mute or grade.pg_use_bake:
        raise RuntimeError("The benchmark requires the live connected Grade output")
    _capture_request(request_path, REQUEST_ID, points)
    initial = yield from _stable_pixels(capture_reader, REQUEST_ID, time.perf_counter_ns())
    result["palettes"][result["initial_signature"]] = initial[-1]["observed"]
    result["calibrations"][result["initial_signature"]] = initial

    if native:
        layout = ui.editor.layout(editor, editor_region, ui._editors[key])
        if layout is None:
            raise RuntimeError("A visible Linear Gizmo layout is required")
        x, y, side, *_ = layout["scope"]
        origin = (round(editor_region.x + x + side / 2), round(editor_region.y + y + side / 2))
        _native_event(window, "MOUSEMOVE", "NOTHING", origin)
        yield .04
        _native_event(window, "LEFTMOUSE", "PRESS", origin)

        def pressed():
            drag = ui._interaction.drags.get(window_key)
            return drag is not None and drag.mode == "scope" and drag.white is not None

        yield from _wait(pressed, "native scope press to select source white", timeout=8.)
        result["scope_rect"] = [x, y, side]

    last_accepted_xy = baseline_xy

    def observed_changed(settings, context):
        nonlocal last_accepted_xy
        accepted_ns = time.perf_counter_ns()
        if settings == controls and (xy := observe_xy()) != last_accepted_xy:
            result["accepted"].append({"time_ns": accepted_ns, "signature": signature(), "xy": xy,
                                       "offset_ns": accepted_ns - result["started_ns"]})
            last_accepted_xy = xy
        return original_changed(settings, context)

    def move(offset, *, requested_ns=None):
        point = (origin[0] + round(offset[0] * side), origin[1] + round(offset[1] * side))
        _native_event(window, "MOUSEMOVE", "NOTHING", point,
                      events=result["input_events"], requested_ns=requested_ns)
        return point

    replay_token = None
    with collect_probes(nodes, grade, detailed=mode != "drag") as probes:
        nodes._linear_changed = observed_changed
        try:
            started_ns = result["started_ns"] = time.perf_counter_ns()
            deadline = result["ended_ns"] = started_ns + duration_ns
            if native:
                cursor = 0
                next_input = started_ns
                while (now := time.perf_counter_ns()) < deadline:
                    if now < next_input:
                        yield min((next_input - now) / 1e9, .005)
                        continue
                    move(DRAG_OFFSETS[cursor % len(DRAG_OFFSETS)], requested_ns=next_input)
                    cursor += 1
                    next_input = max(next_input + interval_ns, now + interval_ns)
                    yield .001
                accept_count = len(result["accepted"])
                final_point = move(FINAL_OFFSET)
                yield from _wait(lambda: len(result["accepted"]) > accept_count,
                                 "the final native source-white setting")
                result["release_ns"] = _native_event(window, "LEFTMOUSE", "RELEASE", final_point)
                yield from _wait(lambda: window_key not in ui._interaction.drags,
                                 "native Gizmo release")
            else:
                trajectory = options["trajectory"]
                if len(trajectory) < 2:
                    raise ValueError("Direct replay requires measured and final source-white settings")
                replay_token = nodes._begin_gizmo_gesture(window_key, grade, ("source_x", "source_y"))
                if replay_token is None:
                    raise RuntimeError("Could not begin the source-white gesture for replay")

                # Blender may resume a timer late. Submit every due edit in order
                # so both replays use the same inputs even when redraws stall.
                for event in trajectory:
                    target = started_ns + event["offset_ns"]
                    yield from _sleep_until(target)
                    result["input_events"].append({"type": "REPLAY", "xy": event["xy"],
                                                   "requested_ns": target,
                                                   "time_ns": time.perf_counter_ns()})
                    if not nodes._edit_gizmo_gesture(window_key, replay_token, grade, event["xy"]):
                        raise RuntimeError("Could not replay an accepted source-white setting")
                result["release_ns"] = time.perf_counter_ns()
                if not nodes._end_color_gesture(window_key, replay_token, grade):
                    raise RuntimeError("Could not finish the replayed source-white gesture")
                replay_token = None

            final_signature = result["final_signature"] = signature()
            if not result["accepted"] or final_signature == result["initial_signature"]:
                raise RuntimeError("Source-white workload did not finish at an edited Grade")
            final_settings = nodes._raw_grade_settings(owner, SPACE)
            expected = replace(baseline_settings, linear=replace(
                baseline_settings.linear, source_xy=final_settings.linear.source_xy,
            ))
            if final_settings != expected or grade.pg_grade != owner or grade.mute or grade.pg_use_bake:
                raise RuntimeError("The gesture changed Grade settings or output beyond source white")
            yield from _wait(lambda: current(final_signature), "the final edited Grade kernel")
            final_pixels_after = time.perf_counter_ns() + 200_000_000
            final = yield from _stable_pixels(capture_reader, REQUEST_ID, final_pixels_after)
        finally:
            nodes._linear_changed = original_changed
            if replay_token is not None:
                nodes._cancel_color_gesture(window_key, replay_token, restore=False)
            result["published"] = [{**record, "time_ns": record["ns"]}
                                   for record in probes.publications]
            result["spans"] = list(probes.spans)

    if check_scope():
        toggle_scope()
    _capture_request(request_path, CALIBRATION_REQUEST_ID, points)
    whites_by_signature = {event["signature"]: event["xy"] for event in result["accepted"]}
    published_signatures = dict.fromkeys(event["signature"] for event in result["published"])
    for wanted in (*published_signatures, final_signature):
        if wanted in result["palettes"]:
            continue
        if wanted not in whites_by_signature:
            raise RuntimeError(f"Grade publication has no authored white-point receipt: {wanted}")
        apply_xy(whites_by_signature[wanted])
        if signature() != wanted:
            raise RuntimeError(f"Could not recreate authored source white {wanted}")
        yield from _wait(lambda: current(wanted), f"calibration kernel {wanted}")
        after_ns = time.perf_counter_ns() + 200_000_000
        evidence = yield from _stable_pixels(capture_reader, CALIBRATION_REQUEST_ID, after_ns)
        result["palettes"][wanted] = evidence[-1]["observed"]
        result["calibrations"][wanted] = evidence
    result["final_capture"] = final[-1]
    if (final[-1]["observed"] != result["palettes"][final_signature]
            or final[-1]["observed"] == initial[-1]["observed"]):
        raise RuntimeError("Final preview pixels did not reproduce the final authored Grade calibration")
    _capture_request(request_path, CALIBRATION_REQUEST_ID, points, enabled=False)


def main():
    config = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
    sys.path[:0] = config.get("import_paths", ())
    destination = Path(config["report"])
    report = {"completed": False}
    steps = run(config, report)
    deadline = time.monotonic() + config["timeout"]

    def advance():
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("White drag benchmark exceeded the session deadline")
            return max(0., next(steps))
        except StopIteration:
            report["completed"] = True
        except BaseException as error:
            steps.close()
            report.update(error=str(error), traceback=traceback.format_exc())
            print("PG_WHITE_DRAG", report["error"], report["traceback"], flush=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(destination)
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(advance, first_interval=.05)


if __name__ == "__main__":
    main()
