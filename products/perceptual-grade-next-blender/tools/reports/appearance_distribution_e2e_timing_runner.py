"""Run a fresh Appearance Distribution update in the installed Blender add-on."""

import addon_utils
import importlib
import json
from pathlib import Path
import sys
import time
import traceback

import bpy
import gpu
import numpy as np


CONFIG = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
REPORT_PATH = Path(CONFIG["report"])
_ACTIVE = None
_FINISHED = False
_SAMPLES = []
_ITERATION = 0
_FIT_VALUES = []
_REPORT = {
    "schema": 1,
    "completed": False,
    "scenario": {
        "name": CONFIG["scenario"],
        "dependent_stack": CONFIG["with_stack"],
    },
    "blender": bpy.app.version_string,
    "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
    "gpu": {},
    "profile": {
        "warmup_runs": CONFIG["warmup"],
        "measured_runs": CONFIG["iterations"],
    },
    "samples": [],
}


def _write_report(error=None):
    global _FINISHED
    if _FINISHED:
        return None
    _FINISHED = True
    if error is not None:
        _REPORT["error"] = str(error)
        _REPORT["traceback"] = traceback.format_exc()
    _REPORT["samples"] = _SAMPLES
    _REPORT["completed"] = error is None
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(_REPORT, indent=2, allow_nan=False) + "\n",
                           encoding="utf8")
    if error is not None:
        print("PG_APPEARANCE_E2E", _REPORT["error"], _REPORT["traceback"],
              file=sys.stderr, flush=True)

    window = bpy.context.window

    def quit_blender():
        if window is not None:
            with bpy.context.temp_override(window=window):
                bpy.ops.wm.quit_blender("EXEC_DEFAULT")
                window.event_simulate(type="MOUSEMOVE", value="NOTHING", x=640, y=480)
        import os
        os._exit(1 if error is not None else 0)

    bpy.app.timers.register(quit_blender, first_interval=0.1, persistent=True)
    return None


def _create_scene(nodes):
    scene = bpy.context.scene
    engine_ids = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    engine = next((name for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
                  if name in engine_ids), None)
    if engine is None:
        raise RuntimeError("EEVEE is unavailable")
    scene.render.engine = engine
    scene.render.resolution_x, scene.render.resolution_y = 96, 64
    scene.render.resolution_percentage = 100
    scene.render.use_compositing = False
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"

    mesh = bpy.data.meshes.new("Appearance timing source mesh")
    mesh.from_pydata(((-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)), (), ((0, 1, 2, 3),))
    uv = mesh.uv_layers.new(name="Appearance timing UV")
    for item, coordinate in zip(uv.uv, ((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
        item.vector = coordinate
    mesh.update()
    obj = bpy.data.objects.new("Appearance timing source", mesh)
    scene.collection.objects.link(obj)

    material = bpy.data.materials.new("Appearance timing material")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    rows, columns = np.mgrid[0:64, 0:96]
    x = columns.astype(np.float32) / 95.
    y = rows.astype(np.float32) / 63.
    blue = np.mod(0.17 + 0.43 * x + 0.51 * y, 1.)
    pixels = np.stack((0.01 + 1.25 * x, 0.015 + 1.1 * y, 0.02 + 1.2 * blue,
                       np.ones_like(x)), axis=-1).astype(np.float32)
    image = bpy.data.images.new("Appearance timing source image", 96, 64,
                                alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "CHANNEL_PACKED"
    image.pixels.foreach_set(pixels.reshape(-1))
    image.update()
    coordinates = tree.nodes.new("ShaderNodeUVMap")
    coordinates.uv_map = uv.name
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture.interpolation = "Closest"
    grade = nodes.create_node(tree)
    grade.pg_grade = nodes._make_grade()
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(coordinates.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], grade.inputs["Color"])
    tree.links.new(texture.outputs["Alpha"], grade.inputs["Alpha"])
    tree.links.new(grade.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(shader.outputs[0], output.inputs["Surface"])
    obj.data.materials.append(material)

    camera_data = bpy.data.cameras.new("Appearance timing camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 5.
    camera = bpy.data.objects.new("Appearance timing camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (0., 0., 5.)
    scene.camera = camera
    return scene, obj, tree, grade, image


def _add_dependent_stack(nodes, scene, grade, image):
    mesh = bpy.data.meshes.new("Appearance timing Stack mesh")
    mesh.from_pydata(
        ((-0.38, -0.38, 0), (0.38, -0.38, 0),
         (0.38, 0.38, 0), (-0.38, 0.38, 0)), (), ((0, 1, 2, 3),),
    )
    uv = mesh.uv_layers.new(name="Appearance timing Stack UV")
    for item, coordinate in zip(uv.uv, ((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
        item.vector = coordinate
    mesh.update()
    obj = bpy.data.objects.new("Appearance timing dependent Stack", mesh)
    obj.location = (1.1, 0., 0.1)
    scene.collection.objects.link(obj)

    material = bpy.data.materials.new("Appearance timing dependent Stack material")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    coordinates = tree.nodes.new("ShaderNodeUVMap")
    coordinates.uv_map = uv.name
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture.interpolation = "Closest"
    stack = nodes.create_stack_node(tree)
    stack.pg_stack_entries.add().grade = grade.pg_grade
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(coordinates.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], stack.inputs["Color"])
    tree.links.new(texture.outputs["Alpha"], stack.inputs["Alpha"])
    tree.links.new(stack.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(shader.outputs[0], output.inputs["Surface"])
    obj.data.materials.append(material)
    return stack


def _timing_record(stage, started, finished, ticket, metadata):
    if _ACTIVE is None:
        return
    key = ticket.key
    matches_editor = (key == _ACTIVE["editor_key"] if stage == "appearance_preview"
                      else getattr(key, "editor", None) == _ACTIVE["editor_key"])
    if not matches_editor:
        return
    _ACTIVE["runtime_timings"].append({
        "stage": stage,
        "clock": metadata.get("clock"),
        "duration_seconds": max(0., (finished - started) / 1e9),
        "metadata": {
            item: metadata[item]
            for item in ("operation", "capture_generation", "current", "samples",
                         "capture_width", "capture_height", "helper_reused")
            if item in metadata
        },
    })


def _begin_edit(node, runtime, appearance_key, editor_key, fit, measured):
    global _ACTIVE
    old_scope = runtime.displays.get(appearance_key)
    _ACTIVE = {
        "measured": measured,
        "fit": fit,
        "editor_key": editor_key,
        "edit_started_ns": time.perf_counter_ns(),
        "capture_started_ns": None,
        "expected_grade_signature": None,
        "old_scope": old_scope,
        "preview_scope": None,
        "preview_draw_ns": None,
        "exact_scope": None,
        "exact_publish_ns": None,
        "exact_draw_ns": None,
        "capture_jobs": [],
        "runtime_timings": [],
    }
    node.pg_grade.pg_tone.fit = fit
    _ACTIVE["expected_grade_signature"] = runtime.grade_signature(node)


def _install_instrumentation(nodes, ui, display, appearance_scope,
                             node, stack, policy, appearance_key, window, node_area,
                             node_region, editor_key):
    runtime = ui._runtime
    original_create_job = runtime.create_job
    original_start = runtime._start
    original_dispatch = runtime._dispatch
    original_draw_trace = display._draw_trace
    original_timing = runtime.timing
    runtime.timing = _timing_record

    def tracked_start(ticket):
        if _ACTIVE is not None and ticket.key == appearance_key:
            _ACTIVE["capture_started_ns"] = time.perf_counter_ns()
        return original_start(ticket)

    def tracked_create_job(inputs, **kwargs):
        route = inputs["route"]
        if _ACTIVE is not None and route.get("scope_capture") == "appearance":
            job = {
                "started_ns": time.perf_counter_ns(),
                "capture_signature": route.get("capture_signature"),
                "scope_capture": route.get("scope_capture"),
            }
            _ACTIVE["capture_jobs"].append(job)
        return original_create_job(inputs, **kwargs)

    def tracked_dispatch(key, event, **kwargs):
        effects = original_dispatch(key, event, **kwargs)
        active = _ACTIVE
        if active is None or key != appearance_key:
            return effects
        scope_state = runtime._scope_state(appearance_key)
        expected = active["expected_grade_signature"]
        if (effects.publish_preview and event.kind == "preview_result"
                and scope_state.preview_grade_signature == expected):
            active["preview_scope"] = runtime.preview_displays.get(appearance_key)
        if (effects.publish and event.kind == "capture_result"
                and runtime.displays.get(appearance_key) is kwargs.get("trace")
                and policy.status(scope_state, runtime._revision(appearance_key), True).status
                == "current"):
            active["exact_scope"] = runtime.displays[appearance_key]
            active["exact_publish_ns"] = time.perf_counter_ns()
        return effects

    def tracked_draw_trace(rect, data, key, **kwargs):
        result = original_draw_trace(rect, data, key, **kwargs)
        active = _ACTIVE
        if active is None or key != (editor_key, "appearance"):
            return result
        with bpy.context.temp_override(window=window, area=node_area, region=node_region):
            visible = ui.display_state(bpy.context)
        if visible is None or visible.appearance is None:
            return result
        expected_scope = visible.appearance
        expected_data = appearance_scope.rescale(
            expected_scope, expected_scope.peak_j,
        ).rgba
        if data is not expected_data:
            return result
        signature = runtime._scope_state(appearance_key).preview_grade_signature
        if (visible.appearance_status == "preview"
                and signature == active["expected_grade_signature"]
                and active["preview_draw_ns"] is None):
            active["preview_draw_ns"] = time.perf_counter_ns()
        if (visible.appearance_status == "current"
                and expected_scope is active["exact_scope"]
                and active["exact_draw_ns"] is None):
            active["exact_draw_ns"] = time.perf_counter_ns()
        return result

    runtime.create_job = tracked_create_job
    runtime._start = tracked_start
    runtime._dispatch = tracked_dispatch
    display._draw_trace = tracked_draw_trace
    return (
        (runtime, "create_job", original_create_job),
        (runtime, "_start", original_start),
        (runtime, "_dispatch", original_dispatch),
        (runtime, "timing", original_timing),
        (display, "_draw_trace", original_draw_trace),
    )


def _restore_instrumentation(changes):
    for owner, name, value in changes:
        setattr(owner, name, value)


def _finish_active():
    global _ACTIVE
    active = _ACTIVE
    if not active["measured"]:
        _ACTIVE = None
        return
    if active["preview_draw_ns"] is None:
        raise RuntimeError("Tone Fit edit reached exact draw without a matching preview draw")
    if active["exact_publish_ns"] is None or active["exact_draw_ns"] is None:
        raise RuntimeError("Tone Fit edit did not publish and draw its matching exact trace")
    if not active["capture_jobs"]:
        raise RuntimeError("Tone Fit edit did not start a fresh appearance capture")
    if active["capture_started_ns"] is None:
        raise RuntimeError("Tone Fit edit did not enter the appearance capture task")
    if active["exact_scope"] is active["old_scope"]:
        raise RuntimeError("Tone Fit edit reused the previous exact appearance trace")
    edit_started = active["edit_started_ns"]
    capture_started = active["capture_started_ns"]
    if capture_started < edit_started:
        raise RuntimeError("Fresh appearance capture began before the measured Tone Fit edit")
    capture_job_started = active["capture_jobs"][0]["started_ns"]
    if capture_job_started < capture_started:
        raise RuntimeError("Appearance capture worker started before its capture task")
    exact_publish = active["exact_publish_ns"]
    exact_draw = active["exact_draw_ns"]
    _SAMPLES.append({
        "fit": active["fit"],
        "fresh_appearance_capture": True,
        "appearance_capture_jobs": len(active["capture_jobs"]),
        "edit_to_preview_draw_seconds": (active["preview_draw_ns"] - edit_started) / 1e9,
        "edit_to_exact_publish_seconds": (exact_publish - edit_started) / 1e9,
        "edit_to_exact_draw_seconds": (exact_draw - edit_started) / 1e9,
        "edit_to_appearance_capture_seconds": (capture_started - edit_started) / 1e9,
        "capture_setup_to_job_seconds": max(0., capture_job_started - capture_started) / 1e9,
        "capture_to_exact_publish_seconds": (exact_publish - capture_started) / 1e9,
        "capture_to_exact_draw_seconds": (exact_draw - capture_started) / 1e9,
        "runtime_timings": active["runtime_timings"],
        "capture_jobs": [{
            "capture_signature": job["capture_signature"],
            "started_after_edit": job["started_ns"] >= edit_started,
        } for job in active["capture_jobs"]],
    })
    _ACTIVE = None


def _fit_values(node, count):
    prop = node.pg_grade.pg_tone.bl_rna.properties["fit"]
    minimum, maximum = float(prop.hard_min), float(prop.hard_max)
    if not maximum > minimum:
        raise RuntimeError("Tone Fit property has no usable range")
    initial = float(node.pg_grade.pg_tone.fit)
    candidates = [
        minimum + (maximum - minimum) * (index + 1) / (count * 2 + 3)
        for index in range(count * 2 + 2)
    ]
    values = [value for value in candidates
              if abs(value - initial) > 1e-6]
    if len(values) < count:
        raise RuntimeError("Could not select distinct Tone Fit values for the benchmark")
    return values[:count]


def main():
    global _FIT_VALUES, _ITERATION
    repository = Path(CONFIG["repository"])
    bpy.context.preferences.extensions.repos.new(
        name="Perceptual Grade Appearance timing",
        module="pg_appearance_e2e_timing",
        custom_directory=str(repository),
    )
    extension = importlib.import_module(
        "bl_ext.pg_appearance_e2e_timing.perceptual_grade"
    )
    errors = []
    enabled = addon_utils.enable(extension.__name__, default_set=False,
                                 handle_error=errors.append)
    if enabled is not extension or errors:
        raise RuntimeError("Could not enable the packaged extension: " + repr(errors))
    package = extension.__package__
    nodes = importlib.import_module(package + ".features.grade.host")
    ui = importlib.import_module(package + ".features.vectorscope.ui")
    display = importlib.import_module(package + ".features.vectorscope.display")
    editor = importlib.import_module(package + ".features.vectorscope.editor")
    scope_runtime = importlib.import_module(package + ".features.vectorscope.runtime")
    appearance_scope = importlib.import_module(package + ".features.vectorscope.appearance_scope")
    scope_policy = importlib.import_module(package + ".features.vectorscope.policy.scope")

    gpu.init()
    _REPORT["gpu"] = {
        "backend": gpu.platform.backend_type_get(),
        "renderer": gpu.platform.renderer_get(),
        "vendor": gpu.platform.vendor_get(),
        "version": gpu.platform.version_get(),
    }
    if "llvmpipe" not in _REPORT["gpu"]["renderer"].lower():
        raise RuntimeError("Expected the pinned Mesa llvmpipe software renderer")

    window = bpy.context.window
    workspace = bpy.data.workspaces.get("Shading")
    if window is None or workspace is None:
        raise RuntimeError("The Blender Shading workspace and window are required")
    window.workspace = workspace

    def start_workspace():
        global _FIT_VALUES
        try:
            area_types = {area.type for area in window.screen.areas}
            if not {"NODE_EDITOR", "VIEW_3D"} <= area_types:
                return 0.01
            node_area = next(area for area in window.screen.areas if area.type == "VIEW_3D")
            view_area = next((area for area in window.screen.areas
                              if area is not node_area and area.type not in
                              {"NODE_EDITOR", "VIEW_3D"}), None)
            if view_area is None:
                raise RuntimeError("Shading workspace has no spare area for the capture viewport")
            node_area.type = "NODE_EDITOR"
            node_area.ui_type = nodes.SHADER_TREE
            view_area.type = "VIEW_3D"
            view_area.spaces.active.region_3d.view_perspective = "CAMERA"
            view_area.spaces.active.shading.type = "MATERIAL"
            scene, obj, tree, grade, image = _create_scene(nodes)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            space = node_area.spaces.active
            space.pin = True
            space.shader_type = "OBJECT"
            space.node_tree = tree
            tree.nodes.active = grade
            for item in tree.nodes:
                item.select = item == grade
            region = next(item for item in node_area.regions if item.type == "WINDOW")
            editor_key = editor.key(window, node_area)
            appearance_key = scope_runtime._AppearanceKey(editor_key)
            with bpy.context.temp_override(window=window, area=node_area, region=region):
                if bpy.ops.perceptual_grade.toggle_vectorscope() != {"FINISHED"}:
                    raise RuntimeError("Could not enable the Grade Gizmo")
            ui._editors[editor_key].stage = "TONE"
            stack = None
            if CONFIG["with_stack"]:
                stack = _add_dependent_stack(nodes, scene, grade, image)
            region = next(item for item in node_area.regions if item.type == "WINDOW")
            changes = _install_instrumentation(
                nodes, ui, display, appearance_scope,
                grade, stack, scope_policy, appearance_key,
                window, node_area, region, editor_key,
            )
            runtime = ui._runtime
            fit_values = _fit_values(grade, CONFIG["warmup"] + CONFIG["iterations"])
            _FIT_VALUES = fit_values
            context = {"scene": scene, "node": grade, "stack": stack,
                       "node_area": node_area, "region": region,
                       "runtime": runtime, "appearance_key": appearance_key,
                       "instrumentation": changes, "started": time.monotonic()}
            bpy.app.timers.register(lambda: advance(context), first_interval=0.1)
        except BaseException as error:
            _write_report(error)
        return None

    def advance(context):
        global _ITERATION
        try:
            if _FINISHED:
                return None
            if time.monotonic() - context["started"] > CONFIG.get("timeout", 600.):
                raise TimeoutError("Appearance Distribution benchmark exceeded its deadline")
            runtime = context["runtime"]
            grade = context["node"]
            stack = context["stack"]
            node_area = context["node_area"]
            region = context["region"]
            with bpy.context.temp_override(
                    window=bpy.context.window, area=node_area, region=region):
                visible = ui.display_state(bpy.context)
            if visible is not None and visible.appearance_status in {"error", "unavailable"}:
                raise RuntimeError("Appearance Distribution failed: " +
                                   str(visible.appearance_error))
            if stack is not None:
                record = nodes._record_for(stack)
                state = record["state"]
                stack_ready = (
                    state.error is None
                    and state.applied_quality == "full"
                    and state.applied_signature == state.desired_signature
                    and stack.node_tree.get(nodes._KERNEL_SIGNATURE)
                    == state.applied_signature
                    and stack.node_tree.get(nodes._KERNEL_QUALITY) == "full"
                )
            else:
                stack_ready = True
            diagram_ready = (
                visible is not None
                and visible.appearance_status == "current"
                and visible.appearance is not None
                and bool(visible.appearance.rgba[..., 3].any())
            )
            if not stack_ready or not diagram_ready:
                node_area.tag_redraw()
                return 0.01

            if _ACTIVE is not None:
                active = _ACTIVE
                if active["exact_draw_ns"] is None:
                    node_area.tag_redraw()
                    return 0.01
                _finish_active()
                _ITERATION += 1
                if _ITERATION >= len(_FIT_VALUES):
                    _REPORT["samples"] = _SAMPLES
                    _REPORT["completed"] = True
                    _restore_instrumentation(context["instrumentation"])
                    _write_report()
                    return None

            fit = _FIT_VALUES[_ITERATION]
            measured = _ITERATION >= CONFIG["warmup"]
            _begin_edit(grade, runtime, context["appearance_key"],
                        context["appearance_key"].editor, fit, measured)
            node_area.tag_redraw()
            return 0.01
        except BaseException as error:
            _restore_instrumentation(context["instrumentation"])
            _write_report(error)
            return None

    bpy.app.timers.register(start_workspace, first_interval=0.1)


if __name__ == "__main__":
    main()
