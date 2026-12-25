"""Measure cached-input Appearance Distribution updates in the installed add-on."""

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
_DRAG = None
_FINISHED = False
_SAMPLES = []
_SOURCE_CAPTURE = {"jobs": [], "runtime_timings": []}
_ITERATION = 0
_MIDTONE_VALUES = []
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
    key = ticket.key
    if _ACTIVE is None:
        if key == _SOURCE_CAPTURE.get("editor_key"):
            _SOURCE_CAPTURE["runtime_timings"].append({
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
        return
    matches_editor = (key == _ACTIVE["editor_key"]
                      or getattr(key, "editor", None) == _ACTIVE["editor_key"])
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


def _begin_edit(node, runtime, appearance_key, editor_key, input_midtones_ev, measured):
    global _ACTIVE
    old_scope = runtime.displays.get(appearance_key)
    _ACTIVE = {
        "measured": measured,
        "input_midtones_ev": input_midtones_ev,
        "editor_key": editor_key,
        "edit_started_ns": time.perf_counter_ns(),
        "analysis_request_ns": None,
        "old_scope": old_scope,
        "appearance_scope": None,
        "appearance_publish_ns": None,
        "appearance_draw_ns": None,
        "capture_jobs": [],
        "input_capture_tasks": [],
        "appearance_capture_tasks": [],
        "source_capture_jobs": [],
        "appearance_capture_jobs": [],
        "runtime_timings": [],
    }
    node.pg_grade.pg_tone.input_midtones_ev = input_midtones_ev
    if node.pg_grade.pg_tone.input_midtones_ev != input_midtones_ev:
        raise RuntimeError("Input Midtones EV was clamped during the timing workload")


def _install_instrumentation(nodes, ui, display, appearance_scope,
                             node, stack, policy, appearance_key, window, node_area,
                             node_region, editor_key):
    runtime = ui._runtime
    original_create_job = runtime.create_job
    original_start = runtime._start
    original_dispatch = runtime._dispatch
    original_draw_trace = display._draw_trace
    original_timing = runtime.timing
    original_dragging = ui._interaction.dragging
    runtime.timing = _timing_record
    # Property edits stand in for slider movement during this workload.
    ui._interaction.dragging = lambda _key: True

    def tracked_start(ticket):
        if ticket.key == editor_key and "task_started_ns" not in _SOURCE_CAPTURE:
            _SOURCE_CAPTURE["task_started_ns"] = time.perf_counter_ns()
        if _ACTIVE is not None:
            started = {
                "started_ns": time.perf_counter_ns(),
                "generation": ticket.generation,
            }
            if ticket.key == editor_key:
                started["cached_samples_available"] = (
                    runtime._cached_samples(ticket.capture_signature) is not None
                )
                _ACTIVE["input_capture_tasks"].append(started)
            elif ticket.key == appearance_key:
                _ACTIVE["appearance_capture_tasks"].append(started)
        if _DRAG is not None and ticket.key == editor_key:
            _DRAG["input_capture_tasks"].append({
                "started_ns": time.perf_counter_ns(),
                "cached_samples_available": (
                    runtime._cached_samples(ticket.capture_signature) is not None
                ),
            })
        return original_start(ticket)

    def tracked_create_job(inputs, **kwargs):
        route = inputs["route"]
        if (route.get("scope_capture", "input") == "input"
                and "worker_started_ns" not in _SOURCE_CAPTURE):
            _SOURCE_CAPTURE["worker_started_ns"] = time.perf_counter_ns()
        if route.get("scope_capture", "input") == "input":
            _SOURCE_CAPTURE["jobs"].append({
                "started_ns": time.perf_counter_ns(),
                "capture_signature": route.get("capture_signature"),
            })
        if _ACTIVE is not None:
            job = {
                "started_ns": time.perf_counter_ns(),
                "capture_signature": route.get("capture_signature"),
                "scope_capture": route.get("scope_capture", "input"),
            }
            _ACTIVE["capture_jobs"].append(job)
            if job["scope_capture"] == "appearance":
                _ACTIVE["appearance_capture_jobs"].append(job)
            elif job["scope_capture"] == "input":
                _ACTIVE["source_capture_jobs"].append(job)
        if (_DRAG is not None
                and route.get("scope_capture", "input") == "input"):
            _DRAG["source_capture_jobs"].append({
                "started_ns": time.perf_counter_ns(),
                "capture_signature": route.get("capture_signature"),
                "scope_capture": route.get("scope_capture", "input"),
            })
        return original_create_job(inputs, **kwargs)

    def tracked_dispatch(key, event, **kwargs):
        if (_ACTIVE is not None and key == editor_key and event.kind == "request"
                and _ACTIVE["analysis_request_ns"] is None):
            _ACTIVE["analysis_request_ns"] = time.perf_counter_ns()
        effects = original_dispatch(key, event, **kwargs)
        if (key == editor_key and effects.publish and event.kind == "capture_result"
                and policy.status(runtime._scope_state(editor_key),
                                  runtime._revision(editor_key), True).status == "current"
                and "current_publish_ns" not in _SOURCE_CAPTURE):
            _SOURCE_CAPTURE["current_publish_ns"] = time.perf_counter_ns()
        active = _ACTIVE
        drag = _DRAG
        if key != appearance_key:
            return effects
        scope_state = runtime._scope_state(appearance_key)
        if (active is not None and effects.publish
                and policy.status(scope_state, runtime._revision(appearance_key), True).status
                == "current"):
            candidate = runtime.displays.get(appearance_key)
            if candidate is not None:
                active["appearance_scope"] = candidate
                active["appearance_publish_ns"] = time.perf_counter_ns()
        if drag is not None and key == appearance_key and effects.publish:
            if policy.status(scope_state, runtime._revision(appearance_key), True).status == "current":
                candidate = runtime.displays.get(appearance_key)
                if candidate is not None:
                    drag["publication_serial"] += 1
                    drag["published"].append(
                        (time.perf_counter_ns(), drag["publication_serial"], candidate)
                    )
        return effects

    def tracked_draw_trace(rect, data, key, **kwargs):
        result = original_draw_trace(rect, data, key, **kwargs)
        active = _ACTIVE
        drag = _DRAG
        if (active is None and drag is None) or key != (editor_key, "appearance"):
            return result
        with bpy.context.temp_override(window=window, area=node_area, region=node_region):
            visible = ui.display_state(bpy.context)
        if visible is None or visible.appearance is None:
            return result
        expected_scope = visible.appearance
        expected_data = appearance_scope.rescale(expected_scope, expected_scope.peak_j).rgba
        if (active is not None and data is expected_data
                and visible.appearance_status == "current"
                and expected_scope is active["appearance_scope"]
                and active["appearance_draw_ns"] is None):
            active["appearance_draw_ns"] = time.perf_counter_ns()
        if (drag is not None and data is expected_data
                and visible.appearance_status == "current"):
            publication = next(
                (serial for _when, serial, scope in reversed(drag["published"])
                 if scope is expected_scope),
                None,
            )
            if publication is not None and publication not in drag["drawn_ids"]:
                now = time.perf_counter_ns()
                drag["drawn_ids"].add(publication)
                drag["draws"].append((now, publication))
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
        (ui._interaction, "dragging", original_dragging),
    )


def _restore_instrumentation(changes):
    for owner, name, value in changes:
        setattr(owner, name, value)


def _source_capture_report():
    started = _SOURCE_CAPTURE.get("task_started_ns")
    published = _SOURCE_CAPTURE.get("current_publish_ns")
    if started is None or published is None or published < started:
        raise RuntimeError("Initial source capture did not publish current input samples")
    worker_started = _SOURCE_CAPTURE.get("worker_started_ns")
    return {
        "input_capture_jobs": len(_SOURCE_CAPTURE["jobs"]),
        "task_to_current_publish_seconds": (published - started) / 1e9,
        "task_to_worker_seconds": (
            None if worker_started is None else max(0., worker_started - started) / 1e9
        ),
        "runtime_timings": _SOURCE_CAPTURE["runtime_timings"],
    }


def _finish_active():
    global _ACTIVE
    active = _ACTIVE
    if not active["measured"]:
        _ACTIVE = None
        return
    if active["appearance_publish_ns"] is None or active["appearance_draw_ns"] is None:
        raise RuntimeError("Midtones EV edit did not publish and draw its derived appearance trace")
    if active["appearance_capture_tasks"] or active["appearance_capture_jobs"]:
        raise RuntimeError("Midtones EV edit started an appearance capture task")
    if active["appearance_scope"] is active["old_scope"]:
        raise RuntimeError("Midtones EV edit reused the previous appearance trace")
    edit_started = active["edit_started_ns"]
    appearance_publish = active["appearance_publish_ns"]
    appearance_draw = active["appearance_draw_ns"]
    source_tasks_after_edit = [task for task in active["input_capture_tasks"]
                               if task["started_ns"] >= edit_started]
    source_recapture_tasks_after_edit = [
        task for task in source_tasks_after_edit
        if not task["cached_samples_available"]
    ]
    source_jobs_after_edit = [job for job in active["source_capture_jobs"]
                              if job["started_ns"] >= edit_started]
    input_task_starts = [task["started_ns"] for task in source_tasks_after_edit]
    analysis_started = min(input_task_starts) if input_task_starts else None
    request_started = active["analysis_request_ns"]
    _SAMPLES.append({
        "input_midtones_ev": active["input_midtones_ev"],
        "cached_input_analysis_tasks_after_edit": len(
            source_tasks_after_edit
        ) - len(source_recapture_tasks_after_edit),
        "appearance_capture_jobs": len(active["appearance_capture_jobs"]),
        "appearance_capture_tasks": len(active["appearance_capture_tasks"]),
        "source_recapture_tasks_after_edit": len(source_recapture_tasks_after_edit),
        "source_capture_jobs_after_edit": len(source_jobs_after_edit),
        "edit_to_appearance_publish_seconds": (appearance_publish - edit_started) / 1e9,
        "edit_to_appearance_draw_seconds": (appearance_draw - edit_started) / 1e9,
        "edit_to_analysis_request_seconds": (
            None if request_started is None else max(0., request_started - edit_started) / 1e9
        ),
        "analysis_request_to_task_start_seconds": (
            None if request_started is None or analysis_started is None
            else max(0., analysis_started - request_started) / 1e9
        ),
        "task_start_to_appearance_publish_seconds": (
            None if analysis_started is None
            else max(0., appearance_publish - analysis_started) / 1e9
        ),
        "runtime_timings": active["runtime_timings"],
        "capture_jobs": [{
            "capture_signature": job["capture_signature"],
            "started_after_edit": job["started_ns"] >= edit_started,
            "scope_capture": job["scope_capture"],
        } for job in active["capture_jobs"]],
    })
    _ACTIVE = None


def _begin_continuous_drag(grade, runtime, appearance_key, nodes):
    global _DRAG
    values = _midtone_values(nodes, grade, 48)
    _DRAG = {
        "editor_key": appearance_key.editor,
        "values": values,
        "index": 0,
        "next_edit_at": time.monotonic(),
        "accepted": [],
        "published": [],
        "draws": [],
        "publication_serial": 0,
        "drawn_ids": set(),
        "input_capture_tasks": [],
        "source_capture_jobs": [],
    }


def _finish_continuous_drag(runtime, appearance_key):
    global _DRAG
    drag = _DRAG
    accepted = drag["accepted"]
    draws = drag["draws"]
    if len(accepted) != len(drag["values"]):
        raise RuntimeError("Continuous drag did not submit every requested Grade value")
    current_scope = runtime.displays.get(appearance_key)
    final_publication = next(
        (serial for _when, serial, scope in reversed(drag["published"])
         if scope is current_scope),
        None,
    )
    if not draws or draws[-1][1] != final_publication:
        raise RuntimeError("Continuous drag did not draw its final current Appearance Distribution")
    if drag["source_capture_jobs"] or any(
            not task["cached_samples_available"] for task in drag["input_capture_tasks"]):
        raise RuntimeError("Continuous Grade drag recaptured unchanged input pixels")
    gaps = [(right[0] - left[0]) / 1e9 for left, right in zip(draws, draws[1:])]
    identities = {serial for _when, serial, _scope in drag["published"]}
    identities.add(draws[-1][1])
    total_samples = 0
    ticket = runtime.demands.get(drag.get("editor_key"))
    if ticket is not None:
        samples = runtime._cached_samples(ticket.capture_signature)
        if samples is not None:
            total_samples = samples.shape[0] * samples.shape[1]
    _REPORT["continuous_drag"] = {
        "control": "Input Midtones EV",
        "requested_edits": len(accepted),
        "current_publication_generations": len(identities),
        "current_draw_generations": len({identity for _when, identity in draws}),
        "superseded_edit_count": max(0, len(accepted) - len(identities)),
        "captured_samples_per_generation": total_samples,
        "first_current_draw_seconds": (
            None if not draws else max(0., draws[0][0] - accepted[0]) / 1e9
        ),
        "last_edit_to_current_draw_seconds": max(0., draws[-1][0] - accepted[-1]) / 1e9,
        "inter_draw_gap_seconds": {
            "count": len(gaps),
            "p50": None if not gaps else sorted(gaps)[len(gaps) // 2],
            "maximum": max(gaps, default=0.),
        },
        "input_capture_task_count": len(drag["input_capture_tasks"]),
        "input_capture_tasks_without_cached_samples": sum(
            not task["cached_samples_available"]
            for task in drag["input_capture_tasks"]
        ),
        "source_capture_job_count": len(drag["source_capture_jobs"]),
    }
    _DRAG = None


def _midtone_values(nodes, node, count):
    controls = node.pg_grade.pg_tone
    prop = controls.bl_rna.properties["input_midtones_ev"]
    anchors = nodes._tone_input_ev(controls)
    # The smallest allowed Midtones value also depends on Shadows. Sample
    # inside the ordered interval so two requested edits cannot collapse.
    minimum = nodes.clamp_tone_anchor(anchors, 1, float(prop.hard_min))
    maximum = nodes.clamp_tone_anchor(anchors, 1, float(prop.hard_max))
    candidates = np.linspace(minimum, maximum, count + 3, dtype=np.float32)[1:-1]
    values = list(dict.fromkeys(float(value) for value in candidates if value != anchors[1]))
    if len(values) < count:
        raise RuntimeError("Could not select distinct Midtones EV values for the benchmark")
    return values[:count]


def main():
    global _MIDTONE_VALUES, _ITERATION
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
        global _MIDTONE_VALUES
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
            midtone_values = _midtone_values(nodes, grade, CONFIG["warmup"] + CONFIG["iterations"])
            _MIDTONE_VALUES = midtone_values
            context = {"scene": scene, "node": grade, "stack": stack,
                       "node_area": node_area, "region": region,
                       "runtime": runtime, "appearance_key": appearance_key,
                       "instrumentation": changes, "started": time.monotonic()}
            _SOURCE_CAPTURE["editor_key"] = editor_key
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
            if _DRAG is not None:
                drag = _DRAG
                if (drag["index"] < len(drag["values"])
                        and time.monotonic() >= drag["next_edit_at"]):
                    value = drag["values"][drag["index"]]
                    drag["accepted"].append(time.perf_counter_ns())
                    grade.pg_grade.pg_tone.input_midtones_ev = value
                    if grade.pg_grade.pg_tone.input_midtones_ev != value:
                        raise RuntimeError("Continuous drag value was clamped")
                    drag["index"] += 1
                    drag["next_edit_at"] = time.monotonic() + .02
                if drag["index"] == len(drag["values"]):
                    current_scope = None if visible is None else visible.appearance
                    current_publication = next(
                        (serial for _when, serial, scope in reversed(drag["published"])
                         if scope is current_scope),
                        None,
                    )
                    final_value = drag["values"][-1]
                    if (visible is not None and visible.appearance_status == "current"
                            and grade.pg_grade.pg_tone.input_midtones_ev == final_value
                            and current_publication in drag["drawn_ids"]):
                        _finish_continuous_drag(runtime, context["appearance_key"])
                        _REPORT["samples"] = _SAMPLES
                        _REPORT["source_capture"] = _source_capture_report()
                        _REPORT["completed"] = True
                        _restore_instrumentation(context["instrumentation"])
                        _write_report()
                        return None
                node_area.tag_redraw()
                return .01
            diagram_ready = (
                visible is not None
                and visible.appearance_status == "current"
                and visible.appearance is not None
                and bool(visible.appearance.rgba[..., 3].any())
            )
            if not diagram_ready:
                node_area.tag_redraw()
                return 0.01

            if _ACTIVE is not None:
                active = _ACTIVE
                if active["appearance_draw_ns"] is None:
                    node_area.tag_redraw()
                    return 0.01
                _finish_active()
                _ITERATION += 1
                if _ITERATION >= len(_MIDTONE_VALUES):
                    _begin_continuous_drag(grade, runtime, context["appearance_key"], nodes)
                    return .01

            input_midtones_ev = _MIDTONE_VALUES[_ITERATION]
            measured = _ITERATION >= CONFIG["warmup"]
            _begin_edit(grade, runtime, context["appearance_key"],
                        context["appearance_key"].editor, input_midtones_ev, measured)
            node_area.tag_redraw()
            return 0.01
        except BaseException as error:
            _restore_instrumentation(context["instrumentation"])
            _write_report(error)
            return None

    bpy.app.timers.register(start_workspace, first_interval=0.1)


if __name__ == "__main__":
    main()
