"""Exercise Shader viewport capture and native vectorscope drags."""

import addon_utils
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback

import bpy
import numpy as np


repository, report_path = sys.argv[sys.argv.index("--") + 1:]
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.extensions.repos.new(
    name="Perceptual Grade shader vectorscope test", module="pg_vectorscope_shader",
    custom_directory=repository,
)
extension = importlib.import_module("bl_ext.pg_vectorscope_shader.perceptual_grade")
nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
vectorscope_ui = importlib.import_module(extension.__name__ + ".features.vectorscope.ui")
scope_analysis = importlib.import_module(
    extension.__name__ + ".features.vectorscope.analysis",
)
drag_checks = runpy.run_path(str(Path(__file__).with_name("vectorscope_drag_checks.py")))
expected_grade = drag_checks["ExpectedGrade"](extension)
clock = drag_checks["FixtureClock"](bpy.context.window_manager)
pointer = drag_checks["ScopePointer"](nodes, vectorscope_ui, clock)
errors = []
assert addon_utils.enable(extension.__name__, default_set=False,
                          handle_error=errors.append) is extension, errors
assert not errors and not bpy.app.background, errors
bpy.ops.wm.save_userpref()
select = drag_checks["select"]
encoded_rgb = drag_checks["encoded_rgb"]
scope_tint = drag_checks["scope_tint"]
chroma_bin = drag_checks["chroma_bin"]
complete_trace = drag_checks["complete_trace"]
complete_tone_histogram = drag_checks["complete_tone_histogram"]
assert_solid_trace = drag_checks["assert_solid_trace"]

report = {"passed": False}
scene = bpy.context.scene
engine_ids = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
eevee = next((name for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
              if name in engine_ids), None)
assert eevee is not None, ("EEVEE is unavailable", sorted(engine_ids))
scene.render.engine = eevee
scene.render.resolution_x, scene.render.resolution_y = 96, 64
scene.render.resolution_percentage = 100
scene.render.use_compositing = False
scene.render.film_transparent = False

mesh = bpy.data.meshes.new("Vectorscope shader mesh")
mesh.from_pydata(((-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)), (), ((0, 1, 2, 3),))
uv = mesh.uv_layers.new(name="Vectorscope UV")
for item in uv.uv:
    item.vector = (0.25, 0.5)
mesh.update()
obj = bpy.data.objects.new("Vectorscope shader plane", mesh)
scene.collection.objects.link(obj)
material = bpy.data.materials.new("Vectorscope shader material")
material.use_nodes = True
tree = material.node_tree
for node in tuple(tree.nodes):
    tree.nodes.remove(node)
red, blue = (0.72, 0.05, 0.28, 1.0), (0.02, 0.08, 0.84, 1.0)
image = bpy.data.images.new("Vectorscope UV texture", 2, 1, alpha=True, float_buffer=True)
image.colorspace_settings.name = "Non-Color"
image.alpha_mode = "CHANNEL_PACKED"
image.pixels.foreach_set(np.asarray((*red, *blue), dtype=np.float32))
image.update()
coordinates = tree.nodes.new("ShaderNodeUVMap")
coordinates.uv_map = uv.name
color = tree.nodes.new("ShaderNodeTexImage")
color.image = image
color.interpolation = "Closest"
grade = nodes.create_per_node_node(tree)
grade.name = "Vectorscope Shader Grade"
shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
output = tree.nodes.new("ShaderNodeOutputMaterial")
tree.links.new(coordinates.outputs["UV"], color.inputs["Vector"])
tree.links.new(color.outputs["Color"], grade.inputs["Color"])
tree.links.new(grade.outputs["Color"], shader.inputs["Base Color"])
tree.links.new(shader.outputs[0], output.inputs["Surface"])
obj.data.materials.append(material)

runtime = vectorscope_ui._runtime
create_job = runtime.create_job
capture_jobs = []


def track_capture(inputs, **kwargs):
    capture_jobs.append(inputs["route"].get("scope_capture", "input"))
    report["capture_jobs"] = tuple(capture_jobs)
    return create_job(inputs, **kwargs)


runtime.create_job = track_capture

camera_data = bpy.data.cameras.new("Vectorscope shader camera")
camera_data.type = "ORTHO"
camera_data.ortho_scale = 5.0
camera = bpy.data.objects.new("Vectorscope shader camera", camera_data)
scene.collection.objects.link(camera)
camera.location = (0.0, 0.0, 5.0)
scene.camera = camera

window = bpy.context.window
node_area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
node_area.type = "NODE_EDITOR"
node_area.ui_type = "ShaderNodeTree"
for item in scene.objects:
    item.select_set(item == obj)
bpy.context.view_layer.objects.active = obj
node_area.spaces.active.pin = True
node_area.spaces.active.shader_type = "OBJECT"
node_area.spaces.active.node_tree = tree
tree.nodes.active = grade
for item in tree.nodes:
    item.select = item == grade
node_region = next(item for item in node_area.regions if item.type == "WINDOW")
pointer.bind(window, node_area, node_region)
view_area = next(item for item in window.screen.areas if item.type == "OUTLINER")
view_area.type = "VIEW_3D"
view_area.spaces.active.region_3d.view_perspective = "CAMERA"


def checkpoint(step):
    report["step"] = step
    path = Path(report_path)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2))
    pending.replace(path)


def state():
    with bpy.context.temp_override(window=window, area=node_area, region=node_region):
        return vectorscope_ui.display_state(bpy.context)


def runtime_diagnostics():
    runtime = vectorscope_ui._runtime
    active = runtime.active
    analysis_active = runtime.analysis_active
    ticket = (active.ticket if active is not None else
              analysis_active.ticket if analysis_active is not None else None)
    task_key = None if ticket is None else runtime._task_key(ticket.key)
    task = (None if task_key is None or runtime.coordinator is None
            else runtime.coordinator._tasks.get(task_key))
    job = None if active is None else active.job
    helper = None if job is None else job.runtime
    probe_job = None if job is None else job.probe._job
    capture_job = None if job is None or job.handle is None else job.handle._job
    helper_log = None if helper is None else helper._log_path
    log_tail = None
    if helper_log is not None and helper_log.is_file():
        with helper_log.open("rb") as stream:
            stream.seek(max(0, helper_log.stat().st_size - 8000))
            log_tail = stream.read().decode(errors="replace")
    return {
        "active_capture": None if active is None else {
            "source": active.ticket.source_signature,
            "generation": active.ticket.generation,
            "job_cancelled": job.cancelled,
            "probe_state": None if probe_job is None else probe_job.state,
            "capture_state": None if capture_job is None else capture_job.state,
            "helper_phase": None if helper is None else helper.phase,
            "helper_process_exit": (None if helper is None or helper._process is None
                                    else helper._process.poll()),
            "helper_log_tail": log_tail,
        },
        "active_analysis": None if analysis_active is None else {
            "generation": analysis_active.ticket.generation,
            "future_done": analysis_active.future.done(),
        },
        "queued_generations": {
            str(key): entry.ticket.generation for key, entry in runtime.queued.items()
        },
        "scheduler_phase": (None if runtime.coordinator is None
                            else runtime.coordinator.phase),
        "scheduler_task": None if task is None else {
            "due": task.due,
            "resources": task.resources,
            "attempts": task.attempts,
        },
    }


WAIT_TIMEOUT_SECONDS = 120.0


def wait_for(predicate, message, timeout=WAIT_TIMEOUT_SECONDS):
    checkpoint(message)
    deadline = clock.now() + timeout
    while not predicate():
        value = state()
        assert value is None or value.status not in {"error", "unavailable"}, (
            f"{message}: {value.error}"
        )
        if clock.now() >= deadline:
            trace = None if value is None else value.rgba
            summary = None if value is None else {
                "status": value.status,
                "error": value.error,
                "trace_shape": None if trace is None else tuple(trace.shape),
                "trace_nonzero": (0 if trace is None
                                  else int(np.count_nonzero(trace[..., 3]))),
                "trace_max": 0.0 if trace is None else float(trace[..., 3].max()),
                "runtime": runtime_diagnostics(),
            }
            assert False, (message, summary)
        yield 0.05


def current():
    value = state()
    return value is not None and value.status == "current" and value.brightness is not None


def final_pixel(color):
    return expected_grade.pixel(pointer.settings(tree.nodes.active), color)


def matches(color):
    if not current():
        return False
    brightness = state().brightness
    if not np.any(brightness > 0):
        return False
    expected = chroma_bin(encoded_rgb(final_pixel(color)))
    peak = np.unravel_index(np.argmax(brightness), brightness.shape)
    return max(abs(actual - target) for actual, target in zip(peak, expected)) <= 1


def mixed_peaks(display, settings):
    if display is None or display.status != "current" or display.rgba is None:
        return None
    trace = complete_trace(display)
    peaks = []
    for sample in (red, blue):
        code, _cb, _cr = scope_analysis._project_rgb(
            expected_grade.pixel(settings, sample)[:3], np.eye(3),
            scope_analysis.linear_to_rec709(settings.space),
        )
        row, column = chroma_bin(code)
        neighborhood = trace[row - 1:row + 2, column - 1:column + 2]
        index = np.unravel_index(np.argmax(neighborhood[..., 3]), (3, 3))
        rgba = neighborhood[index]
        if rgba[3] <= 0 or not np.allclose(rgba[:3], scope_tint(code), rtol=0, atol=1e-3):
            return None
        peaks.append(float(rgba[3]))
    return peaks


def add_patch_surface(name, location, grade, *, stack=False):
    patch_mesh = bpy.data.meshes.new(name + " mesh")
    patch_mesh.from_pydata(
        ((-0.38, -0.38, 0), (0.38, -0.38, 0),
         (0.38, 0.38, 0), (-0.38, 0.38, 0)), (), ((0, 1, 2, 3),),
    )
    patch_uv = patch_mesh.uv_layers.new(name="Vectorscope patch UV")
    for item in patch_uv.uv:
        item.vector = (0.25, 0.5)
    patch_mesh.update()
    patch_object = bpy.data.objects.new(name, patch_mesh)
    patch_object.location = location
    scene.collection.objects.link(patch_object)

    patch_material = bpy.data.materials.new(name + " material")
    patch_material.use_nodes = True
    patch_tree = patch_material.node_tree
    patch_tree.nodes.clear()
    patch_coordinates = patch_tree.nodes.new("ShaderNodeUVMap")
    patch_coordinates.uv_map = patch_uv.name
    patch_color = patch_tree.nodes.new("ShaderNodeTexImage")
    patch_color.image = image
    patch_color.interpolation = "Closest"
    patch_grade = (nodes.create_stack_node(patch_tree) if stack
                   else nodes.create_node(patch_tree))
    if stack:
        patch_grade.pg_stack_entries.add().grade = grade
    else:
        patch_grade.pg_grade = grade
    patch_shader = patch_tree.nodes.new("ShaderNodeBsdfPrincipled")
    patch_output = patch_tree.nodes.new("ShaderNodeOutputMaterial")
    patch_tree.links.new(patch_coordinates.outputs["UV"], patch_color.inputs["Vector"])
    patch_tree.links.new(patch_color.outputs["Color"], patch_grade.inputs["Color"])
    patch_tree.links.new(patch_color.outputs["Alpha"], patch_grade.inputs["Alpha"])
    patch_tree.links.new(patch_grade.outputs["Color"], patch_shader.inputs["Base Color"])
    patch_tree.links.new(patch_grade.outputs["Alpha"], patch_shader.inputs["Alpha"])
    patch_tree.links.new(patch_shader.outputs[0], patch_output.inputs["Surface"])
    patch_object.data.materials.append(patch_material)
    return patch_grade


def add_direct_grade_user(name, grade):
    material = bpy.data.materials.new(name + " material")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    direct = nodes.create_node(tree)
    direct.pg_grade = grade
    return direct


def appearance_current(previous=None):
    value = state()
    if value is None:
        return False
    assert value.appearance_status not in {"error", "unavailable", "bake"}, value.appearance_error
    if value.appearance_status != "current" or value.appearance is None:
        return False
    trace = value.appearance.rgba
    assert trace.shape == (144, 288, 4) and not trace.flags.writeable
    return trace[..., 3].any() and (previous is None or not np.array_equal(trace, previous))


def scenario():
    checkpoint("enable vectorscope")
    with bpy.context.temp_override(window=window, area=node_area, region=node_region):
        assert bpy.ops.perceptual_grade.toggle_vectorscope() == {"FINISHED"}
    yield from wait_for(lambda: matches(red), "Shader AOV capture did not plot the first UV sample")
    first = np.asarray(state().brightness).copy()
    assert first.shape == (144, 144) and np.sum(first) > 0
    assert_solid_trace(state(), final_pixel(red))
    report["initial_shape"] = list(first.shape)
    report["shader_aov_visible"] = True
    previous_captures = len(capture_jobs)
    grade.exposure = 1.0
    yield from wait_for(lambda: matches(red), "Shader Linear edit did not refresh")
    assert_solid_trace(state(), final_pixel(red))
    assert len(capture_jobs) == previous_captures, "Shader Linear edit recaptured unchanged inputs"
    report["linear_edit_refreshed"] = True
    for item in uv.uv:
        item.vector = (0.75, 0.5)
    mesh.update()
    mesh.update_tag()
    yield from wait_for(lambda: matches(blue), "Shader UV edit did not move the vectorscope peak")
    assert len(capture_jobs) > previous_captures, "Shader UV edit reused stale samples"
    report["uv_edit_refreshed"] = True
    grade.exposure = 0.0
    yield from wait_for(lambda: matches(blue), "Shader plot did not restore its exposure")
    captures = len(capture_jobs)
    checkpoint("native per-node Shader drag")
    yield from pointer.drag(grade, (-24, 20), cancel="RIGHTMOUSE")
    report["right_click_cancelled"] = True
    yield from wait_for(lambda: matches(blue), "Right-click did not restore the Shader trace")
    yield from pointer.drag(grade, (-24, 20))
    assert len(capture_jobs) == captures, "Per-node Shader drag recaptured unchanged inputs"
    report["per_node_drag"] = True

    shared = nodes.create_node(tree)
    shared.pg_grade = nodes._make_grade()
    tree.links.new(color.outputs["Color"], shared.inputs["Color"])
    tree.links.new(shared.outputs["Color"], shader.inputs["Base Color"])
    select(tree, shared)
    second_direct = add_direct_grade_user(
        "Vectorscope second direct Grade user", shared.pg_grade,
    )
    stack_node = add_patch_surface(
        "Vectorscope dependent Stack user", (8.0, 8.0, 0.15),
        shared.pg_grade, stack=True,
    )
    yield from wait_for(lambda: matches(blue), "Shared Shader Grade did not plot its UV input")
    def stack_is_current():
        record = nodes._record_for(stack_node)
        state_value = record["state"]
        return (state_value.error is None
                and state_value.applied_quality == "full"
                and state_value.applied_signature == state_value.desired_signature
                and stack_node.node_tree.get(nodes._KERNEL_SIGNATURE)
                == state_value.desired_signature
                and stack_node.node_tree.get(nodes._KERNEL_QUALITY) == "full")

    yield from wait_for(stack_is_current, "Dependent Shader Stack did not initialize")
    scheduler_runtime = vectorscope_ui._runtime
    scope_editor_key = vectorscope_ui.editor.key(window, node_area)
    report["scope_editor_key"] = scope_editor_key
    scope_invalidations = []
    scope_update_batches = []
    original_scope_invalidate = scheduler_runtime.invalidate

    def track_scope_invalidate(changed_scene, changed_ids, **observations):
        changed_ids = tuple(changed_ids)
        affected = original_scope_invalidate(changed_scene, changed_ids, **observations)
        scope_update_batches.append((tuple(
            (type(item).__name__, getattr(item, "name", None), item.as_pointer())
            for item in changed_ids
        ), scope_editor_key in affected))
        if scope_editor_key in affected:
            scope_invalidations.append(tuple(
                (type(item).__name__, getattr(item, "name", None), item.as_pointer())
                for item in changed_ids
            ))
        report["scope_update_batches"] = scope_update_batches[-12:]
        ticket = scheduler_runtime.demand(scope_editor_key)
        report["scope_source_epoch"] = scheduler_runtime.source_epochs.get(scope_editor_key)
        report["scope_capture_signature"] = (
            None if ticket is None else ticket.capture_signature
        )
        report["scope_samples_cached"] = (
            ticket is not None and scheduler_runtime._cached_samples(
                ticket.capture_signature,
            ) is not None
        )
        return affected

    scheduler_runtime.invalidate = track_scope_invalidate

    def scope_samples_current():
        ticket = scheduler_runtime.demand(scope_editor_key)
        return (
            current()
            and ticket is not None
            and scheduler_runtime._cached_samples(ticket.capture_signature) is not None
            and scheduler_runtime.active is None
            and scope_editor_key not in scheduler_runtime.queued
        )

    yield from wait_for(
        scope_samples_current,
        "Shader scope did not settle with reusable input samples",
    )

    direct_nodes = (shared, second_direct)
    stack_pointer = stack_node.as_pointer()
    publication_nodes = {
        node.as_pointer(): ("stack" if node.as_pointer() == stack_pointer else "direct")
        for node in (*direct_nodes, stack_node)
    }
    kernel_publications = []
    original_grade_changed = nodes._grade_changed
    original_replace_kernel = nodes._replace_node_kernel
    original_publish_grade_parameters = nodes._publish_grade_parameters

    def track_grade_changed(owner):
        if (active_drag_measure is not None
                and owner.as_pointer() == shared.pg_grade.as_pointer()
                and active_drag_measure["accepted_at_ns"] is None):
            active_drag_measure["accepted_at_ns"] = time.monotonic_ns()
            active_drag_measure["accepted_signature"] = (
                nodes._settings_signature_for(shared)
            )
        return original_grade_changed(owner)

    def track_kernel_publication(node, kernel, *args, **kwargs):
        previous = original_replace_kernel(node, kernel, *args, **kwargs)
        kind = publication_nodes.get(node.as_pointer())
        if kind == "stack":
            record = nodes._record_for(node)
            state_value = record["state"]
            kernel_publications.append({
                "kind": kind,
                "node": node.as_pointer(),
                "kernel_signature": kernel.get(nodes._KERNEL_SIGNATURE),
                "kernel_quality": kernel.get(nodes._KERNEL_QUALITY),
                "desired_signature": state_value.desired_signature,
                "applied_signature": state_value.applied_signature,
                "time": time.monotonic(),
            })
        return previous

    def track_grade_parameter_publication(source, authorized_records, prepared, **kwargs):
        failures = original_publish_grade_parameters(
            source, authorized_records, prepared, **kwargs,
        )
        timestamp = time.monotonic()
        for record in authorized_records:
            node = record["node"]
            if publication_nodes.get(node.as_pointer()) != "direct":
                continue
            state_value = record["state"]
            kernel_publications.append({
                "kind": "direct",
                "node": node.as_pointer(),
                "kernel_signature": state_value.applied_signature,
                "kernel_quality": state_value.applied_quality,
                "desired_signature": state_value.desired_signature,
                "applied_signature": state_value.applied_signature,
                "current": nodes._node_kernel_current(node),
                "time": timestamp,
            })
            if (active_drag_measure is not None
                    and state_value.applied_signature == state_value.desired_signature
                    and nodes._node_kernel_current(node)):
                active_drag_measure["direct_publications_ns"][node.as_pointer()] = (
                    time.monotonic_ns()
                )
        return failures

    nodes._grade_changed = track_grade_changed
    nodes._replace_node_kernel = track_kernel_publication
    nodes._publish_grade_parameters = track_grade_parameter_publication
    scope_publications = []
    active_drag_measure = None
    original_scope_dispatch = scheduler_runtime._dispatch

    def track_scope_publication(key, event, **kwargs):
        effects = original_scope_dispatch(key, event, **kwargs)
        # A retained trace can publish while a newer Grade is already in RNA.
        # Attribute only the demanded result, using the snapshot that produced it.
        if (key == scope_editor_key and effects.publish
                and scheduler_runtime._scope_state(key).published_for_demand):
            timestamp = time.monotonic()
            settings = scheduler_runtime.payloads[key].settings
            settings_signature = nodes._signature(
                shared.id_data.bl_idname, nodes._snapshot_values(settings), settings.space,
            )
            scope_publications.append({
                "settings_signature": settings_signature,
                "generation": event.ticket_generation,
                "time": timestamp,
            })
            if (active_drag_measure is not None
                    and active_drag_measure["published_at_ns"] is None
                    and settings_signature == active_drag_measure["accepted_signature"]):
                active_drag_measure["published_at"] = timestamp
                active_drag_measure["published_at_ns"] = time.monotonic_ns()
        return effects

    scheduler_runtime._dispatch = track_scope_publication

    stack_lane = nodes._preparation_runtime._lanes["lut"]
    original_stack_owner = stack_lane.host_owner
    stack_jobs = []
    hold_next_stack_job = False
    held_stack_job = None

    class ProbedStackOwner:
        def create_job(self, payload, progressive):
            nonlocal held_stack_job, hold_next_stack_job
            entries, working_space, solver = payload
            signature = nodes._stack_signature(entries, working_space, solver)
            stack_jobs.append({"signature": signature, "time": time.monotonic()})
            if (active_drag_measure is not None
                    and active_drag_measure["published_at"] is None):
                active_drag_measure["stack_started_early"] = True
            job = original_stack_owner.create_job(payload, progressive)
            if hold_next_stack_job:
                hold_next_stack_job = False
                held_stack_job = HeldStackJob(job)
                return held_stack_job
            return job

        def close(self):
            original_stack_owner.close()

    class HeldStackJob:
        def __init__(self, job):
            self.job = job
            self.cancel_requested = False
            self.retired = False
            self.retired_at = None
            self.started = False
            self.finish_allowed = False

        def advance(self):
            if self.cancel_requested or self.finish_allowed:
                return self.job.advance()
            if self.job.handle is None:
                self.job.advance()
                self.started = self.job.handle is not None
            return None

        def cancel(self):
            self.cancel_requested = True
            self.job.cancel()

        def close(self):
            self.job.close()
            self.retired = True
            self.retired_at = time.monotonic()

    stack_lane.host_owner = ProbedStackOwner()

    def assert_publication_order(direct_signature, stack_signature, label):
        direct_receipts = [
            item for item in kernel_publications
            if item["kind"] == "direct"
            and item["kernel_signature"] == direct_signature
            and item["kernel_quality"] == "full"
        ]
        stack_receipts = [
            item for item in kernel_publications
            if item["kind"] == "stack"
            and item["kernel_signature"] == stack_signature
            and item["kernel_quality"] in {"preview", "full"}
        ]
        direct_nodes_published = {item["node"] for item in direct_receipts}
        assert direct_nodes_published == {
            node.as_pointer() for node in direct_nodes
        } and all(item["current"] for item in direct_receipts), (
            label, direct_signature, direct_receipts,
        )
        assert stack_receipts, (label, stack_signature, kernel_publications)
        assert max(item["time"] for item in direct_receipts) < min(
            item["time"] for item in stack_receipts
        ), (label, direct_receipts, stack_receipts)

    def drag_linear_and_measure(label, delta=(-24, 20)):
        nonlocal active_drag_measure
        captures_before = {
            kind: capture_jobs.count(kind) for kind in ("input", "appearance")
        }
        before = pointer.settings(shared)
        runtime = vectorscope_ui._runtime
        start = pointer.control_point("R", shared)
        yield from pointer.press_at(start, "R", shared)
        measure = {
            "published_at": None, "published_at_ns": None,
            "stack_started_early": False, "accepted_at_ns": None,
            "accepted_signature": None, "direct_publications_ns": {},
        }
        active_drag_measure = measure
        end = tuple(value + change for value, change in zip(start, delta))
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        change_deadline = clock.now() + WAIT_TIMEOUT_SECONDS
        while pointer.settings(shared).linear == before.linear:
            assert clock.now() < change_deadline, (
                label, "timed out waiting for the native move to edit the shared Grade",
                pointer.diagnostics(),
            )
            yield 0.01
        accepted_at_ns = measure["accepted_at_ns"]
        assert accepted_at_ns is not None, (
            label, "Grade input acceptance was not timestamped",
        )
        publication_deadline = clock.now() + WAIT_TIMEOUT_SECONDS
        assert nodes._gesture_token(window.as_pointer()) is not None, (
            label, "Linear Gizmo drag ended before the plot update",
        )
        # A dependency notification can invalidate the display between the
        # publication callback and this timer. Wait for both receipts.
        while measure["published_at_ns"] is None or not current():
            ticket = runtime.demand(scope_editor_key)
            preparation = nodes._preparation_runtime
            with preparation._host_lock:
                host_active = preparation._host_active
                host_status = (None if host_active is None else {
                    "lane": host_active.lane,
                    "yielding": host_active.yielding,
                    "job_created": host_active.job is not None,
                })
            diagnostics = {
                "display_status": state().status,
                "capture_signature": (None if ticket is None else ticket.capture_signature),
                "samples_cached": (ticket is not None and runtime._cached_samples(
                    ticket.capture_signature,
                ) is not None),
                "sample_count": len(runtime.samples),
                "queued": tuple(runtime.queued),
                "active_capture": (None if runtime.active is None
                                   else runtime.active.ticket.capture_signature),
                "scheduler_active": scheduler_runtime.coordinator.active,
                "gpu_owner": (None if "gpu" not in scheduler_runtime.coordinator._resource_owners
                              else scheduler_runtime.coordinator._resource_owners[
                                  "gpu"
                              ].key),
                "host_active": host_status,
                "coverage_invariant": scheduler_runtime.watches.get(
                    scope_editor_key,
                ).coverage_invariant,
                "input_graph_covered": scheduler_runtime.watches.get(
                    scope_editor_key,
                ).input_graph_covered,
                "target_grade_pointer": scheduler_runtime.watches.get(
                    scope_editor_key,
                ).target_grade_pointer,
                "target_kernel_pointer": scheduler_runtime.watches.get(
                    scope_editor_key,
                ).target_kernel_pointer,
                "target_pointers_captured_as_inputs": tuple(sorted(
                    pointer for pointer in (
                        scheduler_runtime.watches[scope_editor_key].target_grade_pointer,
                        scheduler_runtime.watches[scope_editor_key].target_kernel_pointer,
                    ) if pointer is not None
                    and pointer in scheduler_runtime.dependencies.get(scope_editor_key, ())
                )),
                "output_only_pointers": tuple(sorted(
                    scheduler_runtime.watches[scope_editor_key].output_only_pointers
                )),
                "dependency_pointers": tuple(sorted(
                    scheduler_runtime.dependencies.get(scope_editor_key, ())
                )),
                "source_epoch": scheduler_runtime.source_epochs.get(scope_editor_key),
                "invalidations": scope_invalidations[-5:],
                "accepted_signature": measure["accepted_signature"],
                "elapsed_since_acceptance_seconds": (
                    time.monotonic_ns() - accepted_at_ns
                ) / 1e9,
            }
            assert clock.now() < publication_deadline, (
                label, "timed out waiting for the matching vectorscope trace",
                diagnostics, pointer.diagnostics(), stack_jobs,
            )
            assert nodes._gesture_token(window.as_pointer()) is not None
            yield 0.01
        assert runtime.payloads[scope_editor_key].settings == pointer.settings(shared), label
        ticket = runtime.demand(scope_editor_key)
        samples = runtime._cached_samples(ticket.capture_signature)
        settings = pointer.settings(shared)
        processed = expected_grade.analyze(settings, samples)[0]
        expected = scope_analysis.analyze(processed, np.eye(3), settings.space)
        np.testing.assert_allclose(state().rgba, expected, rtol=0., atol=1e-5,
                                   err_msg=label)
        published_at = measure["published_at"]
        published_at_ns = measure["published_at_ns"]
        assert published_at is not None, (label, "no current plot publication receipt")
        assert published_at_ns is not None
        elapsed = (published_at_ns - accepted_at_ns) / 1e9
        direct_publications = measure["direct_publications_ns"]
        expected_direct_nodes = {node.as_pointer() for node in direct_nodes}
        while (set(direct_publications) != expected_direct_nodes
               and clock.now() < publication_deadline):
            assert nodes._gesture_token(window.as_pointer()) is not None, (
                label, "Gizmo drag ended before direct Grade publication",
            )
            assert not measure["stack_started_early"], (
                label, "Stack helper started before direct Grade publication", stack_jobs,
            )
            yield 0.01
        assert set(direct_publications) == expected_direct_nodes, (
            label, "direct Grade outputs did not publish during the Gizmo drag",
            measure, kernel_publications,
            {key: task.kind for key, task in scheduler_runtime.coordinator._tasks.items()},
        )
        measure["direct_publication_seconds"] = (
            max(direct_publications.values()) - accepted_at_ns
        ) / 1e9
        active_helper_progress = False
        active_helper_yielded = False
        if held_stack_job is not None and held_stack_job.started:
            active_helper_progress = (not held_stack_job.cancel_requested
                                      and held_stack_job.retired_at is None)
            active_helper_yielded = not active_helper_progress
            input_captures = capture_jobs.count("input") - captures_before["input"]
            assert active_helper_yielded, (
                label, "obsolete Stack helper remained active after its Grade changed",
            )
        direct_signature = nodes._settings_signature_for(shared)
        stack_signature = nodes._settings_signature_for(stack_node)
        assert any(item["settings_signature"] == direct_signature
                   and item["time"] == published_at for item in scope_publications), (
            label, direct_signature, scope_publications,
        )
        assert not measure["stack_started_early"], (
            label, "Stack helper started before matching plot publication", stack_jobs,
        )
        pointer.event_at("LEFTMOUSE", "RELEASE", end)
        if held_stack_job is not None:
            held_stack_job.finish_allowed = True
        yield from wait_for(
            lambda: nodes._gesture_token(window.as_pointer()) is None,
            label + " Gizmo drag did not finish",
        )
        yield from wait_for(stack_is_current, label + " Stack did not reach full quality")
        yield from wait_for(
            scope_samples_current,
            label + " scope did not settle after Stack publication",
        )
        if held_stack_job is not None:
            assert held_stack_job.retired
        assert nodes._settings_signature_for(stack_node) == stack_signature
        assert_publication_order(direct_signature, stack_signature, label)
        active_drag_measure = None
        return {
            "seconds": elapsed, "signature": direct_signature,
            "direct_publication_seconds": measure["direct_publication_seconds"],
            "active_helper_progress": active_helper_progress,
            "active_helper_yielded": active_helper_yielded,
            "input_captures": capture_jobs.count("input") - captures_before["input"],
        }

    kernel_publications.clear()
    scope_publications.clear()
    shared.pg_grade.pg_linear.exposure += 0.125
    panel_direct_signature = nodes._settings_signature_for(shared)
    panel_stack_signature = nodes._settings_signature_for(stack_node)
    yield from wait_for(
        lambda: any(item["settings_signature"] == panel_direct_signature
                    for item in scope_publications),
        "Shared Grade panel edit did not publish its Linear vectorscope trace",
    )
    yield from wait_for(stack_is_current, "Panel edit did not refresh the dependent Stack")
    yield from wait_for(
        scope_samples_current,
        "Shader scope did not settle after the panel Stack publication",
    )
    assert_publication_order(
        panel_direct_signature, panel_stack_signature, "panel Grade edit",
    )
    report["grade_stack_panel_publication_order"] = True

    kernel_publications.clear()
    scope_publications.clear()
    queued_drag = yield from drag_linear_and_measure("queued Stack Linear drag")
    report["grade_stack_drag_queued_seconds"] = queued_drag["seconds"]
    report["grade_stack_drag_queued_direct_publication_seconds"] = (
        queued_drag["direct_publication_seconds"]
    )
    report["grade_stack_drag_queued_input_captures"] = queued_drag["input_captures"]
    assert queued_drag["input_captures"] == 0
    report["grade_stack_direct_publication_order"] = True

    hold_next_stack_job = True
    shared.pg_grade.pg_linear.exposure += 0.25
    yield from wait_for(
        lambda: (held_stack_job is not None and held_stack_job.started
                 and not held_stack_job.cancel_requested),
        "Stack GPU helper did not start before the second drag",
    )
    assert held_stack_job is not None
    kernel_publications.clear()
    scope_publications.clear()
    active_drag = yield from drag_linear_and_measure("active Stack Linear drag")
    report["grade_stack_drag_active_seconds"] = active_drag["seconds"]
    report["grade_stack_drag_active_direct_publication_seconds"] = (
        active_drag["direct_publication_seconds"]
    )
    report["grade_stack_active_helper_progress"] = active_drag["active_helper_progress"]
    report["grade_stack_active_helper_yielded"] = active_drag["active_helper_yielded"]
    report["grade_stack_drag_active_input_captures"] = active_drag["input_captures"]
    assert active_drag["input_captures"] == 0
    assert (report["grade_stack_active_helper_progress"]
            or report["grade_stack_active_helper_yielded"])
    report["grade_stack_latest_result_current"] = stack_is_current()
    assert report["grade_stack_latest_result_current"]
    stack_lane.host_owner = original_stack_owner
    scheduler_runtime._dispatch = original_scope_dispatch
    scheduler_runtime.invalidate = original_scope_invalidate
    nodes._replace_node_kernel = original_replace_kernel
    nodes._grade_changed = original_grade_changed
    nodes._publish_grade_parameters = original_publish_grade_parameters

    # A uniform blue source has no reliable white-drag response after the
    # active handle edit. Give the cohort two visible chroma samples first.
    for loop, item in zip(mesh.loops, uv.uv):
        item.vector = (0.25 if mesh.vertices[loop.vertex_index].co.x < 0 else 0.75, 0.5)
    mesh.update()
    mesh.update_tag()
    yield from wait_for(
        lambda: (payload := scheduler_runtime.payloads.get(scope_editor_key)) is not None
        and mixed_peaks(state(), payload.settings) is not None,
        "Shared Shader scope did not plot both chroma samples before source-white drag",
    )

    def check_mixed_trace(before, edited, target, delta):
        # Compression can move red and blue in different directions. The gesture
        # steers the weighted target selected on press, not the brightest bin.
        pixels = np.column_stack((target.rgb, np.ones(len(target.weights))))
        to_rec709 = scope_analysis.linear_to_rec709(edited.space)

        def position(settings):
            rgb = expected_grade.analyze(settings, pixels)[0]
            cb, cr = scope_analysis._project(rgb[:, :3], np.eye(3), to_rec709)
            return target.weights @ np.column_stack((cb, cr))

        movement = position(edited) - position(before)
        assert movement @ delta > 0, ("mixed target moved against drag", movement, delta)
        ticket = scheduler_runtime.demand(scope_editor_key)
        samples = scheduler_runtime._cached_samples(ticket.capture_signature)
        processed = expected_grade.analyze(edited, samples)[0]
        expected = scope_analysis.analyze(processed, np.eye(3), edited.space)
        np.testing.assert_allclose(state().rgba, expected, rtol=0., atol=1e-5)

    captures = len(capture_jobs)
    baseline = pointer.settings(grade)
    checkpoint("native shared Shader drag")
    xy = yield from pointer.drag(shared, (-24, 20), check_mixed_trace=check_mixed_trace)
    assert (shared.pg_grade.pg_linear.source_x, shared.pg_grade.pg_linear.source_y) == xy
    assert pointer.settings(grade) == baseline
    assert len(capture_jobs) == captures, "Shared Shader drag recaptured unchanged inputs"
    report["shared_drag"] = True

    # Sample both sides of the texture in one opaque surface capture, with
    # separate Grade input alpha and surface coverage.
    shared.pg_grade.pg_linear.source_x = 0.3127
    shared.pg_grade.pg_linear.source_y = 0.329
    image.pixels.foreach_set(np.asarray((*red, *blue[:3], 0.125), dtype=np.float32))
    image.update()
    image.update_tag()
    nodes.invalidate_source(image)
    tree.links.new(color.outputs["Alpha"], shared.inputs["Alpha"])
    for loop, item in zip(mesh.loops, uv.uv):
        item.vector = (0.25 if mesh.vertices[loop.vertex_index].co.x < 0 else 0.75, 0.5)
    mesh.update()
    mesh.update_tag()
    ticket = scheduler_runtime.demand(scope_editor_key)
    scope_watch = scheduler_runtime.watches.get(scope_editor_key)
    report["mixed_source_before_wait"] = {
        "capture_jobs": tuple(capture_jobs),
        "image_pointer": image.as_pointer(),
        "image_watched": (scope_watch is not None
                          and image.as_pointer() in scope_watch.images),
        "image_dependency": (image.as_pointer() in scheduler_runtime.dependencies.get(
            scope_editor_key, (),
        )),
        "mesh_pointer": mesh.as_pointer(),
        "mesh_watched": (scope_watch is not None
                         and mesh.as_pointer() in scope_watch.mesh_witnesses),
        "capture_signature": None if ticket is None else ticket.capture_signature,
        "samples_cached": (ticket is not None and scheduler_runtime._cached_samples(
            ticket.capture_signature,
        ) is not None),
        "source_epoch": scheduler_runtime.source_epochs.get(scope_editor_key),
        "scope_update_batches": scope_update_batches[-12:],
    }
    yield from wait_for(
        lambda: (payload := scheduler_runtime.payloads.get(scope_editor_key)) is not None
        and mixed_peaks(state(), payload.settings) is not None,
        "Shader UV capture did not plot both encoded source colors",
    )
    red_density, blue_density = mixed_peaks(
        state(), scheduler_runtime.payloads[scope_editor_key].settings,
    )
    assert red_density > blue_density, (red_density, blue_density)
    report["mixed_trace_rgb"] = True

    # A non-identity tone curve makes tangent edits visible on both plots.
    shared.pg_grade.pg_tone.input_midtones_ev = -1.
    input_captures = capture_jobs.count("input")
    yield from pointer.click_control("tone_tab", shared)
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.tone_histogram is not None,
        "Shared Shader Grade did not publish the Tone histogram",
    )
    histogram = complete_tone_histogram(state())
    yield from wait_for(appearance_current,
                        "Shared Shader Tone did not plot final appearance")
    original_appearance = state().appearance.rgba
    appearance_captures = capture_jobs.count("appearance")
    assert appearance_captures == 0

    shared.pg_grade.pg_tone.input_highlights_ev = -.5
    assert np.isclose(pointer.settings(shared).tone.input_nits[2], 1000. * 2.**-.5)
    yield from wait_for(
        lambda: (value := state()) is not None and value.appearance_status == "current"
        and value.appearance is not None and value.appearance.rgba is not original_appearance,
        "Highlights EV edit did not refresh shared Grade appearance",
    )
    previous_appearance = state().appearance
    panel_edit_started = time.monotonic()
    shared.pg_grade.pg_tone.white_contrast = -1
    yield from wait_for(
        lambda: (value := state()) is not None
        and value.appearance_status in {"retained", "updating"}
        and value.appearance is not None,
        "Tone panel edit did not retain the previous appearance while updating",
    )
    yield from wait_for(
        lambda: appearance_current() and state().appearance.rgba is not previous_appearance.rgba,
        "Tone panel edit did not publish the derived appearance",
    )
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.tone_histogram is not None and value.tone_histogram is not histogram,
        "Tone panel edit did not publish the matching histogram",
    )
    panel_to_current_seconds = time.monotonic() - panel_edit_started
    assert capture_jobs.count("appearance") == appearance_captures == 0
    appearance_captures = capture_jobs.count("appearance")

    before = pointer.settings(shared)
    start = pointer.control_point("white_contrast", shared)
    yield from pointer.press_at(start, "white_contrast", shared)
    drag_started = time.monotonic()
    previous_trace = state().appearance.rgba
    previous_histogram = complete_tone_histogram(state())
    stream_trace = previous_trace
    stream_histogram = previous_histogram
    stream_publication_index = None
    histogram_publication_index = None
    stream_observations = []
    move_count = 48
    for index in range(move_count):
        delta = 58 if index == move_count - 1 else 12 + index * 7 % 37
        end = start[0], start[1] + delta
        pointer.event_at("MOUSEMOVE", "NOTHING", end)
        yield 0.02
        value = state()
        assert value is not None and value.appearance is not None, (
            "Appearance Distribution disappeared during the active drag",
        )
        assert value.tone_histogram is not None, (
            "Tone histogram disappeared during the active drag", value.status,
        )
        stream_observations.append({
            "index": index,
            "white_contrast": pointer.settings(shared).tone.white_contrast,
            "appearance_status": value.appearance_status,
            "trace_identity": id(value.appearance.rgba),
            "tone_status": value.status,
            "histogram_identity": id(value.tone_histogram),
        })
        if value.appearance.rgba is not stream_trace:
            stream_trace = value.appearance.rgba
            if stream_publication_index is None:
                stream_publication_index = index
        if value.tone_histogram is not stream_histogram:
            stream_histogram = value.tone_histogram
            if histogram_publication_index is None:
                histogram_publication_index = index
    report["appearance_drag_stream_observations"] = stream_observations
    assert stream_publication_index is not None, (
        "Appearance Distribution did not publish during the continuous tangent drag",
    )
    assert stream_publication_index < move_count - 1, (
        "Appearance Distribution only published after the drag stream ended",
        stream_publication_index,
    )
    assert histogram_publication_index is not None, (
        "Tone histogram did not publish during the continuous tangent drag",
    )
    assert histogram_publication_index < move_count - 1, (
        "Tone histogram only published after the drag stream ended",
        histogram_publication_index,
    )
    assert pointer.settings(shared).tone.white_contrast > before.tone.white_contrast, (
        "Tone drag did not change the tangent",
    )
    pointer.event_at("LEFTMOUSE", "RELEASE", end)
    edited = pointer.settings(shared)
    assert edited.tone.white_contrast > before.tone.white_contrast
    assert shared.pg_grade.pg_tone.white_contrast == edited.tone.white_contrast
    assert pointer.settings(grade) == baseline
    yield from wait_for(
        lambda: (value := state()) is not None and value.status == "current"
        and value.tone_histogram is not None
        and value.tone_histogram is not previous_histogram,
        "Shared Shader Tone tangent did not refresh the histogram",
    )
    yield from wait_for(
        lambda: appearance_current(previous_trace),
        "Shared Shader Tone tangent did not refresh final appearance",
    )
    drag_to_current_seconds = time.monotonic() - drag_started
    assert capture_jobs.count("input") == input_captures
    assert capture_jobs.count("appearance") == appearance_captures == 0
    report["appearance_timing_seconds"] = {
        "panel_to_current": panel_to_current_seconds,
        "drag_to_current": drag_to_current_seconds,
    }
    report["appearance_retained_during_update"] = True
    report["appearance_complete_grade_analysis"] = True
    report["appearance_final_current_after_drag"] = True
    report["appearance_stream_publication_during_drag"] = True
    report["tone_histogram_stream_publication_during_drag"] = True
    report["shared_tone_gizmo"] = True

    tone_appearance = state().appearance.rgba
    tone_histogram = complete_tone_histogram(state())
    appearance_captures = capture_jobs.count("appearance")
    shared.pg_grade.pg_settings.warp_exposure_stops_0 = -.5
    shared.pg_grade.pg_settings.warp_exposure_stops_4 = -.5
    yield from wait_for(lambda: appearance_current(tone_appearance),
                        "Warp did not change the final Shader Appearance Distribution")
    assert complete_tone_histogram(state()) is not tone_histogram
    assert capture_jobs.count("input") == input_captures
    assert capture_jobs.count("appearance") == appearance_captures == 0
    report["appearance_final_tracks_warp"] = True

    ticket = scheduler_runtime.demand(scope_editor_key)
    samples = scheduler_runtime._cached_samples(ticket.capture_signature)
    settings = pointer.settings(shared)
    processed = expected_grade.analyze(settings, samples)[0]
    expected_vectorscope = scope_analysis.analyze(processed, np.eye(3), settings.space)
    yield from pointer.click_control("linear_tab", shared)
    yield from wait_for(current, "Warp did not publish the Shader Linear vectorscope")
    np.testing.assert_allclose(complete_trace(state()), expected_vectorscope,
                               rtol=0., atol=1e-5)
    yield from pointer.click_control("tone_tab", shared)
    yield from wait_for(appearance_current, "The Shader Tone display did not return after Warp")
    report["vectorscope_final_tracks_warp"] = True

    appearance = shared.pg_grade.pg_settings
    before_chroma = state().appearance.rgba
    appearance.saturation_contrast = 1.8
    appearance.shadow_saturation = -.5
    appearance.highlight_saturation = -.4
    yield from wait_for(lambda: appearance_current(before_chroma),
                        "Shared Shader Tone controls did not refresh final appearance")
    for field, control, delta in (
            ("shadow_saturation", "shadow_saturation", (18, 0)),
            ("highlight_saturation", "highlight_saturation", (18, 0)),
            ("saturation_stops", "saturation_stops", (12, 0)),
            ("saturation_contrast", "contrast_right", (12, 0))):
        before = pointer.settings(shared)
        before_control = state().appearance.rgba
        appearance_captures = capture_jobs.count("appearance")
        edited = yield from pointer.drag_control(control, shared, delta)
        assert getattr(appearance, field) > getattr(before.appearance, field)
        assert edited.linear == before.linear
        # Sparse samples may not include either regional band.
        previous = before_control if field == "saturation_stops" else None
        yield from wait_for(
            lambda: appearance_current(previous) and state().appearance.rgba is not before_control,
            f"{field} did not publish its final appearance",
        )
        assert capture_jobs.count("appearance") == appearance_captures == 0
        assert capture_jobs.count("input") == input_captures
        report[field + "_derived_update"] = True

    # Changing only a shape-key weight moves evaluated vertices without
    # changing the base Mesh witness, object transform or input graph.
    checkpoint("shape key coverage")
    obj.shape_key_add(name="Basis", from_mix=False)
    deform = obj.shape_key_add(name="Narrow", from_mix=False)
    for vertex in deform.data:
        vertex.co.x *= 0.5

    def coverage():
        demand = scheduler_runtime.demand(scope_editor_key)
        current_samples = scheduler_runtime._cached_samples(demand.capture_signature)
        return 0.0 if current_samples is None else float(current_samples[..., 3].sum())

    original_mass = coverage()
    assert original_mass > 0.0

    def coverage_refreshed(previous, weight):
        if not appearance_current() or state().status != "current":
            return False
        demand = scheduler_runtime.demand(scope_editor_key)
        if demand.capture_signature == previous.capture_signature:
            return False
        mass = coverage()
        report["shape_key_coverage"] = [weight, original_mass, mass]
        # The factory cube occludes part of the plane. Halving its width
        # reduces the visible area by more than half with this camera.
        if weight == 1.0:
            return 0 < mass < original_mass * .75
        return np.isclose(mass, original_mass, rtol=.05)

    for weight in (1.0, 0.0):
        previous_ticket = scheduler_runtime.demand(scope_editor_key)
        deform.value = weight
        yield from wait_for(
            lambda: coverage_refreshed(previous_ticket, weight),
            f"Shape key weight {weight} did not refresh Shader coverage",
        )
    report["shape_key_refreshed"] = True


sequence = scenario()
started = clock.now()


def request_quit():
    with bpy.context.temp_override(window=window):
        assert bpy.ops.wm.quit_blender("EXEC_DEFAULT") == {"FINISHED"}
    return None


def advance():
    try:
        assert clock.now() - started < 285.0
        return clock.advance(sequence)
    except StopIteration:
        pointer.close()
        report["passed"] = True
        checkpoint("passed")
        bpy.app.timers.register(request_quit, first_interval=0.1, persistent=True)
        return None
    except BaseException:
        report["error"] = traceback.format_exc()
        report["pointer_trace"] = pointer.diagnostics()
        report["capture_jobs"] = tuple(capture_jobs)
        runtime = vectorscope_ui._runtime
        scope_key = report.get("scope_editor_key")
        if runtime is not None and scope_key is not None:
            ticket = runtime.demand(scope_key)
            payload = runtime.payloads.get(scope_key)
            samples = (None if ticket is None else
                       runtime._cached_samples(ticket.capture_signature))
            trace = runtime.linear_plot(scope_key)
            report["scope_failure"] = {
                "source_epoch": runtime.source_epochs.get(scope_key),
                "capture_signature": (None if ticket is None
                                      else ticket.capture_signature),
                "payload_source_epoch": (None if payload is None
                                         else payload.source_epoch),
                "samples_cached": samples is not None,
                "sample_shape": None if samples is None else tuple(samples.shape),
                "sample_alpha_nonzero": (0 if samples is None else
                                         int(np.count_nonzero(samples[..., 3]))),
                "sample_alpha_sum": (0.0 if samples is None else
                                     float(samples[..., 3].sum())),
                "sample_rgb_min": (None if samples is None else
                                   samples[..., :3].min(axis=(0, 1)).tolist()),
                "sample_rgb_max": (None if samples is None else
                                   samples[..., :3].max(axis=(0, 1)).tolist()),
                "trace_nonzero": (0 if trace is None else
                                  int(np.count_nonzero(trace[..., 3]))),
                "trace_max": (0.0 if trace is None else float(trace[..., 3].max())),
            }
        try:
            pointer.close()
        except BaseException as error:
            report["cleanup_error"] = str(error)
        checkpoint("failed")
        print(report["error"], flush=True)
        os._exit(1)


bpy.app.timers.register(advance, first_interval=0.2, persistent=True)
