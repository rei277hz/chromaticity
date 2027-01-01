"""Verify continuous native animation rendering with per-frame Grade preflight."""

import addon_utils
import asyncio
from contextlib import closing
import importlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np


started_at = time.monotonic()
repository, report_path, mode = sys.argv[sys.argv.index("--") + 1:]
repository, report_path = Path(repository), Path(report_path)
bpy.context.preferences.extensions.repos.new(
    name="Perceptual Grade animation test", module="pg_grade_animation",
    custom_directory=str(repository),
)
extension = importlib.import_module("bl_ext.pg_grade_animation.perceptual_grade")
application = importlib.import_module(extension.__name__ + ".application")
nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
addon_utils.enable(extension.__name__, default_set=False)
runtime = application._runtime


def pump_lifecycle_recovery(*, timeout=120):
    deadline = time.monotonic() + timeout
    while runtime.scheduler.phase != "ready" and time.monotonic() < deadline:
        runtime._scheduler_tick()
        time.sleep(.01)
    assert not nodes._lifecycle.reset_pending
    assert runtime.scheduler.phase == "ready", runtime.scheduler.pending()


def pump_frame_reconciliation(scene_identity, *, timeout=10):
    deadline = time.monotonic() + timeout
    while scene_identity in nodes._frame_reconcile_scenes and time.monotonic() < deadline:
        runtime._scheduler_tick()
        time.sleep(.01)
    assert scene_identity not in nodes._frame_reconcile_scenes


# The script can run before Blender pumps the addon timer after enable.
pump_lifecycle_recovery()
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.use_compositing = True
scene.render.compositor_device = "CPU"
scene.render.compositor_precision = "FULL"
scene.render.threads_mode = "FIXED"
scene.render.threads = 2
scene.eevee.taa_render_samples = 1
scene.render.resolution_x = 16
scene.render.resolution_y = 16
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

old_auto_key = scene.tool_settings.use_keyframe_insert_auto
old_compositing_group = scene.compositing_node_group
old_frame = scene.frame_current
old_subframe = float(scene.frame_subframe)
old_range = (scene.frame_start, scene.frame_end, scene.frame_step)
for obj in tuple(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

material = bpy.data.materials.new("Animated Grade test material")
material.use_nodes = True
shader_node = nodes.create_per_node_node(material.node_tree)
rgb = material.node_tree.nodes.new("ShaderNodeRGB")
rgb.outputs["Color"].default_value = (0.04, 0.08, 0.12, 1.0)
emission = material.node_tree.nodes.new("ShaderNodeEmission")
material_output = material.node_tree.nodes.get("Material Output")
material.node_tree.links.new(rgb.outputs["Color"], shader_node.inputs["Color"])
material.node_tree.links.new(shader_node.outputs["Color"], emission.inputs["Color"])
material.node_tree.links.new(emission.outputs["Emission"], material_output.inputs["Surface"])

mesh = bpy.data.meshes.new("Animated Grade test mesh")
mesh.from_pydata(((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)), (), ((0, 1, 2, 3),))
mesh.update()
obj = bpy.data.objects.new("Animated Grade test object", mesh)
scene.collection.objects.link(obj)
obj.data.materials.append(material)
camera_data = bpy.data.cameras.new("Animated Grade test camera")
camera_data.type = "ORTHO"
camera_data.ortho_scale = 2.8
camera = bpy.data.objects.new("Animated Grade test camera", camera_data)
scene.collection.objects.link(camera)
camera.location = (0.0, 0.0, 5.0)
scene.camera = camera

compositor_tree = bpy.data.node_groups.new(
    "Animated Grade test compositor", nodes.COMPOSITOR_TREE,
)
compositor_tree.interface.new_socket(
    name="Image", in_out="OUTPUT", socket_type="NodeSocketColor",
)
compositor_output = compositor_tree.nodes.new("NodeGroupOutput")
compositor_source = compositor_tree.nodes.new("CompositorNodeRLayers")
compositor_source.scene = scene
compositor_source.layer = scene.view_layers[0].name
compositor_node = nodes.create_per_node_node(compositor_tree)
compositor_tree.links.new(compositor_source.outputs["Image"], compositor_node.inputs["Color"])
compositor_tree.links.new(compositor_node.outputs["Color"], compositor_output.inputs["Image"])
scene.compositing_node_group = compositor_tree
PASSTHROUGH_EFFECT = "Animated Grade active passthrough"
if hasattr(scene, "compositor_effects"):
    passthrough = bpy.data.node_groups.new(PASSTHROUGH_EFFECT, nodes.COMPOSITOR_TREE)
    for direction in ("INPUT", "OUTPUT"):
        passthrough.interface.new_socket(name="Image", in_out=direction, socket_type="NodeSocketColor")
    passthrough.links.new(
        passthrough.nodes.new("NodeGroupInput").outputs["Image"],
        passthrough.nodes.new("NodeGroupOutput").inputs["Image"],
    )
    graded_effect = scene.compositor_effects.active
    active_effect = scene.compositor_effects.new(PASSTHROUGH_EFFECT)
    active_effect.node_group = passthrough
    active_effect.is_active = True
    assert scene.compositing_node_group == passthrough
    assert compositor_node in nodes._scene_grade_nodes(scene, compositor_mode="render")
    graded_effect.enable_for_render = False
    assert compositor_node not in nodes._scene_grade_nodes(scene, compositor_mode="render")
    assert compositor_node in nodes._scene_grade_nodes(scene, compositor_mode="preview")
    graded_effect.enable_for_render = True

failures = nodes._refresh_nodes((shader_node, compositor_node))
assert not failures, failures
failures = nodes._drain_preparations()
assert not failures, failures

# A queued preparation belongs to the shared Grade until its final user leaves.
shared_grade = nodes._make_grade()
removed_user = nodes.create_node(material.node_tree)
remaining_user = nodes.create_node(material.node_tree)
removed_user.pg_grade = remaining_user.pg_grade = shared_grade
shared_grade.pg_linear.exposure = 0.375
source = nodes._record_for(remaining_user)["source"]
assert nodes._record_for(removed_user)["source"] is source
key = nodes._consistency_task_key(source)
assert runtime.scheduler.has(key)
material.node_tree.nodes.remove(removed_user)
assert runtime.scheduler.has(key)
assert tuple(record["node"] for record in nodes._publication_records(source, "grade")) == (
    remaining_user,
)
deadline = time.monotonic() + 10
while runtime.scheduler.has(key) and time.monotonic() < deadline:
    runtime._scheduler_tick()
    time.sleep(.01)
assert nodes._node_kernel_current(remaining_user)
material.node_tree.nodes.remove(remaining_user)
bpy.data.node_groups.remove(shared_grade)

# Auto Key captures the current frame for the current Grade fields. Warp handles
# are projected by the authoring callback while keyframes retain the requested
# frame and path. Toning pair gestures share the same undo/keyframe adapter.
scene.frame_set(6)
scene.tool_settings.use_keyframe_insert_auto = True
window_key = 744
shader_node.toe_lift_ev = -1
tone_gesture = nodes._begin_gizmo_gesture(window_key, shader_node, ("toe_lift_ev",))
assert nodes._edit_gizmo_gesture(window_key, tone_gesture, shader_node, (1.75,))
assert shader_node.toe_lift_ev == 1.75
nodes._cancel_color_gesture(window_key, tone_gesture)
assert shader_node.toe_lift_ev == -1
shader_node.property_unset("toe_lift_ev")
gesture_token = nodes._begin_gesture(window_key, shader_node)
assert gesture_token in nodes._gesture_keyframe_baselines
shader_node.exposure = 1.25
shader_node.warp_radial_hue_offset_1 = 30.0
assert abs(shader_node.warp_radial_hue_offset_1 - 30.0) < 1e-6
scene.frame_set(8)
scene.tool_settings.use_keyframe_insert_auto = False
nodes._end_gesture(window_key, gesture_token)
animation_data = material.node_tree.animation_data
assert animation_data is not None and animation_data.action is not None
strip = animation_data.action.layers[0].strips[0]
exposure_path = shader_node.path_from_id() + '.exposure'
curve = next(item for item in strip.channelbag(animation_data.action_slot).fcurves
             if item.data_path == exposure_path)
assert any(abs(point.co.x - 6) < 1e-6 and abs(point.co.y - 1.25) < 1e-6
           for point in curve.keyframe_points)
warp_path = shader_node.path_from_id() + '.warp_radial_hue_offset_1'
warp_curve = next(item for item in strip.channelbag(animation_data.action_slot).fcurves
                  if item.data_path == warp_path)
assert any(abs(point.co.x - 6) < 1e-6 and abs(point.co.y - 30.0) < 1e-6
           for point in warp_curve.keyframe_points)

fields = ('toning_a_0', 'toning_b_0')
keyframe_frame = scene.frame_current
scene.tool_settings.use_keyframe_insert_auto = True
gesture_token = nodes._begin_pair_gesture(window_key, shader_node, shader_node, shader_node, fields)
assert gesture_token is not None
assert nodes._edit_color_gesture(window_key, gesture_token, shader_node, (0.75, 0.0))
assert nodes._end_color_gesture(window_key, gesture_token, shader_node)
assert (shader_node.toning_a_0, shader_node.toning_b_0) == (0.75, 0.0)
pair_paths = tuple(shader_node.path_from_id(name) for name in fields)
pair_curves = tuple(item for item in strip.channelbag(animation_data.action_slot).fcurves
                    if item.data_path in pair_paths)
assert tuple(item.data_path for item in pair_curves) == pair_paths[:1]
assert tuple(pair_curves[0].keyframe_points[0].co) == (keyframe_frame, 0.75)
# A direct adapter drag can survive a full frame round trip. Cancellation
# must leave the newly evaluated controls alone even at the same frame number.
gesture_token = nodes._begin_pair_gesture(window_key, shader_node, shader_node, shader_node, fields)
assert nodes._edit_color_gesture(window_key, gesture_token, shader_node, (1.25, .5))
scene.frame_set(9)
scene.frame_set(keyframe_frame)
shader_node.toning_a_0 = .625
nodes._cancel_color_gesture(window_key, gesture_token)
assert shader_node.toning_a_0 == .625
assert nodes._gesture_token(window_key) is None
shader_node.toning_a_0 = .75
shader_node.property_unset("toning_b_0")
gesture_token = nodes._begin_pair_gesture(window_key, shader_node, shader_node, shader_node, fields)
assert gesture_token is not None
assert nodes._edit_color_gesture(window_key, gesture_token, shader_node, (1.25, 0.5))
nodes._cancel_color_gesture(window_key, gesture_token)
assert not nodes._edit_color_gesture(window_key, gesture_token, shader_node, (1.5, 1.0))
assert not nodes._end_color_gesture(window_key, gesture_token, shader_node)
assert gesture_token not in nodes._gesture_keyframe_baselines
assert (shader_node.toning_a_0, shader_node.toning_b_0) == (0.75, 0.0)
assert not shader_node.is_property_set("toning_b_0")
assert tuple(item.data_path for item in strip.channelbag(animation_data.action_slot).fcurves if item.data_path in pair_paths) == pair_paths[:1]
assert tuple(pair_curves[0].keyframe_points[0].co) == (keyframe_frame, 0.75)
with patch.object(nodes, "_grade_settings_changed",
                  side_effect=(RuntimeError("reset notification failed"), None)):
    try:
        nodes._reset_controls(window_key, shader_node, "TONING")
        raise AssertionError("Expected reset failure")
    except RuntimeError as error:
        assert str(error) == "reset notification failed"
assert nodes._gesture_token(window_key) is None
assert shader_node.toning_a_0 == .75 and not shader_node.is_property_set("toning_b_0")
assert tuple(pair_curves[0].keyframe_points[0].co) == (keyframe_frame, 0.75)
# An error after the second group's write and a rejected rollback must keep
# both original groups and the exclusive edit until the next verified retry.
shader_node.midtone_contrast = .125
shader_node.saturation_stops = .25
reset_baseline = nodes._property_values(shader_node, (*nodes._TONE_FIELDS, *nodes._APPEARANCE_FIELDS))
with patch.object(nodes, "_grade_settings_changed", side_effect=(RuntimeError("reset failed"), None)), \
        patch.object(nodes, "_restore_gesture_fields", return_value=False):
    try:
        nodes._reset_controls(window_key, shader_node, "TONE", page=True)
        raise AssertionError("Expected reset failure")
    except RuntimeError as error:
        assert str(error) == "reset failed"
    assert nodes.gesture_policy.cancellation(nodes._gesture_state, window_key) == "retry"
    assert not nodes._reset_controls(window_key + 1, shader_node, "TONE")
    assert nodes._begin_pair_gesture(window_key + 1, shader_node, shader_node, shader_node, fields) is None
assert nodes._settle_gesture_cancellation(window_key)
assert nodes._property_values(shader_node, (*nodes._TONE_FIELDS, *nodes._APPEARANCE_FIELDS)) == reset_baseline
assert nodes._gesture_token(window_key) is None
shader_node.property_unset("midtone_contrast")
shader_node.property_unset("saturation_stops")
assert nodes._reset_controls(window_key, shader_node, "TONING")
assert shader_node.toning_a_0 == 0.0
assert tuple(pair_curves[0].keyframe_points[0].co) == (keyframe_frame, 0.0)
assert tuple(item.data_path for item in strip.channelbag(animation_data.action_slot).fcurves
             if item.data_path in pair_paths) == pair_paths[:1]
strip.channelbag(animation_data.action_slot).fcurves.remove(pair_curves[0])
shader_node.property_unset("toning_a_0")
scene.tool_settings.use_keyframe_insert_auto = False

stack = nodes.create_stack_node(material.node_tree)
# Output belongs to the Stack, even with no entry selected.
assert stack.compression_enabled
stack.compression_enabled = False
assert nodes._begin_gizmo_gesture(window_key, stack, ("compression_reach",)) is None
stack.compression_enabled = True
output_token = nodes._begin_gizmo_gesture(window_key, stack, ("compression_reach",))
assert output_token is not None
assert nodes._edit_gizmo_gesture(window_key, output_token, stack, (-2.5,))
assert stack.compression_reach == 0.
nodes._cancel_color_gesture(window_key, output_token)
assert stack.compression_reach == 1.
stack.clip_negative = True
assert nodes._reset_gizmo_page(window_key, stack, "OUTPUT")
assert nodes._output_settings(stack) == nodes.OutputSettings()
first_grade = nodes._make_grade()
second_grade = nodes._make_grade()
for grade in (first_grade, first_grade, second_grade):
    stack.pg_stack_entries.add().grade = grade
assert stack.compression_enabled
output_token = nodes._begin_gizmo_gesture(window_key, stack, ("compression_reach",))
assert nodes._edit_gizmo_gesture(window_key, output_token, stack, (.5,))
stack.pg_active_index = 2
assert nodes._end_color_gesture(window_key, output_token, stack)
assert nodes._scope_output_settings(stack)[1].compression_reach == .5
assert not hasattr(first_grade.pg_settings, "compression_reach")
shared = nodes.create_node(material.node_tree)
shared.pg_grade = first_grade
assert shared.compression_enabled
output_token = nodes._begin_gizmo_gesture(window_key, shared, ("compression_reach",))
assert nodes._edit_gizmo_gesture(window_key, output_token, shared, (.25,))
assert shared.compression_reach == .25 and stack.compression_reach == .5
shared.compression_enabled = False
assert nodes._gesture_token(window_key) is None
assert shared.compression_reach == 1.
assert not nodes._edit_gizmo_gesture(window_key, output_token, shared, (.1,))
material.node_tree.nodes.remove(shared)
first_grade.pg_settings.toning_a_0 = -1.0
for next_index in (1, 2):
    stack.pg_active_index = 0
    gesture_token = nodes._begin_pair_gesture(window_key, stack, first_grade, first_grade.pg_settings, fields)
    assert gesture_token is not None
    assert nodes._edit_color_gesture(window_key, gesture_token, stack, (1.0, 0.5))
    assert (first_grade.pg_settings.toning_a_0, first_grade.pg_settings.toning_b_0) == (1.0, 0.5)
    stack.pg_active_index = next_index
    assert nodes._gesture_token(window_key) is None
    assert not nodes._edit_color_gesture(window_key, gesture_token, stack, (1.5, 1.0))
    assert (first_grade.pg_settings.toning_a_0, first_grade.pg_settings.toning_b_0) == (-1.0, 0.0)
    assert (second_grade.pg_settings.toning_a_0, second_grade.pg_settings.toning_b_0) == (0.0, 0.0)

# Reset starts a new mouse trajectory. Switching Stack entries still cancels
# to the original press, including changes made before the reset.
stack.pg_active_index = 2
settings = second_grade.pg_settings
shape_fields = tuple(nodes._WARP_SHAPE_FIELDS)
settings.warp_midpoint_hue_0 = 10.
initial = nodes._property_values(settings, shape_fields)
initial_by_name = dict(initial)
initial_warp = nodes._warp_settings(settings)
other = nodes._warp_settings(first_grade.pg_settings)
gesture_token = nodes._begin_gizmo_gesture(window_key, stack, ("warp_midpoint_hue_0",))
assert nodes._edit_gizmo_gesture(window_key, gesture_token, stack, (90.,))
after_midpoint = nodes._property_values(settings, shape_fields)
after_midpoint_by_name = dict(after_midpoint)
assert nodes._warp_settings(settings).radial_hue_offset == initial_warp.radial_hue_offset
assert nodes._warp_settings(settings).radial_density == initial_warp.radial_density
for name, (field, anchor) in nodes._WARP_SHAPE_FIELDS.items():
    if (field, anchor) == ("midpoint_hue", 0):
        assert after_midpoint_by_name[name] == 90.
    else:
        assert after_midpoint_by_name[name] == initial_by_name[name], name
assert nodes._edit_gizmo_gesture(window_key, gesture_token, stack, (0.,), rebase=True)
reset = nodes._warp_settings(settings)
assert nodes._edit_gizmo_gesture(window_key, gesture_token, stack, (-90.,))
assert nodes._edit_gizmo_gesture(window_key, gesture_token, stack, (0.,))
assert nodes._warp_settings(settings) == reset
stack.pg_active_index = 1
assert nodes._gesture_token(window_key) is None
assert nodes._property_values(settings, shape_fields) == initial
assert nodes._warp_settings(first_grade.pg_settings) == other
material.node_tree.nodes.remove(stack)
for grade in (first_grade, second_grade):
    bpy.data.node_groups.remove(grade)

gate = nodes._grade_resources.gate
scene_identity = scene.as_pointer()
with gate.callback():
    scene.frame_set(8, subframe=0.25)
    scene.frame_set(8)
    assert scene_identity in nodes._frame_reconcile_scenes
original_host = gate._bpy
try:
    for job, locked, modal in (
        ("OBJECT_BAKE", False, None),
        ("SHADER_COMPILATION", False, None),
        (None, True, None),
        (None, False, "OBJECT_OT_bake_image"),
    ):
        operators = () if modal is None else (SimpleNamespace(bl_idname=modal),)
        manager = SimpleNamespace(is_interface_locked=locked, windows=(
            SimpleNamespace(modal_operators=operators),
        ))
        gate._bpy = SimpleNamespace(
            app=SimpleNamespace(is_job_running=lambda name: name == job),
            data=SimpleNamespace(window_managers=(manager,)),
        )
        nodes._advance_frame_reconciliation()
        assert scene_identity in nodes._frame_reconcile_scenes, (job, locked, modal)
finally:
    gate._bpy = original_host
pump_frame_reconciliation(scene_identity)

# Observation failure, reentrant evaluation, and a deferred Bake each retain
# the obligation. Even a re-post at the same time is a distinct evaluation.
with patch.object(nodes, "_frame_reconcile_scenes", {}):
    nodes._observe_evaluated_frame(scene)
    with patch.object(nodes.timing_recording, "measure", side_effect=RuntimeError("timing failed")):
        nodes._frame_reconcile_tick()
    assert scene_identity in nodes._frame_reconcile_scenes

    def repost(*args, **kwargs):
        nodes._observe_evaluated_frame(scene)
        return ()

    with patch.object(nodes, "_refresh_nodes", side_effect=repost), \
            patch.object(nodes._bake, "reconcile_in_scope") as reconcile:
        nodes._frame_reconcile_tick()
        reconcile.assert_not_called()
    assert scene_identity in nodes._frame_reconcile_scenes
    with patch.object(nodes._bake, "reconcile_in_scope", side_effect=nodes.PublicationDeferred("busy")):
        nodes._frame_reconcile_tick()
    assert scene_identity in nodes._frame_reconcile_scenes
    with patch.object(nodes._bake, "reconcile_in_scope", side_effect=RuntimeError("Bake failed")), \
            patch.object(nodes, "_block_nodes") as protect:
        nodes._frame_reconcile_tick()
        protect.assert_called_once()
    assert scene_identity in nodes._frame_reconcile_scenes
    nodes._frame_reconcile_tick()
    assert scene_identity not in nodes._frame_reconcile_scenes

scene.tool_settings.use_keyframe_insert_auto = old_auto_key
failures = nodes._refresh_nodes((shader_node, compositor_node))
assert not failures, failures
failures = nodes._drain_preparations()
assert not failures, failures

for frame, exposure in ((1, 0.0), (3, 2.0)):
    scene.frame_set(frame)
    shader_node.exposure = exposure
    compositor_node.exposure = exposure
    shader_node.toe_lift_ev = -1 if frame == 1 else 1
    shader_node.warp_radial_hue_offset_1 = -15.0 if frame == 1 else 15.0
    shader_node.warp_neutral_protection = .25 if frame == 1 else .75
    compositor_node.toning_a_1 = 0.0 if frame == 1 else 0.125
    assert material.node_tree.keyframe_insert(data_path=exposure_path, frame=frame)
    tone_path = shader_node.path_from_id() + ".toe_lift_ev"
    assert material.node_tree.keyframe_insert(data_path=tone_path, frame=frame)
    warp_path = shader_node.path_from_id() + ".warp_radial_hue_offset_1"
    assert material.node_tree.keyframe_insert(data_path=warp_path, frame=frame)
    protection_path = shader_node.path_from_id("warp_neutral_protection")
    assert material.node_tree.keyframe_insert(data_path=protection_path, frame=frame)
    compositor_path = compositor_node.path_from_id() + ".exposure"
    assert compositor_tree.keyframe_insert(data_path=compositor_path, frame=frame)
    toning_path = compositor_node.path_from_id() + ".toning_a_1"
    assert compositor_tree.keyframe_insert(data_path=toning_path, frame=frame)


def action_curve(owner, data_path):
    animation_data = owner.animation_data
    strip = animation_data.action.layers[0].strips[0]
    return next(item for item in strip.channelbag(animation_data.action_slot).fcurves
                if item.data_path == data_path)


# A known locked second channel must stop the batch before the first insertion.
tone_curve = action_curve(material.node_tree, tone_path)
tone_curve.lock = True
try:
    edits = (("exposure", shader_node.exposure), ("toe_lift_ev", shader_node.toe_lift_ev))
    try:
        nodes._insert_node_keyframes(shader_node, edits, 12., nodes._animation_binding(shader_node))
        raise AssertionError("Locked channel did not block the batch")
    except RuntimeError as error:
        assert "channel" in str(error)
    assert all(key.co.x != 12. for key in action_curve(material.node_tree, exposure_path).keyframe_points)
finally:
    tone_curve.lock = False

# Evaluating the destination changes both channels. Only the authored exposure
# value belongs to the original frame, even when Blender overwrites it first.
scene.frame_set(2, subframe=.25)
scene.tool_settings.use_keyframe_insert_auto = True
gesture_token = nodes._begin_gesture(window_key, shader_node)
shader_node.exposure = 3.5
scene.frame_set(3)
assert shader_node.exposure == 2.0 and shader_node.toe_lift_ev == 1.0
nodes._end_gesture(window_key, gesture_token)
scene.tool_settings.use_keyframe_insert_auto = old_auto_key
assert not shader_node.get(nodes._NODE_ANIMATION_ERROR)
assert shader_node.exposure == 2.0
exposure_curve = action_curve(material.node_tree, exposure_path)
inserted = next(key for key in exposure_curve.keyframe_points if key.co.x == 2.25)
assert inserted.co.y == 3.5
for path in (tone_path, warp_path, protection_path):
    assert all(key.co.x != 2.25 for key in action_curve(material.node_tree, path).keyframe_points)
exposure_curve.keyframe_points.remove(inserted)
exposure_curve.update()


for curve in (action_curve(material.node_tree, exposure_path),
              action_curve(material.node_tree, tone_path),
              action_curve(material.node_tree, warp_path),
              action_curve(material.node_tree, protection_path),
              action_curve(compositor_tree, compositor_path),
              action_curve(compositor_tree, toning_path)):
    for point in curve.keyframe_points:
        point.interpolation = "LINEAR"
for frame, expected in ((1, 0.0), (2, 1.0), (3, 2.0)):
    scene.frame_set(frame)
    assert abs(shader_node.exposure - expected) < 1e-6, (
        frame, shader_node.exposure, expected,
    )
    assert shader_node.toe_lift_ev == expected - 1.0, (
        frame, shader_node.toe_lift_ev, expected,
    )
    assert abs(compositor_node.exposure - expected) < 1e-6, (
        frame, compositor_node.exposure, expected,
    )
    assert abs(shader_node.warp_radial_hue_offset_1 - (expected * 15.0 - 15.0)) < 1e-6
    assert abs(shader_node.warp_neutral_protection - (.25 + .25 * expected)) < 1e-6
    assert abs(compositor_node.toning_a_1 - expected * .0625) < 1e-6
animated_nodes, _, _ = nodes._animation_snapshot(scene)
assert shader_node in animated_nodes and compositor_node in animated_nodes

# Blender should keep node property paths attached to a renamed node.
shader_node.name = "Animated Shader Grade Renamed"
exposure_path = shader_node.path_from_id() + ".exposure"
tone_path = shader_node.path_from_id() + ".toe_lift_ev"
assert len(action_curve(material.node_tree, exposure_path).keyframe_points) == 3
assert len(action_curve(material.node_tree, tone_path).keyframe_points) == 2
warp_path = shader_node.path_from_id() + ".warp_radial_hue_offset_1"
assert len(action_curve(material.node_tree, warp_path).keyframe_points) == 3
assert len(action_curve(compositor_tree,
                        compositor_node.path_from_id() + ".toning_a_1").keyframe_points) == 2

# Exercise the actual .blend persistence boundary for both tree Actions.
scene.frame_start, scene.frame_end, scene.frame_step = (1, 3, 1)
scene.frame_set(2, subframe=0.25)
tree_names = material.name, compositor_tree.name
node_names = shader_node.name, compositor_node.name
saved_file = report_path.parent / "animated-grade-roundtrip.blend"
assert bpy.ops.wm.save_as_mainfile(filepath=str(saved_file)) == {"FINISHED"}
assert bpy.ops.wm.open_mainfile(filepath=str(saved_file)) == {"FINISHED"}
pump_lifecycle_recovery()

scene = bpy.context.scene
material = bpy.data.materials[tree_names[0]]
compositor_tree = bpy.data.node_groups[tree_names[1]]
obj = scene.objects["Animated Grade test object"]
shader_node = material.node_tree.nodes[node_names[0]]
compositor_node = compositor_tree.nodes[node_names[1]]
exposure_path = shader_node.path_from_id() + ".exposure"
tone_path = shader_node.path_from_id() + ".toe_lift_ev"
warp_path = shader_node.path_from_id() + ".warp_radial_hue_offset_1"
compositor_path = compositor_node.path_from_id() + ".exposure"
toning_path = compositor_node.path_from_id() + ".toning_a_1"
assert len(action_curve(material.node_tree, exposure_path).keyframe_points) == 3
assert len(action_curve(material.node_tree, tone_path).keyframe_points) == 2
assert len(action_curve(material.node_tree, warp_path).keyframe_points) == 3
assert len(action_curve(compositor_tree, compositor_path).keyframe_points) == 2
assert len(action_curve(compositor_tree, toning_path).keyframe_points) == 2

scene.frame_set(2, subframe=0.25)
assert abs(shader_node.exposure - 1.25) < 1e-6
assert shader_node.toe_lift_ev == .25
assert abs(compositor_node.exposure - 1.25) < 1e-6
assert abs(shader_node.warp_radial_hue_offset_1 - 3.75) < 1e-6
assert abs(shader_node.warp_neutral_protection - .5625) < 1e-6
assert abs(compositor_node.toning_a_1 - 0.078125) < 1e-6
failures = nodes._refresh_nodes((shader_node, compositor_node))
assert not failures, failures
failures = nodes._drain_preparations()
assert not failures, failures
reopened_nodes, reopened_signatures, _ = nodes._animation_snapshot(scene)
assert shader_node in reopened_nodes and compositor_node in reopened_nodes
assert nodes._animation_outputs_current(reopened_nodes, reopened_signatures) == (True, None)


def check_playback_publication():
    saved_time = scene.frame_current, float(scene.frame_subframe)
    record = nodes._node_stores[shader_node.as_pointer()]
    baseline = record["state"].applied_signature

    def prepared_frame():
        # Frame observation and Grade demand are scheduler-owned. Advance that
        # task before waiting on the coordinator's receipt.
        deadline = time.monotonic() + 10
        while (not nodes._preparation_runtime.pending_for(record["source"])
               and time.monotonic() < deadline):
            runtime._scheduler_tick()
            time.sleep(.01)
        nodes._start_scheduled_preparation(record["source"])
        publications = nodes._preparation_runtime.wait()
        receipt, = (item for item in publications if item.source is record["source"])
        assert receipt.error is None and receipt.quality == "full", receipt.error
        signature = nodes._settings_signature_for(shader_node)
        assert nodes._publication_signature(record, receipt.prepared) == signature
        return receipt, signature

    def check_visible(applied, desired):
        state = record["state"]
        assert state.applied_signature == applied and state.desired_signature == desired, state
        assert shader_node.node_tree[nodes._KERNEL_SIGNATURE] == applied
        assert nodes.node_policy.output_mode(state) == "preview", state
        assert shader_node.get(nodes._NODE_PENDING) == "status.showing_last_good"
        assert not shader_node.use_custom_color

    # Blender can draw a new playhead position while a native reader still
    # owns the previous kernel. Reading the status must not mutate that node.
    assert nodes._pending_message(shader_node) is None
    nodes._compositor_pre(scene)
    try:
        scene.frame_set(2, subframe=.3125)
        assert baseline != nodes._settings_signature_for(shader_node)
        assert record["state"].applied_signature == baseline
        assert nodes._pending_message(shader_node) == nodes.localization.tr(
            "status.showing_last_good")
        assert not shader_node.get(nodes._NODE_PENDING)
        scene.frame_set(saved_time[0], subframe=saved_time[1])
    finally:
        nodes._compositor_post(scene)

    nodes._playback_begin(scene)
    try:
        session = nodes._playback_sessions[scene.as_pointer()]
        nodes._playback_begin(scene)
        assert nodes._playback_sessions[scene.as_pointer()] == session
        scene.frame_set(2, subframe=.375)
        previous, previous_signature = prepared_frame()
        assert previous.playback_session is not None
        nodes._compositor_pre(scene)
        try:
            assert not nodes._handle_preparation_completions((previous,))
            scene.frame_set(2, subframe=.625)
            nodes._playback_end(scene)
            nodes._playback_begin(scene)
            assert record["state"].desired_signature == previous_signature
        finally:
            nodes._compositor_post(scene)

        # The publication timer wins the race against the deferred frame timer.
        # The previous run's receipt is still in its mailbox when this turn begins.
        assert not nodes._handle_preparation_completions(())
        check_visible(baseline, nodes._settings_signature_for(shader_node))
        intermediate, intermediate_signature = prepared_frame()
        assert intermediate.playback_session not in (None, previous.playback_session)

        scene.frame_set(2, subframe=.75)
        assert not nodes._handle_preparation_completions((intermediate,))
        check_visible(intermediate_signature, nodes._settings_signature_for(shader_node))
        delayed, _ = prepared_frame()
        scene.frame_set(2, subframe=.875)
        nodes._playback_end(scene)
        assert not nodes._handle_preparation_completions((delayed,))
        check_visible(intermediate_signature, nodes._settings_signature_for(shader_node))
        failures = nodes._drain_preparations()
        assert not failures, failures
        targets, signatures, _ = nodes._animation_snapshot(scene)
        assert nodes._animation_outputs_current(targets, signatures) == (True, None)
    finally:
        nodes._playback_end(scene)
        scene.frame_set(saved_time[0], subframe=saved_time[1])
        failures = nodes._drain_preparations()
        assert not failures, failures


def check_latest_playback_slot():
    saved_time = scene.frame_current, float(scene.frame_subframe)
    pump_frame_reconciliation(scene.as_pointer())
    assert not nodes._drain_preparations()
    record = nodes._node_stores[shader_node.as_pointer()]
    source = record["source"]
    runtime_preparer = nodes._preparation_runtime
    original_prepare = runtime_preparer.prepare
    original_observer = runtime_preparer.on_event
    started = threading.Event()
    release = threading.Event()
    requests = []

    async def delayed_prepare(payload):
        signature = nodes._preparation_signature(nodes._snapshot_values(payload), payload.space)
        if requests and signature == requests[0] and not started.is_set():
            started.set()
            await asyncio.to_thread(release.wait, 10)
        return await original_prepare(payload)

    def observe(event, **fields):
        if event == "preparation_request" and fields["source_id"] == id(source):
            requests.append(fields["signature"])
        if original_observer is not None:
            original_observer(event, **fields)

    runtime_preparer.prepare = delayed_prepare
    runtime_preparer.on_event = observe
    nodes._playback_begin(scene)
    try:
        scene.frame_set(2, subframe=.40625)
        deadline = time.monotonic() + 10
        while not started.is_set() and time.monotonic() < deadline:
            runtime._scheduler_tick()
            started.wait(.01)
        assert started.is_set(), "The first playback preparation did not start"
        first_signature = record["state"].desired_preparation_signature
        first_grade_signature = record["state"].desired_signature

        scene.frame_set(2, subframe=.65625)
        second_request = nodes._scheduled_preparations[source]
        scene.frame_set(2, subframe=.90625)
        latest_request = nodes._scheduled_preparations[source]
        assert second_request[0] != latest_request[0]
        latest_grade_signature = record["state"].desired_signature
        assert latest_request[0] == record["state"].desired_preparation_signature
        assert requests == [first_signature], requests
        release.set()

        deadline = time.monotonic() + 10
        while latest_request[0] not in requests and time.monotonic() < deadline:
            runtime._scheduler_tick()
            time.sleep(.01)
        assert requests == [first_signature, latest_request[0]], requests
        assert record["state"].desired_signature == latest_grade_signature
        assert record["state"].applied_signature == first_grade_signature
        assert nodes.node_policy.output_mode(record["state"]) == "preview"
        deadline = time.monotonic() + 10
        while (record["state"].applied_signature != latest_grade_signature
               and time.monotonic() < deadline):
            runtime._scheduler_tick()
            time.sleep(.01)
        assert nodes.node_policy.output_allowed(record["state"])
    finally:
        release.set()
        runtime_preparer.prepare = original_prepare
        runtime_preparer.on_event = original_observer
        nodes._playback_end(scene)
        scene.frame_set(saved_time[0], subframe=saved_time[1])
        pump_frame_reconciliation(scene.as_pointer())
        failures = nodes._drain_preparations()
        assert not failures, failures


def check_indirect_shader_grades():
    render = scene.render
    view_layer = scene.view_layers[0]
    saved_time = (scene.frame_current, float(scene.frame_subframe))
    saved_render = (render.engine, render.use_compositing, render.filepath,
                    render.image_settings.file_format)
    saved_cycles = (scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising)
    saved_step = scene.frame_step
    saved_override = view_layer.material_override
    saved_material = obj.data.materials[0]
    inner = bpy.data.collections.new("Animated Grade instance source")
    outer = bpy.data.collections.new("Animated Grade nested collection")
    inner_instance = bpy.data.objects.new("Animated Grade inner instance", None)
    outer_instance = bpy.data.objects.new("Animated Grade outer instance", None)
    plain = bpy.data.materials.new("Animated Grade override base material")

    def render_frames(label):
        discovered = nodes._scene_grade_nodes(scene)
        assert discovered.count(shader_node) == 1, (label, discovered)
        render.filepath = str(report_path.parent / f"grade_{label}_")
        scene.frame_set(1)
        assert bpy.ops.render.render("EXEC_DEFAULT", animation=True) == {"FINISHED"}, label
        samples = []
        for frame in (1, 3):
            path = Path(render.frame_path(frame=frame))
            assert path.is_file(), (label, frame, path)
            image = bpy.data.images.load(str(path), check_existing=False)
            try:
                width, height = image.size
                pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(height, width, 4)
                samples.append(pixels[height // 2, width // 2, :3].copy())
            finally:
                bpy.data.images.remove(image)
        return np.asarray(samples)

    try:
        render.engine = "CYCLES"
        render.use_compositing = False
        render.image_settings.file_format = "OPEN_EXR"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.frame_step = 2
        direct = render_frames("direct")
        assert np.max(np.abs(direct[1] - direct[0])) > .02, direct

        inner.objects.link(obj)
        inner_instance.instance_type = "COLLECTION"
        inner_instance.instance_collection = inner
        outer.objects.link(inner_instance)
        outer_instance.instance_type = "COLLECTION"
        outer_instance.instance_collection = outer
        scene.collection.objects.link(outer_instance)
        scene.collection.objects.unlink(obj)
        assert scene.objects.get(obj.name) is None
        np.testing.assert_allclose(render_frames("instance"), direct, rtol=0, atol=.002)

        scene.collection.objects.unlink(outer_instance)
        scene.collection.objects.link(obj)
        obj.data.materials[0] = plain
        view_layer.material_override = material
        np.testing.assert_allclose(render_frames("override"), direct, rtol=0, atol=.002)
    finally:
        view_layer.material_override = saved_override
        obj.data.materials[0] = saved_material
        if scene.collection.objects.get(obj.name) is None:
            scene.collection.objects.link(obj)
        bpy.data.objects.remove(outer_instance, do_unlink=True)
        bpy.data.objects.remove(inner_instance, do_unlink=True)
        bpy.data.collections.remove(outer)
        bpy.data.collections.remove(inner)
        bpy.data.materials.remove(plain)
        (render.engine, render.use_compositing, render.filepath,
         render.image_settings.file_format) = saved_render
        (scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising) = saved_cycles
        scene.frame_step = saved_step
        scene.frame_set(saved_time[0], subframe=saved_time[1])


if bpy.app.background:
    check_playback_publication()
    check_latest_playback_slot()
    check_indirect_shader_grades()

# A successful Grade reconciliation must not release a render ticket if the
# scene subframe changes before publication rereads its live time.
preflight_gate = nodes._grade_resources.gate
preflight_time = (scene.frame_current, float(scene.frame_subframe))
preflight_tickets = []
time_changed_after_validation = []
original_request_preflight = preflight_gate.request_render_preflight
original_outputs_current = nodes._animation_outputs_current


def record_preflight(scene_identity, frame, subframe):
    ticket = original_request_preflight(scene_identity, frame, subframe)
    preflight_tickets.append(ticket)
    return ticket


def change_time_after_validation(current_nodes, signatures, **kwargs):
    result = original_outputs_current(current_nodes, signatures, **kwargs)
    if result[0] and not time_changed_after_validation:
        time_changed_after_validation.append(True)
        scene.frame_set(preflight_time[0], subframe=0.75)
        assert scene.as_pointer() in nodes._frame_reconcile_scenes
    return result


preflight_gate.request_render_preflight = record_preflight
nodes._animation_outputs_current = change_time_after_validation
render_lease_started = False
try:
    nodes._render_init(scene)
    render_lease_started = True
    nodes._render_pre(scene)
    assert len(preflight_tickets) == 1, preflight_tickets
    stale_ticket = preflight_tickets[0]
    assert time_changed_after_validation
    assert stale_ticket.state.phase == "failed", stale_ticket.state
    assert stale_ticket.state.error == "Render preflight observation changed", stale_ticket.state
    assert stale_ticket._finished.is_set(), "Stale render ticket was not released as failed"
finally:
    nodes._animation_outputs_current = original_outputs_current
    preflight_gate.request_render_preflight = original_request_preflight
    if render_lease_started:
        nodes._render_finished(scene)
    scene.frame_set(preflight_time[0], subframe=preflight_time[1])
failures = nodes._refresh_nodes((shader_node, compositor_node))
assert not failures, failures
failures = nodes._drain_preparations()
assert not failures, failures
reopened_nodes, reopened_signatures, _ = nodes._animation_snapshot(scene)
assert nodes._animation_outputs_current(reopened_nodes, reopened_signatures) == (True, None)


def check_viewer_failure_during_render_preflight():
    gate = nodes._grade_resources.gate
    original_collect = nodes._collect_compositor_receipts
    maintenance_phases = []
    render_time = (scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())

    def collect_with_one_failure():
        maintenance_phases.append(ticket.state.phase)
        if len(maintenance_phases) == 1:
            raise RuntimeError("injected Viewer maintenance failure")
        return original_collect()

    nodes._render_init(scene)
    try:
        ticket = gate.request_render_preflight(*render_time)
        nodes._collect_compositor_receipts = collect_with_one_failure
        nodes._preparation_tick()
        assert not maintenance_phases
        assert not ticket._finished.is_set()
        runtime._scheduler_tick()
        assert ticket.state.phase == "released" and ticket._finished.is_set(), ticket.state
        assert (ticket.state.scene_identity, ticket.state.frame, ticket.state.subframe) == render_time
        assert maintenance_phases == ["released"]
        frame_nodes, signatures, _ = nodes._animation_snapshot(scene)
        assert nodes._animation_outputs_current(frame_nodes, signatures) == (True, None)
    finally:
        nodes._render_finished(scene)
        nodes._collect_compositor_receipts = original_collect

    try:
        nodes._collect_compositor_receipts = collect_with_one_failure
        runtime._scheduler_tick()
        assert maintenance_phases == ["released", "released"]
    finally:
        nodes._collect_compositor_receipts = original_collect


def check_preflight_cancellation_and_failed_revocation():
    gate = nodes._grade_resources.gate
    original_drain = nodes._drain_preparations_in_scope
    original_revoke = nodes._revoke_render_output
    original_wait = nodes._preparation_runtime.wait
    original_publish = nodes._publish_pending_preparations
    render_time = (scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())
    replacements = []
    revocations = []
    publications = []

    def replace_render(*args, **kwargs):
        receipts = original_wait(*args, **kwargs)
        nodes._render_cancelled(scene)
        nodes._render_init(scene)
        replacements.append(gate.request_render_preflight(*render_time))
        return receipts

    def observe_publication(**kwargs):
        if kwargs.get("drain"):
            publications.append(True)
        return original_publish(**kwargs)

    def fail_preparation(*_args, **_kwargs):
        raise RuntimeError("injected preparation failure")

    def fail_revocation(_gate, ticket):
        revocations.append((ticket, ticket._finished.is_set()))
        raise RuntimeError("injected revocation failure")

    nodes._render_init(scene)
    try:
        stale = gate.request_render_preflight(*render_time)
        nodes._revoke_render_output = fail_revocation
        nodes._preparation_runtime.wait = replace_render
        nodes._publish_pending_preparations = observe_publication
        nodes._service_render_preflight()
        assert stale.state.phase == "failed" and stale._finished.is_set()
        assert "cancelled" in stale.state.error
        successor, = replacements
        assert not revocations and not publications and not successor._finished.is_set()
        nodes._preparation_runtime.wait = original_wait
        nodes._service_render_preflight()
        assert successor.state.phase == "released" and successor._finished.is_set()
        assert publications == [True]

        # Revocation errors are reported, but cannot strand the worker.
        live = gate.request_render_preflight(*render_time)
        nodes._drain_preparations_in_scope = fail_preparation
        nodes._service_render_preflight()
        assert revocations == [(live, False)]
        assert live.state.phase == "failed" and live._finished.is_set()
        assert not gate.has_render_preflight
    finally:
        nodes._preparation_runtime.wait = original_wait
        nodes._publish_pending_preparations = original_publish
        nodes._drain_preparations_in_scope = original_drain
        nodes._revoke_render_output = original_revoke
        nodes._render_finished(scene)


def check_graph_validation_follows_render_lease():
    gate = nodes._grade_resources.gate
    original_publish = gate.publish_render_preflight
    original_validate = nodes._animation_outputs_current
    render_time = (scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())
    validated = []

    def replace_after_release(*args, **kwargs):
        effects = original_publish(*args, **kwargs)
        nodes._render_finished(scene)
        nodes._render_init(scene)
        return effects

    def observe_validation(*args, **kwargs):
        validated.append(kwargs["validate_graph"])
        return original_validate(*args, **kwargs)

    nodes._render_init(scene)
    try:
        gate.publish_render_preflight = replace_after_release
        initial = gate.request_render_preflight(*render_time)
        nodes._service_render_preflight()
        assert initial.state.phase == "released"
        gate.publish_render_preflight = original_publish
        nodes._animation_outputs_current = observe_validation
        replacement = gate.request_render_preflight(*render_time)
        nodes._service_render_preflight()
        assert replacement.state.phase == "released"
        assert validated == [True], validated
    finally:
        gate.publish_render_preflight = original_publish
        nodes._animation_outputs_current = original_validate
        nodes._render_finished(scene)


if bpy.app.background:
    check_viewer_failure_during_render_preflight()
    check_preflight_cancellation_and_failed_revocation()
    check_graph_validation_follows_render_lease()


def defer_undo_reconciliation():
    nodes._undo_redo_pre()
    nodes._undo_redo_post()
    # The fixture invokes render preflight before advancing queued recovery.
    assert runtime.scheduler.has(nodes._LIFECYCLE_TASK)
    assert not nodes._node_stores


def assert_recovery_error_output():
    for node, combine_type in (
        (shader_node, "ShaderNodeCombineColor"),
        (compositor_node, "CompositorNodeCombineColor"),
    ):
        assert node.get(nodes._NODE_ERROR) and node.use_custom_color
        assert node.node_tree.get(nodes._ERROR_KERNEL_KIND) == nodes._KERNEL_SCHEMA
        magenta, = (item for item in node.node_tree.nodes if item.bl_idname == combine_type)
        assert tuple(magenta.inputs[channel].default_value
                     for channel in ("Red", "Green", "Blue")) == (1.0, 0.0, 1.0)
    shader_error = shader_node.node_tree
    assert any(link.from_socket.name == "Alpha" and link.to_socket.name == "Alpha"
               for link in shader_error.links)
    compositor_error = compositor_node.node_tree
    assert any(link.from_node.bl_idname == "CompositorNodeSeparateColor"
               and link.from_socket.name == "Alpha"
               and link.to_node.bl_idname == "CompositorNodeSetAlpha"
               for link in compositor_error.links)


def check_reader_drift_during_render():
    gate = nodes._grade_resources.gate
    render_time = (scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())
    drain = nodes._drain_preparations_in_scope
    install = nodes._apply_output_kernel
    attempts = []

    def change_selector(*args, **kwargs):
        result = drain(*args, **kwargs)
        kernel = nodes._kernel_for_node(shader_node)
        nodes._set_parameter_selector(kernel, 1 - kernel[nodes.PARAMETER_ACTIVE_BANK])
        return result

    def drop_first_write(node, mode):
        if node == compositor_node and mode == "error":
            attempts.append(ticket._finished.is_set())
            if len(attempts) == 1:
                return
        install(node, mode)

    nodes._render_init(scene)
    try:
        first = gate.request_render_preflight(*render_time)
        nodes._service_render_preflight()
        assert first.state.phase == "released", first.state
        # Same lease, same settings, different native reader at the final check.
        ticket = gate.request_render_preflight(*render_time)
        with patch.object(nodes, "_drain_preparations_in_scope", change_selector), \
                patch.object(nodes, "_apply_output_kernel", drop_first_write):
            nodes._service_render_preflight()
        assert ticket.state.phase == "failed" and ticket._finished.is_set(), ticket.state
        assert attempts == [False, False], attempts
        assert_recovery_error_output()
    finally:
        nodes._render_finished(scene)
    assert not nodes._refresh_nodes((shader_node, compositor_node))
    assert not nodes._drain_preparations()
    assert all(nodes._node_kernel_current(node) for node in (shader_node, compositor_node))


def check_deferred_fallback():
    pointer = shader_node.as_pointer()
    # A silently rejected identity placeholder must enter the error path.
    install = nodes._apply_output_kernel

    def reject_preview(node, mode):
        if mode != "pending":
            install(node, mode)

    with patch.object(nodes, "_apply_output_kernel", side_effect=reject_preview):
        assert nodes._dispatch(shader_node, nodes.node_policy.Event("request"))
    assert nodes._error_output_installed(shader_node)
    assert pointer not in nodes._deferred_fallbacks
    assert not nodes._refresh_nodes((shader_node,))
    assert not nodes._drain_preparations()

    with patch.object(nodes, "_apply_output_kernel", return_value=None):
        assert nodes._block_nodes((shader_node,), RuntimeError("Injected silent failure"))
        assert pointer in nodes._deferred_fallbacks
        assert not nodes._error_output_installed(shader_node)
        assert nodes._kernel_error_text(shader_node) == nodes.localization.tr("error.output_unverified")
    deadline = time.monotonic() + 10
    while pointer in nodes._deferred_fallbacks and time.monotonic() < deadline:
        runtime._scheduler_tick()
        time.sleep(.01)
    assert pointer not in nodes._deferred_fallbacks
    assert nodes._error_output_installed(shader_node)
    assert nodes._kernel_error_text(shader_node) == nodes.localization.tr("error.output_magenta")
    assert not nodes._refresh_nodes((shader_node,))
    assert not nodes._drain_preparations()

    for supersede in (False, True):
        kernel = shader_node.node_tree
        nodes._compositor_pre(scene)
        try:
            nodes._block_nodes((shader_node,), RuntimeError("Injected deferred failure"))
            assert pointer in nodes._deferred_fallbacks
            assert nodes._advance_fallbacks() is not None
            assert shader_node.node_tree == kernel and not shader_node.get(nodes._NODE_ERROR)
            assert nodes._kernel_error_text(shader_node) == nodes.localization.tr("error.output_unverified")
        finally:
            nodes._compositor_post(scene)
        if supersede:
            assert not nodes._refresh_nodes((shader_node,))
            assert not nodes._drain_preparations()
        nodes._advance_fallbacks()
        assert pointer not in nodes._deferred_fallbacks
        if supersede:
            assert nodes._node_kernel_current(shader_node) and not shader_node.get(nodes._NODE_ERROR)
            assert not nodes._kernel_error_text(shader_node)
        else:
            assert nodes._error_output_installed(shader_node)
            assert not nodes._refresh_nodes((shader_node,))
            assert not nodes._drain_preparations()

    with patch.object(nodes, "_apply_output_kernel", return_value=None):
        nodes._block_nodes((shader_node,), RuntimeError("Injected stale failure"))
    nodes.observe_scheduled_work()
    assert runtime.scheduler.has(nodes._FALLBACK_TASK)
    defer_undo_reconciliation()
    assert not nodes._deferred_fallbacks and not runtime.scheduler.has(nodes._FALLBACK_TASK)
    pump_lifecycle_recovery()
    assert nodes._node_kernel_current(shader_node) and not shader_node.get(nodes._NODE_ERROR)


def check_coordinator_failure_delivery():
    pump_frame_reconciliation(scene.as_pointer())
    assert not nodes._drain_preparations()
    source = nodes._record_for(shader_node)["source"]
    key = nodes._consistency_task_key(source)
    exposure = shader_node.exposure
    failure = RuntimeError("Injected fatal Grade coordinator failure")

    def pump_until(done):
        deadline = time.monotonic() + 10
        while not done() and time.monotonic() < deadline:
            runtime._scheduler_tick()
            time.sleep(.01)
        assert done(), runtime.scheduler.pending()

    # Isolate the permanently failed coordinator from subsequent native renders.
    with closing(nodes.PreparationRuntime(default_lane="grade")) as coordinator, \
            patch.object(nodes, "_preparation_runtime", coordinator), \
            patch.object(coordinator, "request", wraps=coordinator.request) as request:
        coordinator.register_async_lane("grade", nodes._grade_preparer.prepare, serial=True)
        nodes._compositor_pre(scene)
        try:
            # Keep both an undelivered success and its replacement in flight.
            shader_node.exposure = exposure + .25
            pump_until(lambda: (source, "grade") in nodes._grade_resources.pending)
            shader_node.exposure = exposure + .5
            assert source in nodes._scheduled_preparations and runtime.scheduler.has(key)
            kernels = (shader_node.node_tree, compositor_node.node_tree)
            request.reset_mock()
            coordinator._fail(failure)
            for _ in range(3):
                runtime._scheduler_tick()
                time.sleep(.01)
            assert coordinator.pending_failure is failure
            assert (shader_node.node_tree, compositor_node.node_tree) == kernels, (
                "Coordinator failure replaced an output during compositor evaluation")
            assert not any(node.get(nodes._NODE_ERROR) for node in (shader_node, compositor_node))
        finally:
            nodes._compositor_post(scene)

        partial = nodes.grade_inventory.Inventory(
            (shader_node,), (ReferenceError("Injected unreadable compositor tree"),))
        with patch.object(nodes, "_grade_inventory", return_value=partial):
            pump_until(lambda: shader_node.get(nodes._NODE_ERROR))
            assert shader_node.node_tree.get(nodes._ERROR_KERNEL_KIND) == nodes._KERNEL_SCHEMA
            assert coordinator.pending_failure is failure

        apply_kernel = nodes._apply_output_kernel
        rejected = []

        def fail_compositor(node, mode):
            if node == compositor_node and mode == "error":
                rejected.append(True)
                if silent:
                    return
                raise RuntimeError("Injected fallback installation failure")
            apply_kernel(node, mode)

        # An apparent install success still needs readback from the live node.
        for silent in (False, True):
            rejected.clear()
            with patch.object(nodes, "_apply_output_kernel", fail_compositor):
                pump_until(lambda: rejected)
                assert compositor_node.node_tree == kernels[1]
                assert coordinator.pending_failure is failure

        inventory = nodes._grade_inventory

        def superseded_inventory():
            observed = inventory()
            nodes._lifecycle.reset()
            return observed

        with patch.object(nodes, "_grade_inventory", side_effect=superseded_inventory) as scan:
            pump_until(lambda: scan.called)
            assert coordinator.pending_failure is failure

        pump_until(lambda: coordinator.pending_failure is None)
        assert coordinator.failure is failure
        assert_recovery_error_output()
        assert not nodes._grade_resources.pending
        shader_node.exposure = exposure
        for _ in range(3):
            runtime._scheduler_tick()
        assert source not in nodes._scheduled_preparations and not runtime.scheduler.has(key)
        assert_recovery_error_output()
        assert coordinator.failure is failure and coordinator.pending_failure is None

        # A Grade created after delivery needs its own error output.
        late = nodes.create_per_node_node(material.node_tree)
        try:
            pump_until(lambda: coordinator.pending_failure is None and late.get(nodes._NODE_ERROR))
            assert late.node_tree.get(nodes._ERROR_KERNEL_KIND) == nodes._KERNEL_SCHEMA
            request.assert_not_called()
        finally:
            material.node_tree.nodes.remove(late)

    assert not nodes._refresh_nodes((shader_node, compositor_node))
    assert not nodes._drain_preparations()
    assert all(nodes._node_kernel_current(node) for node in (shader_node, compositor_node))


def check_incomplete_inventories():
    original_global = nodes._grade_inventory
    original_scene = nodes._scene_inventory
    old_registry = nodes._output_registry
    old_entries = dict(old_registry.entries)
    error = ReferenceError("Injected unreadable Grade tree")
    nodes._grade_inventory = lambda: nodes.grade_inventory.Inventory((shader_node,), (error,))
    try:
        assert nodes._rebuild_output_registry() is None
        assert nodes._output_registry is old_registry and old_registry.entries == old_entries
        assert not nodes._output_registry_ready
    finally:
        nodes._grade_inventory = original_global
    assert nodes._rebuild_output_registry() is not None
    assert nodes._output_registry is not old_registry

    # A later scan can fail after startup has already seeded its indexes.
    with patch.object(nodes, "_startup_inventory_ready", True), \
            patch.object(nodes._scheduler, "has", return_value=True), \
            patch.object(nodes, "_frame_reconcile_scenes", {}), \
            patch.object(nodes, "_finish_startup_reconciliation") as finish:
        with patch.object(nodes, "_grade_inventory",
                          return_value=nodes.grade_inventory.Inventory((), (error,))):
            assert nodes._startup_reconcile_tick() == 0.02
        nodes._observe_evaluated_frame(scene)
        with patch.object(nodes, "_scene_inventory",
                          return_value=nodes.grade_inventory.Inventory((), (error,))):
            assert nodes._startup_reconcile_tick() == 0.02
        assert scene.as_pointer() in nodes._frame_reconcile_scenes
        finish.assert_not_called()
        with patch.object(nodes, "_frame_reconcile_scenes", {}), \
                patch.object(nodes, "_node_kernel_current", side_effect=lambda n: n != shader_node), \
                patch.object(nodes, "_startup_producer", return_value=False), \
                patch.object(nodes, "_ensure_all_kernels") as repair:
            assert nodes._startup_reconcile_tick() == 0.2
            repair.assert_called_once_with(nodes=(shader_node,))
            finish.assert_not_called()

    def partial(*args, **kwargs):
        observed = original_scene(*args, **kwargs)
        if kwargs.get("compositor_mode") != "render":
            return observed._replace(errors=(error,))
        calls.append(True)
        if len(calls) < fail_at:
            return observed
        return observed._replace(errors=(error,))

    gate = nodes._grade_resources.gate
    for fail_at in (1, 2):
        calls = []
        nodes._scene_inventory = partial
        nodes._render_init(scene)
        try:
            ticket = gate.request_render_preflight(
                scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())
            nodes._service_render_preflight()
            assert ticket._finished.is_set() and ticket.state.phase == "failed", ticket.state
            assert "inventory" in ticket.state.error, ticket.state
            assert len(calls) == fail_at + 2  # One retry of the incomplete revocation scan.
            assert_recovery_error_output()
        finally:
            nodes._scene_inventory = original_scene
            nodes._render_finished(scene)
        nodes._render_init(scene)
        try:
            ticket = gate.request_render_preflight(
                scene.as_pointer(), scene.frame_current, float(scene.frame_subframe).hex())
            nodes._service_render_preflight()
            assert ticket.state.phase == "released", ticket.state
        finally:
            nodes._render_finished(scene)

    nodes._scene_inventory = partial
    try:
        nodes._observe_evaluated_frame(scene)
        nodes._frame_reconcile_tick()
        assert scene.as_pointer() in nodes._frame_reconcile_scenes
    finally:
        nodes._scene_inventory = original_scene
    nodes._frame_reconcile_tick()
    assert scene.as_pointer() not in nodes._frame_reconcile_scenes


def check_render_recovery_failure():
    gate = nodes._grade_resources.gate
    original_drain = nodes._drain_preparations_in_scope
    original_deliver = gate.finish_render_preflight_failure
    original_request = gate.request_render_preflight
    delivered = []

    def fail_recovery(*_args, **_kwargs):
        raise RuntimeError("injected render recovery failure")

    def check_failure_output(ticket):
        assert not ticket._finished.is_set()
        assert nodes._lifecycle.reset_pending
        assert_recovery_error_output()
        delivered.append(ticket)
        return original_deliver(ticket)

    # A second lifecycle operation may occur before the first can release pins.
    defer_undo_reconciliation()
    defer_undo_reconciliation()
    assert all(not node.get(nodes._NODE_ERROR) for node in (shader_node, compositor_node))
    rebuild_registry = nodes._rebuild_output_registry
    repair_attempts = []

    def fail_registry_rebuild():
        repair_attempts.append(nodes._lifecycle.reset_pending)
        raise RuntimeError("injected lifecycle registry repair failure")

    nodes._rebuild_output_registry = fail_registry_rebuild
    try:
        runtime.scheduler.advance()
        assert runtime.scheduler.has(nodes._LIFECYCLE_TASK)
        assert repair_attempts == [True]
        assert nodes._lifecycle.reset_pending
        assert_recovery_error_output()
    finally:
        nodes._rebuild_output_registry = rebuild_registry

    gate.finish_render_preflight_failure = check_failure_output
    nodes._drain_preparations_in_scope = fail_recovery
    nodes._render_init(scene)
    try:
        nodes._render_pre(scene)
        ticket, = delivered
        assert ticket._finished.is_set() and ticket.state.phase == "failed"
        assert "injected render recovery failure" in ticket.state.error
    finally:
        nodes._render_finished(scene)
        nodes._drain_preparations_in_scope = original_drain
        gate.finish_render_preflight_failure = original_deliver

    recovered = []

    def record_recovery(*args):
        ticket = original_request(*args)
        recovered.append(ticket)
        return ticket

    gate.request_render_preflight = record_recovery
    nodes._render_init(scene)
    try:
        nodes._render_pre(scene)
        ticket, = recovered
        assert ticket._finished.is_set() and ticket.state.phase == "released", ticket.state
        assert nodes._lifecycle.reset_pending
    finally:
        nodes._render_finished(scene)
        gate.request_render_preflight = original_request
    frame_nodes, signatures, _ = nodes._animation_snapshot(scene)
    assert nodes._animation_outputs_current(frame_nodes, signatures) == (True, None)
    pump_lifecycle_recovery()
    assert nodes._animation_outputs_current(frame_nodes, signatures) == (True, None)


def check_render_recovery_shared_bank():
    grade = nodes._make_grade()
    grade.pg_linear.exposure = 0.75
    off_scene_tree = bpy.data.node_groups.new("Off-scene Grade readers", nodes.SHADER_TREE)
    visible = nodes.create_node(material.node_tree)
    off_scene = nodes.create_node(off_scene_tree)
    gate = nodes._grade_resources.gate
    request = gate.request_render_preflight
    tickets = []

    def record_request(*args):
        ticket = request(*args)
        tickets.append(ticket)
        return ticket

    def preflight():
        nodes._render_init(scene)
        try:
            nodes._render_pre(scene)
        finally:
            nodes._render_finished(scene)
        ticket = tickets.pop()
        assert ticket._finished.is_set(), ticket.state
        assert nodes._lifecycle.reset_pending
        return ticket.state

    def off_scene_receipt():
        kernel = nodes._kernel_for_node(off_scene)
        banks = tuple(kernel[key] for key in nodes.PARAMETER_BANK_BINDINGS)
        images = []
        for bank in banks:
            for role, image in nodes.parameter_bank_images(bank).items():
                pixels = np.asarray(image.pixels[:]).reshape(nodes.PARAMETER_ROLE_SHAPES[role])
                images.append((image.as_pointer(), nodes.parameter_content_signature(pixels)))
        return (
            off_scene.node_tree.as_pointer(),
            nodes._read_parameter_selector(kernel),
            kernel[nodes.PARAMETER_GENERATION],
            tuple(images),
            off_scene.get(nodes._NODE_ERROR),
            off_scene.get(nodes._NODE_PENDING),
        )

    try:
        visible.pg_grade = off_scene.pg_grade = grade
        failures = nodes._drain_preparations()
        assert not failures, failures
        frame_nodes = nodes._scene_grade_nodes(scene, compositor_mode="render")
        assert visible in frame_nodes and off_scene not in frame_nodes
        assert nodes._kernel_for_node(visible) == nodes._kernel_for_node(off_scene)
        receipt = off_scene_receipt()
        assert receipt[-2:] == (None, None), receipt

        defer_undo_reconciliation()
        gate.request_render_preflight = record_request
        state = preflight()
        assert state.phase == "released", state
        assert off_scene_receipt() == receipt

        grade.pg_linear.exposure += 0.5
        state = preflight()
        assert state.phase == "failed", state
        assert "bank is shared with nodes outside this preflight" in state.error, state
        assert visible.get(nodes._NODE_ERROR)
        assert visible.node_tree.get(nodes._ERROR_KERNEL_KIND) == nodes._KERNEL_SCHEMA
        assert off_scene_receipt() == receipt
        assert off_scene.as_pointer() not in nodes._node_stores

        pump_lifecycle_recovery()
        failures = nodes._drain_preparations()
        assert not failures, failures
        frame_nodes, signatures, _ = nodes._animation_snapshot(scene)
        assert nodes._animation_outputs_current(frame_nodes, signatures) == (True, None)
        assert nodes._kernel_for_node(visible) == nodes._kernel_for_node(off_scene)
    finally:
        gate.request_render_preflight = request
        material.node_tree.nodes.remove(visible)
        off_scene_tree.nodes.remove(off_scene)
        bpy.data.node_groups.remove(off_scene_tree)
        bpy.data.node_groups.remove(grade)


def check_mismatched_preparation_receipt():
    # Keep valid packed pixels, a matching graph signature and mutually
    # consistent bank receipts. Only the authoritative settings disagree.
    for node in (shader_node, compositor_node):
        state = nodes._record_for(node)["state"]
        assert nodes._kernel_is_current(node, state)
        kernel = nodes._kernel_for_node(node)
        active = kernel[nodes.PARAMETER_ACTIVE_BANK]
        primary = kernel[nodes.PARAMETER_BANK_BINDINGS[active]]
        other = "0" * 64
        assert primary[nodes.PARAMETER_SIGNATURE] == state.desired_preparation_signature != other
        kernel[nodes.PARAMETER_SIGNATURE] = primary[nodes.PARAMETER_SIGNATURE] = other
        assert nodes._parameter_kernel_valid(kernel)
        assert not nodes._node_kernel_current(node)
        signatures = {node.as_pointer(): state.desired_signature}
        for deep in (False, True):
            ready, error = nodes._animation_outputs_current((node,), signatures, validate_graph=deep)
            assert not ready and error
    defer_undo_reconciliation()
    pump_lifecycle_recovery()
    for node in (shader_node, compositor_node):
        assert nodes._node_kernel_current(node)
        kernel = nodes._kernel_for_node(node)
        active = kernel[nodes.PARAMETER_ACTIVE_BANK]
        primary = kernel[nodes.PARAMETER_BANK_BINDINGS[active]]
        expected = nodes._settings_signatures_for(node)[1]
        assert kernel[nodes.PARAMETER_SIGNATURE] == primary[nodes.PARAMETER_SIGNATURE] == expected


def check_edits_during_recovery():
    # Exercise actual RNA callbacks while ordinary Grade updates are fenced.
    first = nodes.create_per_node_node(material.node_tree)
    second = None
    original_publish = nodes._publish_lifecycle_outputs
    original_bake = nodes._bake.reconcile_in_scope
    deferred = []
    checked = []

    def pause_after_inventory(recovery):
        deferred.append(True)
        raise nodes.PublicationDeferred("injected recovery pause")

    def edit_after_bake(*args, **kwargs):
        original_bake(*args, **kwargs)
        if not checked:
            checked.append(True)
            first.clip_negative = not first.clip_negative
            assert not nodes._output_bound(first)

    try:
        assert not nodes._drain_preparations()
        defer_undo_reconciliation()
        nodes._publish_lifecycle_outputs = pause_after_inventory
        runtime.scheduler.advance()
        assert deferred and nodes._lifecycle.reset_pending
        nodes._publish_lifecycle_outputs = original_publish
        first.exposure += 0.625
        second = nodes.create_per_node_node(material.node_tree)
        second.exposure = -0.75
        nodes._bake.reconcile_in_scope = edit_after_bake
        pump_lifecycle_recovery()
        assert checked and nodes._output_bound(first)
        for node in (first, second):
            assert nodes._node_kernel_current(node)
            assert nodes._node_stores[node.as_pointer()]["state"].applied_signature == (
                nodes._settings_signature_for(node))
    finally:
        nodes._publish_lifecycle_outputs = original_publish
        nodes._bake.reconcile_in_scope = original_bake
        if second is not None:
            material.node_tree.nodes.remove(second)
        material.node_tree.nodes.remove(first)


if bpy.app.background:
    check_incomplete_inventories()
    check_mismatched_preparation_receipt()
    check_edits_during_recovery()
    check_render_recovery_failure()
    check_render_recovery_shared_bank()
    check_reader_drift_during_render()
    check_deferred_fallback()
    check_coordinator_failure_delivery()


# Key insertion failures must be visible on the affected node, then clear after
# a later successful Auto Key operation.
gesture_identity = nodes._gesture_identity(shader_node)
gesture_token = 991
current_exposure = float(shader_node.exposure)
original_insert_node_keyframes = nodes._insert_node_keyframes


def fail_keyframe_insertion(*_args):
    raise RuntimeError("simulated keyframe insertion failure")


try:
    nodes._insert_node_keyframes = fail_keyframe_insertion
    nodes._gesture_keyframe_baselines[gesture_token] = nodes._capture_gesture_keyframe_baseline(
        (nodes.gesture_policy.Target(gesture_identity, None),), scene, ("exposure",))
    nodes._keyframe_gesture(gesture_token, gesture_identity, 2.25, (("exposure", current_exposure),))
    assert shader_node.get(nodes._NODE_ANIMATION_ERROR)

    nodes._insert_node_keyframes = lambda *_args: None
    nodes._keyframe_gesture(gesture_token, gesture_identity, 2.25, (("exposure", current_exposure),))
    assert not shader_node.get(nodes._NODE_ANIMATION_ERROR)
finally:
    nodes._gesture_keyframe_baselines.pop(gesture_token, None)
    nodes._insert_node_keyframes = original_insert_node_keyframes

saved_time = (scene.frame_current, float(scene.frame_subframe))
saved_range = (scene.frame_start, scene.frame_end, scene.frame_step)
receipts = []
render_starts = []
render_completions = []
render_cancellations = []
render_writes = []


def on_render_pre(current_scene, *_args):
    frame = int(current_scene.frame_current)
    receipt = {"frame": frame}
    if bpy.app.background:
        try:
            frame_nodes, signatures, signature = nodes._animation_snapshot(current_scene)
            ready, error = nodes._animation_outputs_current(frame_nodes, signatures)
            receipt.update(
                exposure=float(shader_node.exposure),
                compositor_exposure=float(compositor_node.exposure),
                warp_hue=float(shader_node.warp_radial_hue_offset_1),
                toning=float(compositor_node.toning_a_1),
                signature=signature,
                ready=ready, error=error,
            )
        except Exception as error:
            receipt["error"] = str(error)
    receipts.append(receipt)


def on_render_init(current_scene, *_args):
    render_starts.append(int(current_scene.as_pointer()))


def on_render_complete(current_scene, *_args):
    render_completions.append(int(current_scene.as_pointer()))
    checkpoint("render_complete")


def on_render_cancel(current_scene, *_args):
    render_cancellations.append(int(current_scene.as_pointer()))


def on_render_write(current_scene, *_args):
    render_writes.append(int(current_scene.frame_current))
    checkpoint("render_write")


bpy.app.handlers.render_pre.append(on_render_pre)
bpy.app.handlers.render_init.append(on_render_init)
bpy.app.handlers.render_complete.append(on_render_complete)
bpy.app.handlers.render_cancel.append(on_render_cancel)
bpy.app.handlers.render_write.append(on_render_write)

sequence_prefix = report_path.parent / "grade_sequence_"
movie_prefix = report_path.parent / "grade_movie"
repeat_prefix = report_path.parent / "grade_repeat_"
file_formats = scene.render.image_settings.bl_rna.properties["file_format"].enum_items
movie_supported = any(item.identifier == "FFMPEG" for item in file_formats)
state = {"phase": "sequence", "result": None, "error": None, "run": None}
first_render_validation = []
validate_animation_outputs = nodes._animation_outputs_current


def capture_first_render_validation(current_nodes, signatures, **kwargs):
    assert compositor_node in current_nodes, current_nodes
    ready, error = validate_animation_outputs(current_nodes, signatures, **kwargs)
    if not first_render_validation and ready:
        first_render_validation.append((scene.frame_current, shader_node.exposure))
    return ready, error


def checkpoint(event):
    data = {
        "event": event, "seconds": time.monotonic()-started_at,
        "phase": state["phase"], "render_starts": len(render_starts),
        "render_completions": len(render_completions),
        "render_writes": list(render_writes), "frames": [item["frame"] for item in receipts],
    }
    report_path.write_text(json.dumps(data))
    print(json.dumps(dict(kind="animation_checkpoint", **data)), flush=True)


def finish_test():
    try:
        assert state["error"] is None, state["error"]
        assert len(render_starts) == 2, render_starts
        assert len(render_completions) == 2, render_completions
        assert [item["frame"] for item in receipts] == [1, 2, 3, 1, 2, 3], receipts
        assert render_writes == [1, 2, 3, 1, 2, 3], render_writes
        assert first_render_validation == [(1, 0.0)], first_render_validation
        assert (scene.frame_current, float(scene.frame_subframe)) == saved_time
        assert (scene.frame_start, scene.frame_end, scene.frame_step) == saved_range
        if bpy.app.background:
            assert all(item.get("ready") for item in receipts), receipts
            assert all(item.get("error") is None for item in receipts), receipts
            assert [round(item["exposure"], 4) for item in receipts[:3]] == [
                0.0, 1.0, 2.0,
            ], receipts
            assert [round(item["compositor_exposure"], 4) for item in receipts[:3]] == [
                0.0, 1.0, 2.0,
            ], receipts
            assert [round(item["warp_hue"], 4) for item in receipts[:3]] == [-15.0, 0.0, 15.0]
            assert [round(item["toning"], 4) for item in receipts[:3]] == [0.0, .0625, .125]
            assert len({item["signature"] for item in receipts[:3]}) == 3, receipts

        sequence_files = sorted(report_path.parent.glob("grade_sequence_*.png"))
        assert len(sequence_files) == 3, sequence_files
        repeat_files = tuple(sorted(report_path.parent.glob("grade_repeat_*.png")))
        levels = []
        for path in sequence_files:
            image = bpy.data.images.load(str(path), check_existing=False)
            pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape((-1, 4))
            levels.append(float(pixels[:, :3].mean()))
            bpy.data.images.remove(image)
        assert len({round(level, 5) for level in levels}) == 3, levels
        if not movie_supported:
            repeated_levels = []
            for path in sorted(repeat_files):
                image = bpy.data.images.load(str(path), check_existing=False)
                pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape((-1, 4))
                repeated_levels.append(float(pixels[:, :3].mean()))
                bpy.data.images.remove(image)
            assert len({round(level, 5) for level in repeated_levels}) == 3, (
                repeated_levels,
            )
        movie_files = tuple(path for path in report_path.parent.glob("grade_movie*")
                            if path.is_file())
        movie_bytes = 0
        if movie_supported:
            assert len(movie_files) == 1 and movie_files[0].stat().st_size > 0, movie_files
            movie_bytes = movie_files[0].stat().st_size
        else:
            assert not movie_files, movie_files
            assert len(repeat_files) == 3, repeat_files
        report_path.write_text(json.dumps({
            "animation": "continuous-native-verified",
            "blender": list(bpy.app.version[:3]), "mode": mode,
            "frames": [item["frame"] for item in receipts],
            "render_starts": len(render_starts), "render_writes": render_writes,
            "sequence_levels": levels, "movie_supported": movie_supported,
            "movie_bytes": movie_bytes,
        }))
    except Exception as error:
        state["error"] = str(error)
        report_path.write_text(json.dumps({"error": state["error"], "receipts": receipts}))
    finally:
        nodes._animation_outputs_current = validate_animation_outputs
        for callback, collection in (
            (on_render_pre, bpy.app.handlers.render_pre),
            (on_render_init, bpy.app.handlers.render_init),
            (on_render_complete, bpy.app.handlers.render_complete),
            (on_render_cancel, bpy.app.handlers.render_cancel),
            (on_render_write, bpy.app.handlers.render_write),
        ):
            if callback in collection:
                collection.remove(callback)
        scene.tool_settings.use_keyframe_insert_auto = old_auto_key
        scene.frame_start, scene.frame_end, scene.frame_step = old_range
        scene.frame_set(old_frame, subframe=old_subframe)
        if hasattr(scene, "compositor_effects"):
            for effect in scene.compositor_effects:
                if effect.node_group == compositor_tree:
                    effect.is_active = True
                    break
            scene.compositor_effects.remove(scene.compositor_effects[PASSTHROUGH_EFFECT])
        scene.compositing_node_group = old_compositing_group
        if not bpy.app.background:
            bpy.app.timers.register(_quit_when_idle, first_interval=0.1)


def _quit_when_idle():
    if any(bpy.app.is_job_running(name) for name in
           ("RENDER", "RENDER_PREVIEW", "COMPOSITE")):
        return 0.1
    addon_utils.disable(extension.__name__, default_set=False)
    bpy.ops.wm.quit_blender()
    return None


def begin_render():
    global movie_supported
    if state["phase"] == "sequence":
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(sequence_prefix)
        defer_undo_reconciliation()
        nodes._animation_outputs_current = capture_first_render_validation
    elif state["phase"] == "movie":
        if movie_supported:
            try:
                scene.render.image_settings.file_format = "FFMPEG"
                scene.render.ffmpeg.format = "MPEG4"
                scene.render.ffmpeg.codec = "H264"
                scene.render.filepath = str(movie_prefix)
            except (TypeError, ValueError):
                movie_supported = False
        if not movie_supported:
            scene.render.image_settings.file_format = "PNG"
            scene.render.filepath = str(repeat_prefix)
    else:
        return None
    state["run"] = {
        "phase": state["phase"],
        "starts_before": len(render_starts),
        "completions_before": len(render_completions),
        "cancellations_before": len(render_cancellations),
        "deadline": time.monotonic() + 270.0,
    }
    checkpoint("begin_render")
    try:
        if bpy.app.background:
            state["result"] = bpy.ops.render.render("EXEC_DEFAULT", animation=True)
            if state["phase"] == "sequence":
                nodes._undo_redo_post()
                state["phase"], state["result"] = "movie", None
                state["run"] = None
                return begin_render()
            finish_test()
            return None
        state["result"] = bpy.ops.render.render(
            "INVOKE_DEFAULT", scene=scene.name, animation=True,
        )
        return None
    except Exception as error:
        state["error"] = str(error)
        finish_test()
        return None


def monitor_gui():
    run = state["run"]
    if run is None:
        return 0.05
    if len(render_cancellations) > run["cancellations_before"]:
        state["error"] = "Native animation render was cancelled"
        finish_test()
        return None
    if len(render_starts) == run["starts_before"]:
        if time.monotonic() >= run["deadline"]:
            state["error"] = "Native animation render did not initialize"
            finish_test()
            return None
        return 0.05
    if len(render_completions) == run["completions_before"]:
        if time.monotonic() >= run["deadline"]:
            state["error"] = "Native animation render did not complete"
            finish_test()
            return None
        return 0.05
    # render_complete is a callback inside Blender's still-active render job.
    # Wait for retirement before invoking the next render or restoring scene
    # state, as a second INVOKE can otherwise overlap native job teardown.
    if any(bpy.app.is_job_running(name) for name in
           ("RENDER", "RENDER_PREVIEW", "COMPOSITE")):
        if time.monotonic() >= run["deadline"]:
            state["error"] = "Native animation render did not retire"
            finish_test()
            return None
        return 0.05
    checkpoint("render_retired")
    if run["phase"] == "sequence":
        nodes._undo_redo_post()
        state["phase"], state["result"] = "movie", None
        state["run"] = None
        begin_render()
        return 0.05
    finish_test()
    return None


if bpy.app.background:
    begin_render()
else:
    bpy.app.timers.register(begin_render, first_interval=0.5)
    bpy.app.timers.register(monitor_gui, first_interval=0.1, persistent=True)
