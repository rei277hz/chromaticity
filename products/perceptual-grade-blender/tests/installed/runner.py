"""Verify packaged Grade hooks, settings ownership and .blend recovery."""

import importlib
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

import addon_utils
import bpy
import numpy as np


repository, report, probe_file = map(Path, sys.argv[sys.argv.index("--") + 1:])
bpy.context.preferences.extensions.repos.new(
    name="Perceptual Grade lifecycle test", module="pg_grade_lifecycle",
    custom_directory=str(repository),
)
extension = importlib.import_module("bl_ext.pg_grade_lifecycle.perceptual_grade")
application = importlib.import_module(extension.__name__ + ".application")
nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
ui = runpy.run_path(str(Path(__file__).with_name("stack_ui_checks.py")))
conversion = runpy.run_path(str(Path(__file__).with_name("conversion_checks.py")))


def assert_hooks(count):
    for menu in nodes.MENU_TYPES:
        assert menu.draw._draw_funcs.count(nodes.draw_add_menu) == count
    assert bpy.types.NODE_MT_context_menu.draw._draw_funcs.count(nodes.draw_context_menu) == count
    for handler, callback in (
        (bpy.app.handlers.load_pre, nodes._load_pre),
        (bpy.app.handlers.load_post, nodes._load_post),
        (bpy.app.handlers.undo_post, nodes._undo_redo_post),
        (bpy.app.handlers.redo_post, nodes._undo_redo_post),
        (bpy.app.handlers.render_pre, nodes._render_pre),
        (bpy.app.handlers.depsgraph_update_post, nodes._depsgraph_update_post),
    ):
        assert handler.count(callback) == count, callback.__name__


def settle():
    runtime = application._runtime
    deadline = time.monotonic() + 90
    while runtime.scheduler.phase != "ready" and time.monotonic() < deadline:
        runtime._scheduler_tick()
        time.sleep(.01)
    assert runtime.scheduler.phase == "ready", runtime.scheduler.pending()
    assert not nodes._lifecycle.reset_pending
    assert not nodes._drain_preparations()


def assert_current(node):
    assert nodes._node_kernel_current(node)
    assert not node.get(nodes._NODE_ERROR)
    assert nodes._kernel_is_current(node, nodes._record_for(node)["state"])


def check_reentrant_delivery(grade, selected, sibling):
    source = nodes._record_for(selected)["source"]
    key = (source, "grade")
    pending = nodes._grade_resources.pending
    original_output = nodes._apply_output_effect
    triggered = []

    def edit_on_output(node, effects, **kwargs):
        result = original_output(node, effects, **kwargs)
        if effects.action == "prepare" and not triggered:
            triggered.append(node)
            grade.pg_linear.exposure = 0.875
        return result

    with patch.object(nodes, "_apply_output_effect", side_effect=edit_on_output):
        grade.pg_linear.exposure = 0.75
    assert triggered
    for node in (selected, sibling):
        state = nodes._record_for(node)["state"]
        assert state.desired_signature == nodes._settings_signature_for(node)
        assert nodes._scheduled_preparations[source][0] == state.desired_preparation_signature
    assert not nodes._drain_preparations()

    # The first recipient's error callback supersedes the second decision.
    grade.pg_linear.exposure = 1.
    old = nodes._record_for(selected)["state"].desired_preparation_signature
    triggered.clear()

    def edit_on_failure(node, effects, **kwargs):
        result = original_output(node, effects, **kwargs)
        if effects.error is not None and not triggered:
            triggered.append(node)
            grade.pg_linear.exposure = 1.125
        return result

    with nodes._grade_resources.gate.commit():
        with patch.object(nodes, "_apply_output_effect", side_effect=edit_on_failure):
            errors = nodes._handle_preparation_result(source, old, None, RuntimeError("old failure"))
    assert triggered and len(errors) == 1, errors
    for node in (selected, sibling):
        state = nodes._record_for(node)["state"]
        assert state.desired_signature == nodes._settings_signature_for(node)
        assert state.desired_preparation_signature != old
    assert not nodes._drain_preparations()

    # Even equal signatures cannot authorize a stale exception on a new slot.
    publication = importlib.import_module(extension.__name__ + ".runtime.preparation").Publication
    signature = nodes._record_for(selected)["state"].desired_preparation_signature
    pending[key] = publication(source, signature, None, None, "full", "grade", False)
    successor = publication(source, signature, None, None, "full", "grade", False)

    def replace_then_fail(*args, **kwargs):
        pending[key] = successor
        raise RuntimeError("displaced delivery")

    with patch.object(nodes, "_handle_preparation_result", side_effect=replace_then_fail):
        with nodes._grade_resources.gate.commit():
            assert not nodes._publish_pending_preparations(sources=(source,))
    assert pending.pop(key) is successor
    assert_current(selected)
    assert_current(sibling)


def check_inspection(tree):
    key = (1, 2)
    grade = nodes._make_grade()
    selected = nodes.create_node(tree)
    sibling = nodes.create_node(tree)
    local = nodes.create_per_node_node(tree)
    try:
        selected.pg_grade = sibling.pg_grade = grade
        assert not nodes._drain_preparations()
        assert nodes._grade_settings(grade, nodes._working_space()) == nodes.Settings(
            space=nodes._working_space(),
        )
        for item in (selected, sibling, local):
            assert nodes._scope_output_settings(item) == (
                nodes._working_space(), nodes.OutputSettings(), False,
            )
            socket = item.inputs["Affected Only"]
            assert socket.hide and socket.default_value == 0.
        assert nodes._live_kernel(selected) == nodes._live_kernel(sibling)
        nodes._toggle_output(key, selected, "affected_only")
        assert selected.inputs["Affected Only"].default_value == 1.
        assert sibling.inputs["Affected Only"].default_value == 0.
        assert not hasattr(grade.pg_settings, "clip_negative")
        original = nodes._live_kernel(selected)
        coefficient = nodes.OUTPUT_INPUTS["compression_coefficient"]
        assert selected.inputs[coefficient].default_value == 1.
        selected.compression_enabled = False
        assert selected.inputs[coefficient].default_value == 0.
        assert sibling.inputs[coefficient].default_value == 1.
        selected.compression_enabled = True
        selected.compression_reach = .5
        selected.protection = .99
        expected = float(np.float32(nodes._output_settings(selected).compression_coefficient))
        assert 0. < expected < 1. and selected.inputs[coefficient].default_value == expected
        selected.compression_enabled = False
        assert selected.inputs[coefficient].default_value == 0.
        assert selected.compression_reach == .5
        selected.compression_enabled = True
        assert selected.inputs[coefficient].default_value == expected
        selected.compression_reach = 1.
        selected.protection = .85
        assert nodes._live_kernel(selected) == original
        for item in (selected, sibling, local):
            for field in nodes._OUTPUT_FIELDS:
                assert not item.bl_rna.properties[field].is_animatable
        # Blender stores the endpoint in binary32. Use the exact declared
        # value in snapshots and the stored number in the native socket.
        local.compression_density = -.6
        stored = float(np.float32(-.6))
        assert local.compression_density == stored
        assert local.inputs[nodes.OUTPUT_INPUTS["compression_density"]].default_value == stored
        assert nodes._scope_output_settings(local)[1] == nodes.OutputSettings(compression_density=-.6)
        assert selected.compression_density == sibling.compression_density == 0.
        local.compression_density = 0.
        selected.clip_negative = True
        assert not sibling.clip_negative and nodes._live_kernel(selected) == original
        assert nodes._output_bound(selected) and nodes._output_bound(sibling)
        assert selected.inputs[nodes.OUTPUT_INPUTS["clip_negative"]].default_value == 1.
        assert sibling.inputs[nodes.OUTPUT_INPUTS["clip_negative"]].default_value == 0.
        assert not nodes._drain_preparations()
        assert nodes._scope_output_settings(selected) == (
            nodes._working_space(), nodes.OutputSettings(clip_negative=True), True,
        )
        assert selected.inputs["Affected Only"].default_value == 1.
        assert sibling.inputs["Affected Only"].default_value == 0.
        gate = nodes._grade_resources.gate
        gate.evaluation_started("compositor", 921)
        try:
            selected.clip_negative = False
            selected.clip_negative = True
            selected.clip_negative = False
            assert not nodes._output_bound(selected) and selected.get(nodes._NODE_PENDING)
            assert selected.as_pointer() in nodes._deferred_outputs
        finally:
            gate.evaluation_finished("compositor", 921)
        nodes._advance_outputs()
        assert nodes._output_bound(selected) and nodes._live_kernel(selected) == original
        assert selected.as_pointer() not in nodes._deferred_outputs
        nodes._end_inspection(key)
        assert selected.inputs["Affected Only"].default_value == 0.
        nodes._toggle_output(key, local, "affected_only")
        assert local.inputs["Affected Only"].default_value == 1.
        nodes._prepare_bake_kernels(selected, ())
        assert local.inputs["Affected Only"].default_value == 0.
        nodes._toggle_output(key, local, "affected_only")
        nodes._save_pre(None)
        assert local.inputs["Affected Only"].default_value == 0.
        local.inputs["Affected Only"].default_value = 1.
        assert not nodes._effective_output_bound(local, require_normal=True)
        try:
            nodes._verify_bake_kernels(selected, (local,))
        except RuntimeError as error:
            assert "branch" in str(error)
        else:
            raise AssertionError("Bake accepted a displaced inspection selector")
        nodes._save_pre(None)
        assert nodes._effective_output_bound(local, require_normal=True)
        # Omit every owner on the edit turn. No second RNA event should be needed.
        nodes._clear_output_registry()
        partial = nodes.grade_inventory.Inventory((), (RuntimeError("temporarily unreadable"),))
        with patch.object(nodes, "_grade_inventory", return_value=partial):
            grade.pg_linear.exposure = 0.25
            assert nodes._reader_demand.phase == "pending"
            assert nodes._advance_reader_reconciliation() is not None
        # The first reader is temporarily inaccessible while its sibling
        # remains reachable. It must not starve the sibling or clear demand.
        original_delivered = nodes._reader_delivered
        readers = [n for n in nodes._grade_inventory().nodes if n in (selected, sibling)]
        first, second = readers

        def one_unreadable(node):
            if node == first:
                raise ReferenceError("unreadable reader")
            return original_delivered(node)

        with patch.object(nodes, "_reader_delivered", side_effect=one_unreadable):
            assert nodes._advance_reader_reconciliation() is not None
            assert original_delivered(second) and not original_delivered(first)
        original_refresh = nodes._refresh_nodes
        intervening = []

        def edit_during_refresh(*args, **kwargs):
            result = original_refresh(*args, **kwargs)
            if not intervening:
                intervening.append(True)
                grade.pg_linear.exposure = 0.5
            return result

        with patch.object(nodes, "_refresh_nodes", side_effect=edit_during_refresh):
            nodes._advance_reader_reconciliation()
        assert intervening and nodes._reader_demand.phase == "pending"
        nodes._advance_reader_reconciliation()
        assert nodes._reader_demand.phase == "idle"
        assert not nodes._drain_preparations()
        assert_current(selected)
        assert_current(sibling)
        check_reentrant_delivery(grade, selected, sibling)
    finally:
        for item in (selected, sibling, local):
            tree.nodes.remove(item)
        if not grade.users:
            bpy.data.node_groups.remove(grade)


assert addon_utils.enable(extension.__name__, default_set=False) is extension
extension.register()
assert_hooks(1)
settle()
trees = tuple(bpy.data.node_groups.new(name, kind) for name, kind in (
    ("Persistent shader", nodes.SHADER_TREE), ("Persistent compositor", nodes.COMPOSITOR_TREE),
))
for tree in trees:
    tree.use_fake_user = True
    ui["check_stage_panels"](nodes, tree)
    with patch.object(nodes.vectorscope_ui, "inspection_matches", return_value=True):
        check_inspection(tree)

# The benchmark observes the exact worker settings through publication, even
# when Linear, Warp, Tone, Toning, Appearance and Output all differ.
probe = runpy.run_path(str(probe_file))
preparation = importlib.import_module(extension.__name__ + ".features.grade.preparation")
node = nodes.create_per_node_node(trees[0])
assert not nodes._drain_preparations((node,))
with probe["collect_probes"](nodes, node, detailed=True) as timing:
    with nodes._suspend(node):
        node.source_x = .32
        node.warp_radial_hue_offset_0 = 5.
        node.merged_black_level = .25
        node.toning_a_0 = 1.
    node.saturation_contrast = .85
    node.compression_enabled = False
    assert not nodes._drain_preparations((node,))
    settings = nodes._settings_for_node(node)
    signature = preparation.preparation_signature(settings)
    assert timing.publications[-1]["signature"] == nodes._settings_signature_for(node)
    assert timing.publications[-1]["numerical_signature"] == signature
    recorded = {span["stage"] for span in timing.spans if span.get("numerical_signature") == signature}
    assert {"publication", "prepare_grade", "prepare_total"} <= recorded, recorded
trees[0].nodes.remove(node)

fixtures = conversion["prepare_persistence"](nodes, trees)
for fixture in fixtures:
    node = bpy.data.node_groups[fixture["tree"]].nodes[fixture["node"]]
    assert_current(node)
    node.node_tree[nodes._KERNEL_KIND] = -1
    assert not nodes._node_kernel_current(node)

path = report.parent / "grade-lifecycle.blend"
assert bpy.ops.wm.save_as_mainfile(filepath=str(path)) == {"FINISHED"}
assert bpy.ops.wm.open_mainfile(filepath=str(path)) == {"FINISHED"}
settle()
conversion["check_persistence"](nodes, fixtures, assert_current)
addon_utils.disable(extension.__name__, default_set=False)
assert_hooks(0)
assert not nodes.PGShaderGrade.is_registered
assert addon_utils.enable(extension.__name__, default_set=False) is extension
assert_hooks(1)
settle()
addon_utils.disable(extension.__name__, default_set=False)
assert_hooks(0)
report.write_text(json.dumps({"passed": True}))
