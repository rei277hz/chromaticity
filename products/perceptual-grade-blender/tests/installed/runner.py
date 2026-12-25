"""Verify packaged Grade hooks, settings ownership and .blend recovery."""

import importlib
import json
from pathlib import Path
import runpy
import sys
import time

import addon_utils
import bpy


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
        assert not hasattr(grade.pg_settings, "limit_to_gamut")
        original = nodes._live_kernel(selected)
        for item in (selected, sibling, local):
            for field in nodes._OUTPUT_FIELDS:
                assert not item.bl_rna.properties[field].is_animatable
        selected.limit_to_gamut = False
        assert sibling.limit_to_gamut and nodes._live_kernel(selected) == original
        assert nodes._output_bound(selected) and nodes._output_bound(sibling)
        assert selected.inputs[nodes.OUTPUT_INPUTS["limit_to_gamut"]].default_value == 0.
        assert sibling.inputs[nodes.OUTPUT_INPUTS["limit_to_gamut"]].default_value == 1.
        assert not nodes._drain_preparations()
        assert nodes._scope_output_settings(selected) == (
            nodes._working_space(), nodes.OutputSettings(limit_to_gamut=False), True,
        )
        assert selected.inputs["Affected Only"].default_value == 1.
        assert sibling.inputs["Affected Only"].default_value == 0.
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
        nodes._save_pre(None)
        assert nodes._effective_output_bound(local, require_normal=True)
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
    node.limit_to_gamut = False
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
