"""Verify the installed extension's Blender translation registration."""

import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import addon_utils
import blf
import bpy


repository, report = map(Path, sys.argv[sys.argv.index("--") + 1:])
bpy.context.preferences.extensions.repos.new(
    name="Perceptual Grade localization test",
    module="pg_grade_localization",
    custom_directory=str(repository),
)
extension = importlib.import_module(
    "bl_ext.pg_grade_localization.perceptual_grade"
)
addon_utils.enable(extension.__name__, default_set=False)
nodes = importlib.import_module(
    "bl_ext.pg_grade_localization.perceptual_grade.features.grade.host"
)
localization = nodes.localization
assert localization._registered
stage_panels = (nodes.PG_PT_gizmo, nodes.PG_PT_linear, nodes.PG_PT_warp, nodes.PG_PT_tone,
                nodes.PG_PT_toning, nodes.PG_PT_appearance, nodes.PG_PT_output)
assert all(panel.is_registered for panel in stage_panels)
assert [panel.bl_order for panel in stage_panels] == list(range(7))
assert "HIDE_HEADER" in nodes.PG_PT_gizmo.bl_options
assert tuple(panel.section for panel in stage_panels[1:]) == nodes._SECTIONS
assert localization.tr("node.grade.title", locale="zh_CN") == "调色"
assert localization.resolve_locale("zh_CN") == "zh_HANS"

# The Warp rail reserves its rightmost 32 pixels for the numeric value.
geometry = importlib.import_module(extension.__name__ + ".features.vectorscope.geometry")
rail = geometry.layout("WARP", 1200, 900)["warp_neutral_protection"]
blf.size(0, 9)
for locale in ("en", "zh_HANS"):
    label = localization.tr("property.warp_neutral_protection", locale=locale)
    assert blf.dimensions(0, label)[0] <= rail[2] - 32, (label, blf.dimensions(0, label))

view = bpy.context.preferences.view
old_language = view.language
old_interface = view.use_translate_interface
old_tooltips = view.use_translate_tooltips
try:
    language_ids = {
        item.identifier
        for item in view.bl_rna.properties["language"].enum_items
    }
    chinese_locale = next(
        (value for value in ("zh_CN", "zh_HANS") if value in language_ids), None
    )
    if chinese_locale is None:
        raise AssertionError("Blender does not expose a Simplified Chinese locale")
    view.language = chinese_locale
    view.use_translate_interface = True
    view.use_translate_tooltips = False
    assert bpy.app.translations.pgettext_iface(
        "Exposure", localization.CONTEXT
    ) == "曝光"
    assert bpy.app.translations.pgettext_iface("Color") == "颜色"
    assert bpy.app.translations.pgettext_iface("Perceptual Grade") == "感知调色"
    assert bpy.app.translations.pgettext_tip(
        "Exposure in stops. +1 doubles linear RGB values.", localization.CONTEXT
    ) == "Exposure in stops. +1 doubles linear RGB values."
    status_node = SimpleNamespace(as_pointer=lambda: 0, get=lambda key: {
        nodes._NODE_PENDING: "status.showing_last_good",
        nodes._NODE_ERROR: True,
        nodes._NODE_ANIMATION_ERROR: True,
    }.get(key))
    assert nodes._pending_message(status_node) == "正在更新 - 显示上一个有效结果"
    assert nodes._kernel_error_text(status_node) == "调色失败，输出不可靠"
    assert nodes._animation_error_text(status_node) == "无法创建动画关键帧"

    view.use_translate_interface = False
    view.use_translate_tooltips = True
    for panel in stage_panels[1:]:
        tip = nodes.PG_OT_reset_section.description(None, SimpleNamespace(section=panel.section))
        assert tip == localization.tr("action.reset_" + panel.section.lower() + "_description",
                                      locale="zh_HANS")
    assert "D60" in localization.tr("tooltip.working_white", locale="zh_HANS")
    assert nodes.PG_OT_bake.description(None, SimpleNamespace(is_property_set=lambda name: True)) == (
        localization.tr("action.cancel_bake_description", locale="zh_HANS")
    )
    assert bpy.app.translations.pgettext_iface(
        "Exposure", localization.CONTEXT
    ) == "Exposure"
    assert bpy.app.translations.pgettext_iface("Color") == "Color"
    assert bpy.app.translations.pgettext_tip(
        "Exposure in stops. +1 doubles linear RGB values.", localization.CONTEXT
    ) == "曝光量以档为单位。+1 会使线性 RGB 数值加倍。"
    assert nodes._pending_message(status_node) == "Updating - showing last-good result"
    assert nodes._kernel_error_text(status_node) == "Grade failed. Output is unreliable"
    assert nodes._animation_error_text(status_node) == "Could not create an animation keyframe"
finally:
    view.language = old_language
    view.use_translate_interface = old_interface
    view.use_translate_tooltips = old_tooltips

addon_utils.disable(extension.__name__, default_set=False)
assert not localization._registered
assert not nodes.PGShaderGrade.is_registered
report.write_text(json.dumps({"registered": localization._registered}))
