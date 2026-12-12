"""Blender controls and host callbacks for Grade timing recordings."""

from datetime import datetime, timezone
import os
from pathlib import Path
import platform

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty
import gpu

from .. import localization
from ..features.vectorscope import editor, ui as scope_ui
from ..runtime import timing_recording


_grade = None
_pending = None
_draw_handle = None
_restore_observers = ()
_timing_handlers = ()


def _shader_editor(context):
    return (context.area is not None and context.area.type == "NODE_EDITOR"
            and context.space_data.tree_type == "ShaderNodeTree")


def _compositor_editor(context):
    return (context.area is not None and context.area.type == "NODE_EDITOR"
            and context.space_data.tree_type == "CompositorNodeTree")


def _selected_grade(context):
    shader = _shader_editor(context)
    compositor = _compositor_editor(context)
    if (_grade is None or not (shader or compositor)
            or _grade._lifecycle.reset_pending):
        return None
    node = editor.selected(context.space_data)
    if (not _grade._is_grade_node(node) or node.mute
            or shader and getattr(node, "pg_use_bake", False)
            or _grade._is_shared_grade_node(node) and node.pg_grade is None
            or compositor and node.id_data.bl_idname != "CompositorNodeTree"):
        return None
    return node


def _viewport_draw(recording, binding):
    context = bpy.context
    if timing_recording.active() is not recording:
        return
    if (context.window is not None and context.area is not None and context.region is not None
            and (context.window.as_pointer(), context.area.as_pointer(), context.region.as_pointer())
            == binding):
        shading = context.space_data.shading.type
        if shading in {"MATERIAL", "RENDERED"}:
            recording.viewport_draw(width=context.region.width, height=context.region.height,
                                    shading=shading)


def _environment(context, area, region):
    cpu_count = os.cpu_count()
    if hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0))
    return {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "os": platform.system(), "architecture": platform.machine(), "logical_cpus": cpu_count,
        "gpu_backend": gpu.platform.backend_type_get(), "gpu_vendor": gpu.platform.vendor_get(),
        "gpu_renderer": gpu.platform.renderer_get(), "gpu_version": gpu.platform.version_get(),
        "viewport": {"width": region.width, "height": region.height,
                     "shading": area.spaces.active.shading.type},
        "ui_scale": context.preferences.system.ui_scale,
        "render_engine": context.scene.render.engine,
        "working_space": _grade._working_space(),
    }


def _compositor_environment(context):
    cpu_count = os.cpu_count()
    if hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0))
    scene = context.scene
    render = scene.render
    return {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "os": platform.system(), "architecture": platform.machine(), "logical_cpus": cpu_count,
        "gpu_backend": gpu.platform.backend_type_get(), "gpu_vendor": gpu.platform.vendor_get(),
        "gpu_renderer": gpu.platform.renderer_get(), "gpu_version": gpu.platform.version_get(),
        "node_editor": {"width": context.area.width, "height": context.area.height,
                        "show_backdrop": bool(context.space_data.show_backdrop)},
        "ui_scale": context.preferences.system.ui_scale,
        "render_engine": render.engine,
        "compositor_device": getattr(render, "compositor_device", None),
        "compositor_precision": getattr(render, "compositor_precision", None),
        "resolution": {"width": render.resolution_x, "height": render.resolution_y,
                       "percentage": render.resolution_percentage},
        "frame_rate": {"fps": render.fps, "fps_base": render.fps_base},
        "working_space": _grade._working_space(),
    }


def _compositor_bake_state(node):
    tree = getattr(node, "node_tree", None)
    wrapper = _grade._bake_wrapper(node)
    image = getattr(node, "pg_bake_image", None)
    selector = (_grade.bake_graph.marked(wrapper, _grade.bake_graph.SELECTOR)
                if wrapper is not None else None)
    reader = (_grade.bake_graph.marked(wrapper, _grade.bake_graph.READER)
              if wrapper is not None else None)
    switch = selector.inputs.get("Switch") if selector is not None else None
    return {
        "bake_supported": _grade._is_shared_grade_node(node),
        "use_bake": bool(getattr(node, "pg_use_bake", False)),
        "bake_image_valid": _grade._bake.image_valid(node),
        "bake_image_size": (tuple(int(value) for value in image.size)
                            if image is not None else None),
        "wrapper_present": wrapper is not None,
        "node_tree_present": tree is not None,
        "wrapper_switch_on": (bool(switch.default_value)
                               if switch is not None else None),
        "wrapper_reader_matches_bake_image": (reader.image == image
                                                if reader is not None else None),
    }


def _start_recording(context, node, area, region):
    global _draw_handle, _restore_observers
    key = editor.key(context.window, context.area)
    source = _grade._source_for(node, _grade._working_space())
    recording = timing_recording.Recording(node.as_pointer(), source, key,
                                            _environment(context, area, region))
    preparation = _grade._preparation_runtime
    scope = scope_ui._runtime
    old_preparation = preparation.on_event
    old_scope = scope.timing

    def observe_preparation(stage, **fields):
        selected_source = fields.get("source_id")
        signature = fields.get("signature")
        if (selected_source == recording.source_id or selected_source is None
                and fields.get("lane") == "grade" and recording.tracks_preparation(signature)):
            # Host identities and arbitrary exception text are local to Blender.
            details = {name: value for name, value in fields.items()
                       if name not in {"source_id", "subscription_id", "error"}}
            if "error" in fields:
                details["failed"] = fields["error"] is not None
            recording.emit(stage, **details)
        if old_preparation is not None:
            old_preparation(stage, **fields)

    def observe_scope(stage, start, end, ticket, details):
        observed_editor = scope.editors.get(ticket.key)
        if (ticket.key == recording.editor_key and details.get("clock", "host") == "host"
                and observed_editor is not None and observed_editor.binding == grade_binding):
            recording.emit(
                f"scope_{stage}", start_ns=start, end_ns=end,
                capture_generation=details.get("capture_generation", ticket.generation),
                source_generation=ticket.source_generation, analysis_signature=ticket.analysis_signature,
                **{name: details[name] for name in ("capture_width", "capture_height", "current")
                   if name in details},
            )
        if old_scope is not None:
            old_scope(stage, start, end, ticket, details)

    grade_binding = editor.binding(node)
    binding = (context.window.as_pointer(), area.as_pointer(), region.as_pointer())
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(
        _viewport_draw, (recording, binding), "WINDOW", "POST_PIXEL",
    )
    _restore_observers = ((preparation, "on_event", observe_preparation, old_preparation),
                          (scope, "timing", observe_scope, old_scope))
    timing_recording.start(recording)
    preparation.on_event = observe_preparation
    scope.timing = observe_scope


def _start_compositor_recording(context, node):
    global _timing_handlers, _restore_observers
    key = editor.key(context.window, context.area)
    source = _grade._source_for(node, _grade._working_space())
    environment = _compositor_environment(context)
    environment["target_node_type"] = node.bl_idname
    environment["bake_state"] = _compositor_bake_state(node)
    recording = timing_recording.Recording(
        node.as_pointer(), source, key, environment,
        recording_type="compositor_playback", scene_pointer=context.scene.as_pointer(),
    )
    preparation = _grade._preparation_runtime
    old_preparation = preparation.on_event

    def observe_preparation(stage, **fields):
        selected_source = fields.get("source_id")
        signature = fields.get("signature")
        if (selected_source == recording.source_id or selected_source is None
                and fields.get("lane") == "grade" and recording.tracks_preparation(signature)):
            details = {name: value for name, value in fields.items()
                       if name not in {"source_id", "subscription_id", "error"}}
            if "error" in fields:
                details["failed"] = fields["error"] is not None
            recording.emit(stage, **details)
        if old_preparation is not None:
            old_preparation(stage, **fields)

    def observe_frame(scene, *_args):
        if timing_recording.active() is not recording:
            return
        try:
            if not recording.matches_scene(scene.as_pointer()):
                return
            with recording.measure("bake_state_snapshot"):
                bake_state = _compositor_bake_state(node)
            recording.frame_tick(
                int(scene.frame_current), float(scene.frame_subframe),
                playback=scene.as_pointer() in _grade._playback_sessions,
                bake_state=bake_state,
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return

    def playback_begin(scene, *_args):
        scene = scene or getattr(bpy.context, "scene", None)
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.playback_boundary("playback_started", int(scene.frame_current),
                                        float(scene.frame_subframe))

    def playback_end(scene, *_args):
        scene = scene or getattr(bpy.context, "scene", None)
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.playback_boundary("playback_stopped", int(scene.frame_current),
                                        float(scene.frame_subframe))

    def compositor_pre(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_started(scene.as_pointer())

    def compositor_post(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_finished(scene.as_pointer(), "completed")

    def compositor_cancel(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_finished(scene.as_pointer(), "cancelled")

    handlers = (
        (bpy.app.handlers.frame_change_post, observe_frame),
        (bpy.app.handlers.animation_playback_pre, playback_begin),
        (bpy.app.handlers.animation_playback_post, playback_end),
        (bpy.app.handlers.composite_pre, compositor_pre),
        (bpy.app.handlers.composite_post, compositor_post),
        (bpy.app.handlers.composite_cancel, compositor_cancel),
    )
    recording.playback_boundary("recording_started", int(context.scene.frame_current),
                                float(context.scene.frame_subframe))
    timing_recording.start(recording)
    preparation.on_event = observe_preparation
    _restore_observers = ((preparation, "on_event", observe_preparation, old_preparation),)
    for handler, callback in handlers:
        handler.append(callback)
    _timing_handlers = handlers


def _stop_recording(reason):
    global _draw_handle, _restore_observers, _timing_handlers, _pending
    report = timing_recording.stop(reason)
    if report is not None:
        _pending = report
    for owner, attr, observer, previous in _restore_observers:
        if getattr(owner, attr) is observer:
            setattr(owner, attr, previous)
    _restore_observers = ()
    for handler, callback in _timing_handlers:
        try:
            handler.remove(callback)
        except ValueError:
            pass
    _timing_handlers = ()
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None


def _pick_file(operator, context):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    operator.filepath = str(Path.home() / f"perceptual-grade-timing-{stamp}.json")
    context.window_manager.fileselect_add(operator)
    return {"RUNNING_MODAL"}


def _save(operator, context):
    global _pending
    if _pending is None or not operator.filepath:
        return {"CANCELLED"}
    path = Path(bpy.path.ensure_ext(bpy.path.abspath(operator.filepath), ".json"))
    try:
        timing_recording.write_report(path, _pending)
    except (OSError, ValueError, TypeError):
        operator.report({"ERROR"}, localization.tr("timing.save_failed"))
        return {"CANCELLED"}
    _pending = None
    if context.area is not None:
        context.area.tag_redraw()
    operator.report({"INFO"}, localization.tr("timing.saved"))
    return {"FINISHED"}


class PG_OT_start_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.start_timing_recording"
    bl_label = localization.native("timing.start")
    bl_translation_context = localization.CONTEXT

    @classmethod
    def poll(cls, context):
        return (timing_recording.active() is None and _pending is None
                and not bpy.app.background and context.window is not None
                and _selected_grade(context) is not None)

    def execute(self, context):
        node = _selected_grade(context)
        if _compositor_editor(context):
            _start_compositor_recording(context, node)
        else:
            target = scope_ui.recording_viewport(context.window)
            if target is None or target[0].spaces.active.shading.type not in {"MATERIAL", "RENDERED"}:
                self.report({"ERROR"}, localization.tr("timing.preview_required"))
                return {"CANCELLED"}
            _start_recording(context, node, *target)
        context.area.tag_redraw()
        return {"FINISHED"}


class PG_OT_stop_save_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.stop_save_timing_recording"
    bl_label = localization.native("timing.stop_save")
    bl_translation_context = localization.CONTEXT

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, _context):
        return timing_recording.active() is not None or _pending is not None

    def invoke(self, context, _event):
        _stop_recording("user")
        return _pick_file(self, context)

    def execute(self, context):
        _stop_recording("user")
        return _save(self, context)


class PG_OT_save_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.save_timing_recording"
    bl_label = localization.native("timing.save")
    bl_translation_context = localization.CONTEXT

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, _context):
        return _pending is not None

    def invoke(self, context, _event):
        return _pick_file(self, context)

    def execute(self, context):
        return _save(self, context)


class PG_PT_timing_recording(bpy.types.Panel):
    bl_idname = "PG_PT_timing_recording"
    bl_label = localization.native("timing.panel")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return ((_shader_editor(context) or _compositor_editor(context))
                and (_selected_grade(context) is not None
                     or timing_recording.active() is not None or _pending is not None))

    def draw(self, _context):
        self.layout.operator_context = "INVOKE_DEFAULT"
        if timing_recording.active() is not None:
            label = ("timing.recording_compositor"
                     if timing_recording.active().recording_type == "compositor_playback"
                     else "timing.recording")
            self.layout.label(text=localization.tr(label), icon="REC")
            self.layout.operator(PG_OT_stop_save_timing_recording.bl_idname)
        elif _pending is not None:
            self.layout.operator(PG_OT_save_timing_recording.bl_idname)
        else:
            self.layout.operator(PG_OT_start_timing_recording.bl_idname)


_CLASSES = (PG_OT_start_timing_recording, PG_OT_stop_save_timing_recording,
            PG_OT_save_timing_recording, PG_PT_timing_recording)


@persistent
def _load_pre(_filepath):
    _stop_recording("file_load")


def register(grade, callbacks):
    global _grade
    _grade = grade
    for cls in _CLASSES:
        if not cls.is_registered:
            bpy.utils.register_class(cls)
    callbacks.register_handlers("timing_recording", ((bpy.app.handlers.load_pre, _load_pre),))


def unregister(callbacks):
    global _grade
    _stop_recording("extension_disabled")
    errors = callbacks.unregister_handlers("timing_recording")
    for cls in reversed(_CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    _grade = None
    if errors:
        raise ExceptionGroup("Timing recording handler teardown failed", list(errors))
