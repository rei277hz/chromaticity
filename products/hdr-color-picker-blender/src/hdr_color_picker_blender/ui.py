"""Persistent viewport picker with deferred brush confirmation."""
import math
from types import SimpleNamespace

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty

from . import brush, display
from .controller import SliceIdentity
from .. import hdr_color_picker_core as model

_PROPERTY = 'hdr_color_picker_settings'
_BOUNDARIES = ('undo_pre', 'redo_pre', 'load_pre')


def create_ui(session):
    native_marker = None
    # Blender supplies the enum's integer value to its custom getter and setter.
    # Keep it for this enable cycle, independently of the current file and view.
    mode_number: int | None = None

    def _default_mode():
        try:
            space = display.working_space()
        except display.DisplayUnavailable:
            space = None
        mode = model.ACESCG if space == 'ACEScg' else model.REC709_SDR
        return model.MODES[mode].number

    def _mode_get(self):
        return _default_mode() if mode_number is None else mode_number

    def _mode_set(self, value):
        nonlocal mode_number
        mode_number = value

    def _settings(context):
        return getattr(context.window_manager, _PROPERTY)


    def _redraw(self, context):
        if context.screen is not None:
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
        controller = session.current_controller()
        if controller is not None:
            target = controller.native_preview.target(context.window_manager)
            if target is not None:
                target[1].tag_redraw()


    def _slice_changed(self, context):
        controller = session.current_controller()
        if controller is not None:
            controller.slice_changed(self, context.window_manager)
        _redraw(self, context)


    def _visibility(self, context):
        nonlocal mode_number
        if self.visible:
            if mode_number is None:
                mode_number = _default_mode()
        else:
            session.reset()
        _redraw(self, context)


    def _lightness_get(self):
        return float(self.get('_hdr_picker_j_hk', model.REFERENCE_WHITE_J))


    def _lightness_set(self, value):
        if math.isfinite(value):
            self['_hdr_picker_j_hk'] = min(max(value, 0.0), model.j_hk_max(self.mode))


    def _slider_get(self):
        maximum = model.j_hk_max(self.mode)
        return min(1.0, math.log1p(max(0.0, self.lightness) / 100.0) / math.log1p(maximum / 100.0))


    def _slider_set(self, position):
        maximum = model.j_hk_max(self.mode)
        if math.isfinite(position):
            self.lightness = (maximum if position >= 1.0 else
                              100.0 * math.expm1(max(0.0, position) * math.log1p(maximum / 100.0)))


    def _pick(settings):
        return model.evaluate(settings.lightness, settings.x, settings.y, settings.mode)


    def _drag_identity(context, settings):
        return (brush.capture(context), display.signature(context.scene, context.window),
                SliceIdentity.from_settings(settings))


    def _applicable(context):
        try:
            brush.capture(context)
            return True
        except (brush.BrushUnavailable, AttributeError, ReferenceError):
            return False


    class HDRPickerSettings(bpy.types.PropertyGroup):
        visible: BoolProperty(name='Show Color Picker', default=False, update=_visibility)
        mode: EnumProperty(name='Picking Mode', items=[
            (name, value.label, f'Pick in the {value.label.removeprefix("Direct ")} linear RGB cube',
             0, value.number)
            for name, value in model.MODES.items()], default=model.REC709_SDR,
            get=_mode_get, set=_mode_set, update=_slice_changed)
        lightness: FloatProperty(name='J_HK', description='Absolute lightness, with 203-nit appearance white at 100',
                                 min=0, max=max(model.j_hk_max(mode) for mode in model.MODES),
                                 precision=2, default=model.REFERENCE_WHITE_J,
                                 get=_lightness_get, set=_lightness_set, update=_slice_changed)
        lightness_slider: FloatProperty(name='J_HK ruler', description='Logarithmic lightness range of the selected cube',
                                        min=0, max=1, subtype='FACTOR',
                                        get=_slider_get, set=_slider_set)
        x: FloatProperty(name='Disk X', default=0, min=-1, max=1, update=_redraw)
        y: FloatProperty(name='Disk Y', default=0, min=-1, max=1, update=_redraw)


    class HDRPICKER_OT_confirm(bpy.types.Operator):
        bl_idname = 'hdr_color_picker.confirm'
        bl_label = 'Apply Brush Color'
        bl_description = 'Apply the preview to the active Grease Pencil Draw brush'
        # Native Brush settings deliberately bypass Blender's memfile undo.
        bl_options = {'REGISTER'}

        @classmethod
        def poll(cls, context):
            return _applicable(context)

        def execute(self, context):
            settings = _settings(context)
            try:
                # Fidelity is a gate for both interaction and writing.
                session.controller().require_view(context.scene, context.window)
                pick = _pick(settings)
                if not pick.valid:
                    raise brush.BrushUnavailable('Choose a color inside the selected RGB cube')
                brush.commit(context, brush.capture(context), pick.acescg)
            except (brush.BrushUnavailable, display.DisplayUnavailable) as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            return {'FINISHED'}


    class HDRPICKER_OT_open_native_preview(bpy.types.Operator):
        bl_idname = 'hdr_color_picker.open_native_preview'
        bl_label = 'Open Native Preview'
        bl_description = 'Open a float Image Editor preview with Blender color management'

        @classmethod
        def poll(cls, context):
            return _applicable(context)

        def execute(self, context):
            settings = _settings(context)
            settings.visible = True
            try:
                session.controller().open_native_preview(context, settings)
            except (brush.BrushUnavailable, display.DisplayUnavailable) as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            return {'FINISHED'}


    class HDRPICKER_OT_preset(bpy.types.Operator):
        bl_idname = 'hdr_color_picker.preset'
        bl_label = 'Picker Preset'
        preset: EnumProperty(items=[('WHITE','Diffuse White',''), ('BLACK','Black',''), ('BRUSH','Current Brush','')])

        def execute(self, context):
            settings = _settings(context)
            if self.preset == 'BRUSH':
                try:
                    code, valid = model.from_acescg(brush.current_acescg(context), settings.mode)
                    if not valid:
                        self.report({'WARNING'}, 'The brush color is unavailable in the selected RGB cube')
                        return {'CANCELLED'}
                except brush.BrushUnavailable as exc:
                    self.report({'WARNING'}, str(exc))
                    return {'CANCELLED'}
            else:
                code = (model.REFERENCE_WHITE_J if self.preset == 'WHITE' else 0., 0., 0.)
            settings.lightness, settings.x, settings.y = code
            return {'FINISHED'}


    class HDRPICKER_GT_slice(bpy.types.Gizmo):
        bl_idname = 'HDRPICKER_GT_slice'

        def setup(self):
            self.use_draw_modal = True
            self.use_draw_scale = False
            self.use_draw_offset_scale = False
            self._origin = (24, 64)
            self._size = (240, 240)

        def draw(self, context):
            settings = _settings(context)
            if not session.controller().draw(context.scene, settings, self._origin, self._size,
                                             context.window):
                return
            x = self._origin[0] + (settings.x + 1) * self._size[0] / 2
            y = self._origin[1] + (settings.y + 1) * self._size[1] / 2
            _crosshair(x, y)

        def test_select(self, context, location):
            ox, oy = self._origin
            w, h = self._size
            x, y = 2 * (location[0] - ox) / w - 1, 2 * (location[1] - oy) / h - 1
            return 0 if math.hypot(x, y) < 1 else -1

        def _preview(self, context, event):
            settings = _settings(context)
            ox, oy = self._origin
            w, h = self._size
            x = min(1, max(-1, 2 * (event.mouse_region_x - ox) / w - 1))
            y = min(1, max(-1, 2 * (event.mouse_region_y - oy) / h - 1))
            settings.x, settings.y = x, y

        def invoke(self, context, event):
            settings = _settings(context)
            self._initial = (settings.x, settings.y)
            self._drag = None
            try:
                identity = _drag_identity(context, settings)
                session.controller().require_view(context.scene, context.window)
            except (brush.BrushUnavailable, display.DisplayUnavailable):
                return {'CANCELLED'}
            self._drag = identity
            self._preview(context, event)
            return {'RUNNING_MODAL'}

        def modal(self, context, event, tweak):
            try:
                if _drag_identity(context, _settings(context)) != self._drag:
                    return {'CANCELLED'}
            except (brush.BrushUnavailable, display.DisplayUnavailable):
                return {'CANCELLED'}
            self._preview(context, event)
            return {'RUNNING_MODAL'}

        def exit(self, context, cancel):
            identity = getattr(self, '_drag', None)
            if identity is None:
                return
            self._drag = None
            settings = _settings(context)
            if not cancel:
                try:
                    if _drag_identity(context, settings) == identity:
                        bpy.ops.hdr_color_picker.confirm('EXEC_DEFAULT')
                        return
                except (brush.BrushUnavailable, display.DisplayUnavailable):
                    pass
            settings.x, settings.y = self._initial


    class HDRPICKER_GGT_picker(bpy.types.GizmoGroup):
        bl_idname = 'HDRPICKER_GGT_picker'
        bl_label = 'HDR Color Picker'
        bl_space_type = 'VIEW_3D'
        bl_region_type = 'WINDOW'
        bl_options = {'PERSISTENT', 'SHOW_MODAL_ALL'}

        @classmethod
        def poll(cls, context):
            return _settings(context).visible and _applicable(context)

        def setup(self, context):
            self.gizmos.new('HDRPICKER_GT_slice')


    class HDRPICKER_PT_panel(bpy.types.Panel):
        bl_idname = 'HDRPICKER_PT_panel'
        bl_label = 'HDR Color Picker'
        bl_space_type = 'VIEW_3D'
        bl_region_type = 'UI'
        bl_category = 'HDR Color'

        def draw(self, context):
            layout = self.layout
            settings = _settings(context)
            layout.prop(settings, 'visible')
            layout.operator('hdr_color_picker.open_native_preview')
            if not settings.visible:
                return
            layout.prop(settings, 'mode')
            layout.prop(settings, 'lightness_slider', slider=True)
            layout.prop(settings, 'lightness')
            if settings.lightness > model.j_hk_max(settings.mode):
                layout.label(text='J_HK exceeds this ruler', icon='INFO')
            row = layout.row(align=True)
            for preset, label in [('WHITE','White'), ('BLACK','Black'), ('BRUSH','Brush')]:
                row.operator('hdr_color_picker.preset', text=label).preset = preset
            pick = _pick(settings)
            hue, saturation = model.disk_hue_saturation(settings.x, settings.y)
            if math.isfinite(saturation):
                hue_text = f'{math.degrees(hue) % 360:.2f}°' if saturation > 0 else '—'
                layout.label(text=f'Hue  {hue_text}')
                layout.label(text=f'Raw saturation  {saturation:.5g}')
            if pick.valid:
                layout.label(text='Linear RGB  ' + '  '.join(f'{v:.5g}' for v in pick.rgb))
            else:
                layout.label(text='Unavailable in selected cube', icon='ERROR')
            row = layout.row()
            row.enabled = pick.valid and _applicable(context)
            row.operator('hdr_color_picker.confirm')
            if settings.visible:
                layout.label(text='Viewport preview limited to SDR range', icon='INFO')
            controller = session.current_controller()
            if controller is not None:
                if controller.message:
                    layout.label(text=controller.message, icon='INFO')
                native_status = controller.native_preview.status(context.window_manager)
                if native_status:
                    layout.label(text=native_status, icon='INFO')
            if not _applicable(context):
                layout.label(text='Use GP Draw in Color Attribute mode')


    _CLASSES = (HDRPickerSettings, HDRPICKER_OT_confirm, HDRPICKER_OT_open_native_preview,
                HDRPICKER_OT_preset,
                HDRPICKER_GT_slice, HDRPICKER_GGT_picker, HDRPICKER_PT_panel)
    _registered = session.app.blender.registration


    def _crosshair(x, y):
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        vertices = [(x-7, y), (x+7, y), (x, y-7), (x, y+7)]
        batch = batch_for_shader(shader, 'LINES', {'pos': vertices})
        shader.bind()
        shader.uniform_float('color', (1, 1, 1, 1))
        batch.draw(shader)


    def _draw_native_marker():
        context = bpy.context
        controller = session.current_controller()
        if controller is None:
            return
        target = controller.native_preview.target(context.window_manager)
        if target is None or context.area != target[1] or context.space_data.image is None:
            return
        settings = _settings(context)
        if controller.identity != SliceIdentity.from_settings(settings):
            return
        x, y = context.region.view2d.view_to_region((settings.x + 1) / 2,
                                                    (settings.y + 1) / 2, clip=False)
        _crosshair(x, y)


    @persistent
    def _boundary(*args):
        session.reset()

    @persistent
    def _before_save(*args):
        controller = session.current_controller()
        if controller is not None:
            controller.native_preview.close()


    def _tick():
        if session.closed or not _registered:
            return None
        instance = session.current_controller()
        preparing = instance is not None and instance.pending is not None
        runtime = session.app.execution.current_runtime()
        if runtime is not None and not runtime.closed:
            runtime.poll()
        if preparing:
            areas = []
            for window in bpy.context.window_manager.windows:
                if _settings(bpy.context).visible:
                    for area in window.screen.areas:
                        if area.type == 'VIEW_3D' and area.spaces.active.show_gizmo:
                            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                            if region is not None:
                                with bpy.context.temp_override(window=window, area=area, region=region):
                                    if _applicable(bpy.context):
                                        areas.append(area)
            if not areas and instance.native_preview.target(bpy.context.window_manager) is None:
                instance.reset()
            for area in areas:
                area.tag_redraw()
        if instance is not None:
            instance.update_native_preview(bpy.context.window_manager, _settings(bpy.context))
        return .1


    def register():
        nonlocal native_marker
        try:
            for cls in _CLASSES:
                _registered.register_class(cls)
            _registered.property(bpy.types.WindowManager, _PROPERTY,
                                 bpy.props.PointerProperty(type=HDRPickerSettings))
            for name in _BOUNDARIES:
                _registered.handler(getattr(bpy.app.handlers, name), _boundary)
            _registered.handler(bpy.app.handlers.save_pre, _before_save)
            native_marker = bpy.types.SpaceImageEditor.draw_handler_add(
                _draw_native_marker, (), 'WINDOW', 'POST_PIXEL')
            _registered.timer(_tick, first_interval=.1, persistent=True)
        except Exception:
            session.close()
            raise



    def stop():
        nonlocal native_marker
        if native_marker is not None:
            bpy.types.SpaceImageEditor.draw_handler_remove(native_marker, 'WINDOW')
            native_marker = None
        if bpy.app.timers.is_registered(_tick):
            bpy.app.timers.unregister(_tick)
        if _before_save in bpy.app.handlers.save_pre:
            bpy.app.handlers.save_pre.remove(_before_save)
        for name in _BOUNDARIES:
            handlers = getattr(bpy.app.handlers, name)
            if _boundary in handlers:
                handlers.remove(_boundary)

    return SimpleNamespace(classes=_CLASSES, register=register, stop=stop, tick=_tick,
                           HDRPickerSettings=HDRPickerSettings, HDRPICKER_GT_slice=HDRPICKER_GT_slice,
                           HDRPICKER_OT_confirm=HDRPICKER_OT_confirm,
                           HDRPICKER_OT_open_native_preview=HDRPICKER_OT_open_native_preview)
