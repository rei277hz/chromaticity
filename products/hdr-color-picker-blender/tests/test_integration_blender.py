"""Host borrows, independent installed copies, and real CPU helper dispatch."""
import importlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
import gpu
import numpy as np

from bl_ext.picker_tests import hdr_color_picker as hdr_color_picker
from bl_ext.picker_tests.hdr_color_picker import hdr_color_picker_core as model
from bl_ext.picker_tests.hdr_color_picker.hdr_color_picker_blender import brush, controller, display, registered_session
from bl_ext.picker_tests.hdr_color_picker.blender_runtime.execution.contracts import JobSpec


def context_for(native_brush):
    return SimpleNamespace(mode='PAINT_GREASE_PENCIL', object=bpy.context.scene,
                           scene=bpy.context.scene,
                           tool_settings=SimpleNamespace(gpencil_paint=SimpleNamespace(
                               brush=native_brush, color_mode='VERTEXCOLOR')))


class IntegrationTests(unittest.TestCase):
    def test_mode_defaults_on_first_use_and_stays_selected_until_reenabled(self):
        for space, default in (('ACEScg', model.ACESCG), ('Linear Rec.709', model.REC709_SDR)):
            with self.subTest(space=space):
                other_space = 'ACEScg' if space == 'Linear Rec.709' else 'Linear Rec.709'
                hdr_color_picker.unregister()
                hdr_color_picker.register()
                with patch.object(display, 'working_space', return_value=space):
                    settings = bpy.context.window_manager.hdr_color_picker_settings
                    settings.visible = True
                    self.assertEqual(settings.mode, default)
                    settings.mode = model.P3_HDR
                    settings.visible = False
                with patch.object(display, 'working_space', return_value=other_space):
                    settings.visible = True
                    self.assertEqual(settings.mode, model.P3_HDR)
                    settings.visible = False

    def test_lightness_editing_uses_the_selected_cube_bound(self):
        settings = bpy.context.window_manager.hdr_color_picker_settings
        for mode in model.MODES:
            with self.subTest(mode=mode):
                settings.mode = mode
                limit = model.j_hk_max(mode)
                settings.lightness = 1e6
                self.assertEqual(settings.lightness, limit)
                settings.lightness_slider = 0.
                self.assertEqual(settings.lightness, 0.)
                settings.lightness_slider = .5
                self.assertAlmostEqual(settings.lightness, 100 * (np.sqrt(1 + limit / 100) - 1),
                                       delta=.002)
                settings.lightness_slider = 1.
                self.assertEqual(settings.lightness, limit)
        settings.mode = model.ACESCG
        settings.lightness = 4000.
        settings.x, settings.y = -.2, .3
        code = (settings.lightness, settings.x, settings.y)
        settings.mode = model.REC709_SDR
        self.assertEqual((settings.lightness, settings.x, settings.y), code)
        self.assertEqual(settings.lightness_slider, 1.)
        self.assertFalse(model.evaluate(*code, settings.mode).valid)
        settings.mode = model.ACESCG
        self.assertTrue(model.evaluate(*code, settings.mode).valid)
        settings.lightness, settings.x, settings.y = model.REFERENCE_WHITE_J, 0., 0.

    def test_failed_reset_retains_repair_gate_until_native_retry(self):
        session = registered_session()
        instance = session.controller()
        with patch.object(instance.renderer, 'reset', side_effect=RuntimeError('reset interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'reset interrupted'):
                session.reset()
        self.assertEqual(session.app.lifecycle.state.phase, 'repair_needed')
        with self.assertRaises(display.DisplayUnavailable):
            instance.require_view(bpy.context.scene)
        session.reset()
        self.assertEqual(session.app.lifecycle.state.phase, 'active')
        self.assertEqual(instance.arena.physical_counts(), (0, 0))

    def test_real_gp_context_preview_cancel_commit_and_gate(self):
        """Run the production gizmo callbacks against actual paint-mode RNA."""
        if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.grease_pencil_add(type='EMPTY')
        bpy.ops.object.mode_set(mode='PAINT_GREASE_PENCIL')
        area = next(area for area in bpy.context.screen.areas if area.type == 'VIEW_3D')
        region = next(region for region in area.regions if region.type == 'WINDOW')
        try:
            with bpy.context.temp_override(area=area, region=region):
                context = bpy.context
                paint = context.tool_settings.gpencil_paint
                paint.color_mode = 'VERTEXCOLOR'
                native = paint.brush
                self.assertFalse(native.gpencil_settings.pin_draw_mode)
                self.assertFalse(native.gpencil_settings.use_material_pin)
                native.color = (.1, .2, .3)
                original = tuple(native.color)
                settings = getattr(context.window_manager, 'hdr_color_picker_settings')
                settings.mode = model.REC2020_HDR
                settings.lightness, settings.x, settings.y = 150, -.15, .2
                initial = (settings.lightness, settings.x, settings.y)
                picker_gizmo = registered_session().ui.HDRPICKER_GT_slice
                gizmo = SimpleNamespace(_origin=(24, 64), _size=(240, 240))
                gizmo._preview = lambda ctx, event: picker_gizmo._preview(gizmo, ctx, event)
                event = SimpleNamespace(mouse_region_x=144, mouse_region_y=184)
                self.assertEqual(picker_gizmo.test_select(gizmo, context, (24, 64)), -1)
                self.assertEqual(picker_gizmo.invoke(gizmo, context, event), {'RUNNING_MODAL'})
                self.assertEqual(tuple(native.color), original)
                self.assertEqual((settings.x, settings.y), (0., 0.))
                self.assertEqual(picker_gizmo.modal(gizmo, context, event, set()), {'RUNNING_MODAL'})
                picker_gizmo.exit(gizmo, context, True)
                self.assertEqual((settings.x, settings.y), initial[1:])
                self.assertEqual(tuple(native.color), original)

                for owner, name, changed in (
                    (settings, 'mode', model.P3_HDR),
                    (settings, 'lightness', 160.),
                    (context.scene.view_settings, 'exposure', context.scene.view_settings.exposure + 1),
                    (native, 'color', (.15, .2, .25)),
                ):
                    with self.subTest(changed=name):
                        old = getattr(owner, name)
                        if name == 'color':
                            old = tuple(old)
                        self.assertEqual(picker_gizmo.invoke(gizmo, context, event), {'RUNNING_MODAL'})
                        setattr(owner, name, changed)
                        before = tuple(native.color)
                        self.assertEqual(picker_gizmo.modal(gizmo, context, event, set()), {'CANCELLED'})
                        picker_gizmo.exit(gizmo, context, True)
                        self.assertEqual((settings.x, settings.y), initial[1:])
                        self.assertEqual(tuple(native.color), before)
                        setattr(owner, name, old)

                # Actual WM undo/redo dispatch is covered by the foreground runner.
                self.assertEqual(picker_gizmo.invoke(gizmo, context, event), {'RUNNING_MODAL'})
                picker_gizmo.exit(gizmo, context, False)
                self.assertGreater(max(paint.brush.color), 1)
                committed = tuple(native.color)
                settings.mode = model.REC709_SDR
                self.assertEqual((settings.lightness, settings.x, settings.y), (150, 0., 0.))
                self.assertEqual(bpy.ops.hdr_color_picker.confirm(), {'CANCELLED'})
                self.assertEqual(tuple(native.color), committed)
                settings.mode = model.REC2020_HDR
                self.assertEqual(bpy.ops.hdr_color_picker.preset(preset='BLACK'), {'FINISHED'})
                self.assertEqual(bpy.ops.hdr_color_picker.preset(preset='BRUSH'), {'FINISHED'})
                pick = model.evaluate(settings.lightness, settings.x, settings.y, settings.mode)
                self.assertTrue(pick.valid)
                np.testing.assert_allclose(pick.acescg, brush.current_acescg(context),
                                           atol=2e-6, rtol=2e-6)
                # A view feature outside the fidelity gate prevents interaction/write.
                context.scene.view_settings.use_white_balance = True
                before = tuple(context.tool_settings.gpencil_paint.brush.color)
                self.assertEqual(registered_session().ui.HDRPICKER_GT_slice.invoke(gizmo, context, event), {'CANCELLED'})
                self.assertEqual(bpy.ops.hdr_color_picker.confirm(), {'CANCELLED'})
                self.assertEqual(tuple(context.tool_settings.gpencil_paint.brush.color), before)
                context.scene.view_settings.use_white_balance = False
                registered_session().reset()
                with patch.object(display.DisplayTransform, 'gpu', side_effect=RuntimeError('shader failure')):
                    self.assertEqual(registered_session().ui.HDRPICKER_GT_slice.invoke(gizmo, context, event), {'CANCELLED'})
                    self.assertEqual(bpy.ops.hdr_color_picker.confirm(), {'CANCELLED'})
                # Cached presentation failure continues to gate the same view.
                self.assertEqual(bpy.ops.hdr_color_picker.confirm(), {'CANCELLED'})
                self.assertEqual(tuple(context.tool_settings.gpencil_paint.brush.color), before)
                registered_session().reset()
        finally:
            if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')

    def test_brush_hdr_conversion_and_concurrent_edit_rejection(self):
        native = bpy.data.brushes.new('HDR test brush', mode='PAINT_GREASE_PENCIL')
        try:
            native.gpencil_brush_type = 'DRAW'
            bpy.ops.wm.set_working_color_space(working_space='Linear Rec.709')
            context = context_for(native)
            identity = brush.capture(context)
            original = tuple(native.color)
            pick = model.evaluate(150, 0, 0, model.REC2020_HDR)
            self.assertTrue(pick.valid)
            self.assertEqual(tuple(native.color), original)  # preview has no write
            brush.commit(context, identity, pick.acescg)
            from mathutils import Color
            expected = Color(pick.acescg).from_acescg_to_scene_linear()
            np.testing.assert_allclose(native.color, expected, rtol=2e-6, atol=1e-6)
            self.assertGreater(max(native.color), 1)
            np.testing.assert_allclose(brush.current_acescg(context), pick.acescg, rtol=2e-6, atol=1e-6)
            with self.assertRaises(brush.BrushUnavailable):
                brush.commit(context, identity, pick.acescg)
            before = tuple(native.color)
            # AP1 green is selectable in its cube and negative in Linear Rec.709.
            with self.assertRaisesRegex(brush.BrushUnavailable, 'cannot be stored'):
                brush.commit(context, brush.capture(context), (0., 1., 0.))
            self.assertEqual(tuple(native.color), before)
            native.gpencil_settings.pin_draw_mode = True
            with self.assertRaises(brush.BrushUnavailable):
                brush.capture(context)
        finally:
            bpy.data.brushes.remove(native)

    def test_native_cpu_worker_dispatch_and_session(self):
        service = registered_session().app.execution.get_runtime()
        handle = service.submit(JobSpec('picker_slice',
                                       dict(j=100, width=17, height=13, mode=model.ACESCG)))
        actual = handle.result(timeout=90)
        np.testing.assert_array_equal(actual, model.render_slice(100, 17, 13, model.ACESCG))
        self.assertNotEqual(service.helpers['bulk'].process.pid, __import__('os').getpid())

    def test_private_arenas_and_disable_do_not_touch_peer(self):
        from bl_ext.picker_tests.hdr_color_picker import color_core
        from bl_ext.picker_tests.hdr_color_picker.blender_runtime import ForeignOwnerError

        peer = importlib.import_module('bl_ext.picker_tests.perceptual_grade')
        peer.register()
        try:
            from bl_ext.picker_tests.perceptual_grade import color_core as peer_core
            from bl_ext.picker_tests.perceptual_grade.features.grade import host
            self.assertIsNot(color_core, peer_core)
            self.assertFalse(any(name.startswith((
                'bl_ext.picker_tests.hdr_color_picker._vendor',
                'bl_ext.picker_tests.perceptual_grade._vendor')) for name in sys.modules))
            picker_app = registered_session().app
            old_token = picker_app.ownership.retain(object(), 'test')
            hdr_color_picker.unregister()
            self.assertTrue(picker_app.closed)
            self.assertTrue(host.PGShaderGrade.is_registered)
            hdr_color_picker.register()
            new_app = registered_session().app
            self.assertIsNot(new_app, picker_app)
            with self.assertRaises(ForeignOwnerError):
                new_app.ownership.resolve(old_token)
            with self.assertRaises(ForeignOwnerError):
                new_app.ownership.release(old_token)
            retained = object()
            new_token = new_app.ownership.retain(retained, 'test')
            runtime = new_app.execution.get_runtime()
            peer.unregister()
            self.assertFalse(host.PGShaderGrade.is_registered)
            self.assertIs(new_app.ownership.resolve(new_token), retained)
            self.assertFalse(runtime.closed)
            peer.register()
            self.assertTrue(host.PGShaderGrade.is_registered)
            self.assertTrue(hasattr(bpy.types.WindowManager, 'hdr_color_picker_settings'))
            new_app.ownership.release(new_token)
        finally:
            peer.unregister()

    def test_controller_cpu_fallback_and_boundary_release(self):
        gpu.init()
        instance = controller.Controller(registered_session().app)
        settings = SimpleNamespace(lightness=100, mode=model.ACESCG)
        try:
            instance.gpu_failed = True
            instance.update(bpy.context.scene, settings)
            self.assertIsNotNone(instance.pending)
            instance.pending.result(timeout=90)
            instance.update(bpy.context.scene, settings)
            self.assertIsNotNone(instance.arena.resolve(instance.texture_ref))
            instance.reset()
            self.assertEqual(instance.arena.physical_counts(), (0, 0))
            self.assertIsNone(instance.pending)
        finally:
            instance.close()

    def test_late_slice_result_cannot_replace_the_new_mode(self):
        instance = controller.Controller(registered_session().app)
        instance.gpu_failed = True
        scene = bpy.context.scene
        settings = SimpleNamespace(lightness=150, mode=model.REC709_SDR)
        old, new = Mock(), Mock()
        old.done.return_value = new.done.return_value = False
        runtime = instance.app.execution.get_runtime()
        try:
            with (patch.object(runtime, 'submit', side_effect=[old, new]) as submit,
                  patch.object(runtime, 'poll'),
                  patch.object(instance, '_upload') as upload):
                instance.update(scene, settings)
                self.assertIs(instance.pending, old)
                settings.mode = model.P3_HDR
                old.done.return_value = True
                instance.update(scene, settings)
                old.cancel.assert_called_once_with()
                old.result.assert_not_called()
                self.assertIs(instance.pending, new)
                self.assertIsNone(instance.slice_pixels)
                self.assertIsNone(instance.texture_ref)
                upload.assert_not_called()
                self.assertEqual([call.args[0].inputs['mode'] for call in submit.call_args_list],
                                 [model.REC709_SDR, model.P3_HDR])
                new.done.return_value = True
                instance.update(scene, settings)
                upload.assert_called_once_with(new.result.return_value)
        finally:
            instance.close()

    def test_pending_preview_is_retired_after_leaving_paint(self):
        instance = registered_session().controller()
        instance.reset()
        instance.gpu_failed = True
        # Use a different lightness from the fallback case so this job is queued.
        settings = SimpleNamespace(lightness=101, mode=model.ACESCG)
        with patch.object(instance.app.execution.get_runtime(), 'poll'):
            instance.update(bpy.context.scene, settings)
        self.assertIsNotNone(instance.pending)
        if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(registered_session().ui.tick(), .1)
        self.assertIsNone(instance.pending)
        self.assertEqual(instance.arena.physical_counts(), (0, 0))

    def test_repeated_enable_disable_retires_controller_arenas(self):
        # Earlier tests can initialize the App's default arena as well as the
        # controller's private arena. Measure the lifecycle of a fresh session.
        hdr_color_picker.unregister()
        hdr_color_picker.register()
        previous = []
        for _ in range(3):
            lifecycle = registered_session()
            instance = lifecycle.controller()
            token = instance.arena.retain(object(), 'test')
            self.assertEqual(len(lifecycle.app.ownership.snapshots()), 1)
            previous.append(lifecycle.app.identity)
            hdr_color_picker.unregister()
            self.assertTrue(lifecycle.closed)
            self.assertTrue(lifecycle.app.closed)
            self.assertIsNone(lifecycle.app.ownership.resolve(token))
            self.assertEqual(lifecycle.app.ownership.snapshots(), ())
            hdr_color_picker.register()
        self.assertEqual(len(set(previous)), 3)
        self.assertIsNone(registered_session().current_controller())

    def test_pending_preview_is_retired_when_viewport_gizmos_are_hidden(self):
        if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.grease_pencil_add(type='EMPTY')
        bpy.ops.object.mode_set(mode='PAINT_GREASE_PENCIL')
        bpy.context.tool_settings.gpencil_paint.color_mode = 'VERTEXCOLOR'
        settings = bpy.context.window_manager.hdr_color_picker_settings
        settings.visible = True
        areas = [(area, area.spaces.active.show_gizmo)
                 for window in bpy.context.window_manager.windows
                 for area in window.screen.areas if area.type == 'VIEW_3D']
        instance = registered_session().controller()
        try:
            for area, _ in areas:
                area.spaces.active.show_gizmo = False
            instance.reset()
            instance.gpu_failed = True
            instance.update(bpy.context.scene, settings)
            self.assertIsNotNone(instance.pending)
            registered_session().ui.tick()
            self.assertIsNone(instance.pending)
            self.assertEqual(instance.arena.physical_counts(), (0, 0))
        finally:
            for area, visible in areas:
                area.spaces.active.show_gizmo = visible
            settings.visible = False
            bpy.ops.object.mode_set(mode='OBJECT')
