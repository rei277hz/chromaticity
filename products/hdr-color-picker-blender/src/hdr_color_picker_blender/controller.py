"""Private value state, asynchronous slice requests, and owned GPU resources."""
from dataclasses import dataclass
import logging
import numpy as np
from . import display
from ..blender_runtime.execution.contracts import JobSpec


@dataclass(frozen=True)
class SliceIdentity:
    lightness: float
    mode: str
    width: int = 160
    height: int = 160

    def inputs(self):
        return dict(j=self.lightness, width=self.width, height=self.height, mode=self.mode)

    @classmethod
    def from_settings(cls, settings):
        return cls(float(settings.lightness), settings.mode)


class Controller:
    def __init__(self, app):
        from .gpu import Renderer
        from .native_preview import NativePreview
        self.app = app
        self.arena = app.ownership.arena()
        self.renderer = Renderer()
        self.native_preview = NativePreview()
        self.closed = False
        self.texture_ref = None
        self.slice_pixels = None
        self.view = None
        self.identity = None
        self.pending = None
        self.message = None
        self.gpu_failed = False
        self.failure = None
        self.view_failure = None

    def _discard_slice(self):
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        self.identity = None
        self.texture_ref = None
        self.slice_pixels = None

    def slice_changed(self, settings, window_manager):
        if self.identity is not None and SliceIdentity.from_settings(settings) != self.identity:
            self._discard_slice()
            self.native_preview.update(window_manager, None, None, None)

    def reset(self):
        if self.closed:
            return
        self.native_preview.close()
        self.renderer.reset()
        self._discard_slice()
        if self.view is not None:
            self.view.close()
        self.view = None
        self.arena.begin()
        self.arena.native_replaced()
        self.arena.recovered(self.arena.state.token)
        self.gpu_failed = False
        self.failure = None
        self.view_failure = None
        self.message = None

    def require_view(self, scene, window=None):
        """Prepare the real presentation before admitting interaction or writes."""
        self.app.require_open()
        if self.app.lifecycle is not None and self.app.lifecycle.state.phase != 'active':
            raise display.DisplayUnavailable('Picker resources require recovery')
        key = display.signature(scene, window)
        if self.view_failure is not None and self.view_failure[0] == key:
            raise display.DisplayUnavailable(self.view_failure[1])
        if self.view is not None and self.view.identity == key:
            return self.view
        if self.view is not None:
            self.view.close()
        self.view = None
        view = None
        try:
            view = display.processor(scene, window)
            view.gpu(viewport_overlay=True)
        except Exception as exc:
            if view is not None:
                view.close()
            self.message = 'Picker preview unavailable: ' + str(exc)
            self.view_failure = key, self.message
            raise display.DisplayUnavailable(self.message) from exc
        self.view = view
        self.view_failure = None
        return view

    def update(self, scene, settings, window=None):
        self.app.drain_finalizers()
        view_key = display.signature(scene, window)
        identity = SliceIdentity.from_settings(settings)
        if identity != self.identity:
            self._discard_slice()
        if self.failure == (view_key, identity):
            return False
        self.require_view(scene, window)
        if identity != self.identity:
            self.identity = identity
            if not self.gpu_failed:
                try:
                    self._upload(self.renderer.render_slice(**identity.inputs()))
                    self.message = None
                    return True
                except Exception:
                    logging.getLogger(__name__).exception('Picker GPU slice failed; using CPU helper')
                    self.gpu_failed = True
            # Named fields at the boundary; no positional cross-module contract.
            self.pending = self.app.execution.get_runtime().submit(JobSpec('picker_slice', identity.inputs(),
                                                       key=identity.inputs()))
            self.message = 'Preparing color slice…'
        if self.pending is not None:
            handle = self.pending
            self.app.execution.get_runtime().poll()
            if self.pending is handle and self.identity == identity and handle.done():
                self.pending = None
                self._upload(handle.result())
                self.message = None
        return True

    def _upload(self, rgba):
        import gpu
        # Model rows run top to bottom; GPU texture origin runs bottom to top.
        pixels = np.ascontiguousarray(rgba[::-1], dtype=np.float32)
        texture = gpu.types.GPUTexture((pixels.shape[1], pixels.shape[0]), format='RGBA32F',
                                      data=gpu.types.Buffer('FLOAT', pixels.shape, pixels))
        self.texture_ref = self.arena.retain(texture, 'picker.slice')
        self.slice_pixels = rgba

    def open_native_preview(self, context, settings):
        self.require_view(context.scene, context.window)
        self.native_preview.open(context)
        self.update_native_preview(context.window_manager, settings)

    def update_native_preview(self, window_manager, settings):
        target = self.native_preview.target(window_manager)
        pixels = working_space = error = None
        if target is not None:
            window, _ = target
            try:
                # A native preview can stay open while the painting gizmo is hidden
                # or another scene's viewport was the most recent one to draw.
                if self.update(window.scene, settings, window):
                    working_space = self.view.identity.working_space
                    pixels = self.slice_pixels
                else:
                    error = self.message
            except Exception as exc:
                error = str(exc)
        self.native_preview.update(window_manager, working_space, pixels, error)

    def draw(self, scene, settings, origin, size, window=None):
        try:
            if not self.update(scene, settings, window):
                return False
            texture = self.arena.resolve(self.texture_ref)
            if texture is not None:
                import gpu
                previous = gpu.state.blend_get()
                try:
                    gpu.state.blend_set('ALPHA')
                    self.view.gpu(viewport_overlay=True).draw(texture, origin, size)
                finally:
                    gpu.state.blend_set(previous)
                return True
        except Exception as exc:
            self.message = str(exc)
            try:
                self.failure = (display.signature(scene, window), SliceIdentity.from_settings(settings))
            except Exception:
                self.failure = None
            self._discard_slice()
        return False

    def close(self):
        if self.closed:
            return
        try:
            self.reset()
        finally:
            # A failed display teardown cannot retain device resources or
            # abandon the exact arena needed for terminal App cleanup.
            self.renderer.reset()
            self.view = self.texture_ref = self.pending = None
            self.slice_pixels = None
            self.arena.close()
            self.closed = True
