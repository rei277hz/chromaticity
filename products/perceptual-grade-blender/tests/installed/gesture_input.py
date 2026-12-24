"""Drive the installed Grade router from a Blender acceptance test."""

import time
from types import SimpleNamespace

import bpy


class FixtureClock:
    """Measure fixture time only while Blender can handle input."""

    def __init__(self, manager, *, monotonic=time.monotonic):
        self.manager = manager
        self._monotonic = monotonic
        self._pause_started = None
        self._paused_seconds = 0.0

    def paused(self):
        now = self._monotonic()
        if self.manager.is_interface_locked:
            if self._pause_started is None:
                self._pause_started = now
            return True
        if self._pause_started is not None:
            self._paused_seconds += now - self._pause_started
            self._pause_started = None
        return False

    def now(self):
        now = self._monotonic() if self._pause_started is None else self._pause_started
        return now - self._paused_seconds

    def advance(self, steps):
        if self.paused():
            return .05
        return next(steps)


class GestureInput:
    def __init__(self, nodes, clock):
        self.nodes = nodes
        self.clock = clock
        self._invoke_events = None

    def replay_last_event_on_invoke(self):
        """Use fixture input for observer handoff. Call before extension registration."""
        self._invoke_events = {}
        operator_class = self.nodes.PG_OT_gesture_router
        original = operator_class.invoke

        def invoke(router, context, event):
            window = context.window
            if window is not None:
                # Direct modal dispatch does not update Blender's last window event.
                event = self._invoke_events.get(window.as_pointer(), event)
            return original(router, context, event)

        operator_class.invoke = invoke

    def ready(self, window):
        return not self.clock.manager.is_interface_locked and self._router(window) is not None

    def _router(self, window):
        window_key = window.as_pointer()
        token = self.nodes._gesture_observer_token(window_key)
        if token is None:
            return None
        return next((operator for operator in window.modal_operators
                     if isinstance(operator, self.nodes.PG_OT_gesture_router)
                     and operator.window_key == window_key and operator.token == token), None)

    def send(self, window, area, region, kind, value, x, y):
        assert not self.clock.manager.is_interface_locked, "Blender interface is locked"
        router = self._router(window)
        assert router is not None, ("Grade router could not receive input", self.diagnostics(window))
        event = SimpleNamespace(type=kind, value=value, mouse_x=x, mouse_y=y, is_repeat=False)
        if self._invoke_events is not None:
            self._invoke_events[router.window_key] = event
        with bpy.context.temp_override(window=window, area=area, region=region):
            return router.modal(bpy.context, event)

    def diagnostics(self, window):
        return {
            "interface_locked": self.clock.manager.is_interface_locked,
            "observer_token": (None if window is None else
                               self.nodes._gesture_observer_token(window.as_pointer())),
            "modal_operators": [] if window is None else [
                (operator.bl_idname, getattr(operator, "token", None))
                for operator in window.modal_operators if operator is not None
            ],
        }
