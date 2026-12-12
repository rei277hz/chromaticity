"""In-memory event traces for explicitly recorded Grade work."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, current_thread
from time import perf_counter_ns


MAX_EVENTS = 100_000
_active = None
_preparation = ContextVar("grade_timing_preparation", default=(None, None))


class Recording:
    def __init__(self, node_pointer, source, editor_key, environment, *,
                 recording_type="shader_grade_drag", scene_pointer=None, max_events=MAX_EVENTS):
        self.node_pointer = node_pointer
        self.source_id = id(source)
        self.editor_key = editor_key
        self.recording_type = recording_type
        self.scene_pointer = scene_pointer
        self._source = source
        self._environment = environment
        self._start = perf_counter_ns()
        self._max_events = max_events
        self._lock = Lock()
        self._events = []
        self._dropped = 0
        self._preparations = set()
        self._accepted_white = None
        self._waiting_for_draw = None
        self._last_frame_ns = None
        self._compositor_starts = {}
        self._stop = None

    def matches_node(self, pointer):
        return pointer == self.node_pointer

    def matches_source(self, source):
        return source is self._source

    def matches_scene(self, pointer):
        return self.scene_pointer is None or pointer == self.scene_pointer

    def accept_white(self, token, source_xy):
        now = perf_counter_ns()
        with self._lock:
            sequence = self._append("white_drag_accept", now, now, {
                "gesture_token": token, "source_xy": source_xy,
            })
            self._accepted_white = None if sequence is None else (sequence, source_xy)

    def track_request(self, node_pointer, source, signature, preparation_signature, source_xy):
        if not self.matches_node(node_pointer) or not self.matches_source(source):
            return
        now = perf_counter_ns()
        with self._lock:
            if len(self._preparations) < self._max_events:
                self._preparations.add(preparation_signature)
            accepted = self._accepted_white
            self._accepted_white = None
            self._append("grade_request", now, now, {
                "signature": signature, "preparation_signature": preparation_signature,
                "acceptance_sequence": (accepted[0] if accepted is not None and accepted[1] == source_xy
                                        else None),
            })

    def tracks_preparation(self, signature):
        with self._lock:
            return signature in self._preparations

    def emit(self, stage, *, start_ns=None, end_ns=None, **fields):
        end = perf_counter_ns() if end_ns is None else end_ns
        start = end if start_ns is None else start_ns
        if (self.recording_type == "compositor_playback"
                and start_ns is not None and end_ns is not None):
            fields.setdefault("timed_span", True)
        with self._lock:
            self._append(stage, start, end, fields)

    @contextmanager
    def measure(self, stage, **fields):
        if self.recording_type != "compositor_playback":
            yield
            return
        started = perf_counter_ns()
        try:
            yield
        finally:
            self.emit(stage, start_ns=started, end_ns=perf_counter_ns(),
                      timed_span=True, **fields)

    def frame_tick(self, frame, subframe, *, playback, bake_state):
        now = perf_counter_ns()
        with self._lock:
            interval = None if self._last_frame_ns is None else now - self._last_frame_ns
            interval_start = (None if self._last_frame_ns is None
                              else self._last_frame_ns - self._start)
            self._append("playback_frame", now, now, {
                "frame": frame, "subframe": subframe, "playback": playback,
                "frame_interval_ns": interval, "interval_start_ns": interval_start,
                **bake_state,
            })
            self._last_frame_ns = now

    def playback_boundary(self, stage, frame, subframe):
        now = perf_counter_ns()
        with self._lock:
            self._append(stage, now, now, {"frame": frame, "subframe": subframe})

    def compositor_started(self, scene_pointer):
        now = perf_counter_ns()
        with self._lock:
            starts = self._compositor_starts.setdefault(scene_pointer, [])
            ambiguous = bool(starts)
            if ambiguous:
                for sequence, _started in starts:
                    self._events[sequence - 1]["ambiguous"] = True
            sequence = self._append("compositor_evaluation_started", now, now, {
                "ambiguous": ambiguous,
            })
            if sequence is not None:
                starts.append((sequence, now))

    def compositor_finished(self, scene_pointer, outcome):
        now = perf_counter_ns()
        with self._lock:
            starts = self._compositor_starts.get(scene_pointer, [])
            if not starts:
                self._append("compositor_evaluation", now, now, {
                    "outcome": outcome, "ambiguous": True,
                    "pair_status": "unmatched_finish",
                })
                return
            sequence, started = starts.pop(0)
            ambiguous = len(starts) > 0 or self._events[sequence - 1]["ambiguous"]
            self._append("compositor_evaluation", started, now, {
                "outcome": outcome, "ambiguous": ambiguous,
                "pair_status": "overlap" if ambiguous else "paired",
            })
            if not starts:
                self._compositor_starts.pop(scene_pointer, None)

    def _append(self, stage, start, end, fields):
        if self._stop is not None or start < self._start:
            return None
        if len(self._events) >= self._max_events:
            self._dropped += 1
            return None
        sequence = len(self._events) + 1
        self._events.append({"sequence": sequence, "stage": stage,
                             "start_ns": start - self._start, "end_ns": end - self._start,
                             "observer_thread": current_thread().name, **fields})
        return sequence

    def _finish_frame_residuals(self):
        spans = sorted(
            (event["start_ns"], event["end_ns"])
            for event in self._events if event.get("timed_span")
        )
        intervals = []
        for start, end in spans:
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = intervals[-1][0], max(intervals[-1][1], end)
            else:
                intervals.append((start, end))

        interval_index = 0
        for frame in self._events:
            if frame["stage"] != "playback_frame" or frame["interval_start_ns"] is None:
                continue
            left, right = frame["interval_start_ns"], frame["start_ns"]
            busy = 0
            while interval_index < len(intervals) and intervals[interval_index][1] <= left:
                interval_index += 1
            cursor = interval_index
            while cursor < len(intervals) and intervals[cursor][0] < right:
                span_start, span_end = intervals[cursor]
                overlap_start = max(left, span_start)
                overlap_end = min(right, span_end)
                if overlap_end > overlap_start:
                    busy += overlap_end - overlap_start
                cursor += 1
            frame["addon_busy_ns"] = busy
            frame["residual_ns"] = max(0, right - left - busy)

    def publication(self, signature, generation, *, desired_signature, preparation_signature, **fields):
        now = perf_counter_ns()
        with self._lock:
            previous = self._waiting_for_draw
            sequence = self._append("grade_publication", now, now, {
                "signature": signature, "generation": generation,
                "desired_signature": desired_signature, "preparation_signature": preparation_signature,
                "current": signature == desired_signature,
                "superseded_before_draw": None if previous is None else previous[0], **fields,
            })
            self._waiting_for_draw = None if sequence is None else (sequence, signature, generation)

    def viewport_draw(self, *, width, height, shading):
        now = perf_counter_ns()
        with self._lock:
            if self._waiting_for_draw is None:
                return
            sequence, signature, generation = self._waiting_for_draw
            self._append("viewport_draw", now, now, {
                "publication_sequence": sequence, "signature": signature, "generation": generation,
                "width": width, "height": height, "shading": shading,
            })
            self._waiting_for_draw = None

    def stop(self, reason):
        with self._lock:
            stopped = perf_counter_ns()
            for starts in self._compositor_starts.values():
                for sequence, started in starts:
                    self._append("compositor_evaluation", started, stopped, {
                        "outcome": "unfinished", "ambiguous": True,
                        "pair_status": "unmatched_start",
                        "start_event_sequence": sequence,
                    })
            self._compositor_starts.clear()
            self._finish_frame_residuals()
            report = {
                "recording_type": self.recording_type, "environment": self._environment,
                "stop_reason": reason,
                "clock": "monotonic_ns_since_recording_start",
                "duration_ns": stopped - self._start,
                "dropped_events": self._dropped, "events": self._events,
            }
            if self.recording_type == "compositor_playback":
                report["cadence_measure"] = "frame_change_post callback intervals"
                report["residual_measure"] = (
                    "frame interval minus the union of measured add-on spans"
                )
            self._stop = report
            return self._stop


def active():
    return _active


def start(recording):
    global _active
    if _active is not None:
        raise RuntimeError("A timing recording is already active")
    _active = recording


def stop(reason):
    global _active
    recording = _active
    _active = None
    return None if recording is None else recording.stop(reason)


@contextmanager
def measure(stage, *, scene_pointer=None, **fields):
    recording = active()
    if (recording is None or recording.recording_type != "compositor_playback"
            or scene_pointer is not None and not recording.matches_scene(scene_pointer)):
        yield
        return
    with recording.measure(stage, **fields):
        yield


@contextmanager
def observe_bake_route(node_pointer, call_site):
    recording = active()
    if recording is None or recording.recording_type != "compositor_playback":
        yield
        return
    with recording.measure("bake_routes_observe", call_site=call_site,
                           selected_node=recording.matches_node(node_pointer)):
        yield


@contextmanager
def preparation(signature):
    session = active()
    if session is None or not session.tracks_preparation(signature):
        yield
        return
    token = _preparation.set((session, signature))
    try:
        yield
    finally:
        _preparation.reset(token)


def current_preparation():
    return _preparation.get()


def write_report(path, report):
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                prefix=".grade-timing-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
