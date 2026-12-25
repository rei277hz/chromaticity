"""Transient, latest-demand coordination for Grade Gizmo scopes."""

# pg-book: technical-report/en#grade-policy.vectorscope

from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
from itertools import count
import logging
import shutil
import threading
import time

import numpy as np

from ...kernel.prepare import _compression, _saturate, prepare, prepare_update
from ...kernel.settings import D65, Settings, OutputSettings
from ...kernel.output import inspect_output_rgb, output_rgb
from ...kernel.warp6 import apply_state as apply_warp, expose
from ...policy.scheduler import admitted as task_admitted
from ...runtime.publication import PublicationDeferred
from . import analysis, appearance_scope, output_scope, routes, tone_scope, warp_scope
from .capture import capture_loaded_image
from .policy import scope as policy
from .white_target import WhiteTarget


MAX_CAPTURE_BYTES = 512 * 512 * 4 * 4
CACHE_LIMIT = 8
CACHE_BYTES = 64 * 1024 * 1024
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InputAnalysis:
    vectorscope: np.ndarray | None
    tone_histogram: np.ndarray | None
    appearance: appearance_scope.AppearanceScope | None
    white_target: WhiteTarget | None = None
    warp: tuple[np.ndarray, ...] | None = None
    output: output_scope.OutputScope | None = None


@dataclass(frozen=True)
class _PixelAnalysis:
    value: _InputAnalysis
    timings: tuple
    started: int
    finished: int


@dataclass(frozen=True)
class _Payload:
    route: object
    settings: Settings
    source_epoch: int
    final_pixels: bool
    stage: str
    affected_only: bool = False
    output_settings: OutputSettings = OutputSettings()

    @property
    def space(self):
        return self.settings.space

    def evaluate(self, rgba, cache=None, source_identity=None, cancel_event=None):
        return _analyze_pixels(self.settings, rgba, final_pixels=self.final_pixels,
                               affected_only=self.affected_only, output_settings=self.output_settings,
                               muted=bool(self.route.get("muted")), stage=self.stage,
                               cache=cache, source_identity=source_identity,
                               cancel_event=cancel_event)


@dataclass(frozen=True)
class _CaptureTicket:
    key: object
    generation: int
    capture_signature: str
    source_signature: str
    analysis_signature: str
    source_generation: int
    revision: int


@dataclass(frozen=True)
class _ActiveCapture:
    ticket: _CaptureTicket
    payload: _Payload
    job: object
    root: object


@dataclass(frozen=True)
class _ActiveAnalysis:
    ticket: _CaptureTicket
    samples: np.ndarray
    future: object
    source: str
    cancel_event: object
    lookup_timing: tuple | None = None


@dataclass
class _PlaybackCapture:
    """One authorized input snapshot for the lifetime of an open playback binding."""

    signature: str
    domain: tuple
    samples: np.ndarray | None


class _AnalysisCache:
    """Bounded immutable CPU intermediates for one editor's latest sources."""

    def __init__(self, byte_limit=48 * 1024 * 1024):
        self.byte_limit = byte_limit
        self.arrays = OrderedDict()
        self.bytes = 0
        self.prepared = None
        self.source_identity = None

    def use_source(self, identity):
        if self.source_identity != identity:
            self.clear()
            self.source_identity = identity

    def get(self, key):
        value = self.arrays.get(key)
        if value is not None:
            self.arrays.move_to_end(key)
        return value

    def put(self, key, value):
        value = np.asarray(value)
        if value.nbytes > self.byte_limit:
            return value
        value.setflags(write=False)
        previous = self.arrays.pop(key, None)
        if previous is not None:
            self.bytes -= previous.nbytes
        self.arrays[key] = value
        self.bytes += value.nbytes
        while self.bytes > self.byte_limit:
            _old_key, removed = self.arrays.popitem(last=False)
            self.bytes -= removed.nbytes
        return value

    def clear(self):
        self.arrays.clear()
        self.bytes = 0


def _capture_domain(route, space, affected_only=False):
    view = route.get("view", {})
    return (route.get("source_signature"), route.get("scene_key"), route.get("object_key"),
            view.get("viewport"), view.get("view_layer"), view.get("engine"), space,
            bool(affected_only) if route.get("stack") else False)


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError()


def _prepared_grade_rgb(settings, pixels, cache=None, source_identity=None, grade=None,
                        cancel_event=None):
    """Evaluate canonical Grade stages while reusing exact unchanged prefixes."""
    if grade is None:
        grade = (prepare_update(settings, cache.prepared)
                 if cache is not None and cache.prepared is not None
                 else prepare(settings))
    if cache is not None and cache.prepared is None:
        cache.prepared = grade
    if cache is None or source_identity is None or grade.identity_grade:
        return grade.forward_rgb(pixels), grade

    linear_key = ("linear", source_identity, settings.space, settings.linear)
    encoded = cache.get(linear_key)
    if encoded is None:
        _check_cancelled(cancel_event)
        encoded = cache.put(linear_key, grade._encode(pixels[..., :3]))

    warp_key = ("warp", linear_key, settings.warp)
    warped = cache.get(warp_key)
    if warped is None:
        _check_cancelled(cancel_event)
        warped = cache.put(warp_key, apply_warp(encoded, grade.warp))

    appearance_key = ("pre_appearance", warp_key, settings.tone, settings.toning)
    pre_appearance = cache.get(appearance_key)
    if pre_appearance is None:
        _check_cancelled(cancel_event)
        pre_appearance = grade.tone.apply(warped)
        pre_appearance = grade._black(pre_appearance)
        pre_appearance = grade._toning(pre_appearance)
        pre_appearance = cache.put(appearance_key, pre_appearance)

    output_key = ("open_rgb", appearance_key, settings.appearance)
    final_rgb = cache.get(output_key)
    if final_rgb is None:
        _check_cancelled(cancel_event)
        chart = _saturate(pre_appearance, grade.appearance, False)
        chart = _compression(chart, grade.appearance)
        chart = expose(chart, grade.warp)
        rgb = grade._decode(chart)
        final_rgb = cache.put(
            output_key, np.concatenate((rgb, pixels[..., 3:]), axis=-1),
        )
    return final_rgb, grade


def _analyze_pixels(settings, rgba, *, stage, final_pixels=False, affected_only=False, muted=False,
                    output_settings=OutputSettings(), cache=None,
                    source_identity=None, cancel_event=None):
    """Apply the prepared Grade and derive only the requested plot stage."""
    _check_cancelled(cancel_event)
    if stage not in {"LINEAR", "TONE", "WARP", "OUTPUT"}:
        raise ValueError("Unknown vectorscope analysis stage")
    started = time.perf_counter_ns()
    grade = (prepare_update(settings, cache.prepared)
             if cache is not None and cache.prepared is not None else prepare(settings))
    if cache is not None:
        cache.prepared = grade
    prepared_finished = time.perf_counter_ns()
    # Nonfinite and fully transparent observations contribute no density.
    normalized_key = None if source_identity is None else ("pixels", source_identity)
    pixels = None if cache is None or normalized_key is None else cache.get(normalized_key)
    if pixels is None:
        pixels = np.asarray(rgba, dtype=np.float64)
        visible = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
        pixels = np.where(visible[..., None], pixels, 0.)
        if cache is not None and normalized_key is not None:
            pixels = cache.put(normalized_key, pixels)
    _check_cancelled(cancel_event)
    affected = None
    if final_pixels:
        # A Stack capture already carries its own inspection selector.
        # Unaffected black pixels have undefined xy and drop out naturally.
        final_rgb = pixels
        if affected_only and muted:
            affected = np.zeros(pixels.shape[:2], dtype=bool)
    else:
        opened, _ = _prepared_grade_rgb(
            settings, pixels, cache, source_identity, grade, cancel_event,
        )
        _check_cancelled(cancel_event)
        if stage == "OUTPUT" and affected_only:
            opened, limited, affected = inspect_output_rgb(opened, output_settings)
            final_rgb = limited if output_settings.limit_to_gamut else opened
        else:
            final_rgb = output_rgb(opened, output_settings)
    _check_cancelled(cancel_event)
    if stage in {"TONE", "WARP"}:
        final_appearance = grade.appearance_from_rgb(final_rgb)
    transform_finished = time.perf_counter_ns()
    _check_cancelled(cancel_event)
    trace = None
    white_target = None
    histogram = None
    distribution = None
    warp = None
    output = None
    timings = [("grade_prepare", started, prepared_finished),
               ("grade_transform", prepared_finished, transform_finished)]
    reduction_started = transform_finished
    if stage == "LINEAR":
        reduction = "result_vectorscope"
        if final_pixels:
            trace = analysis.analyze(final_rgb, np.eye(3), settings.space)
        else:
            trace, white_target = analysis.analyze_with_white_target(
                final_rgb, np.eye(3), settings.space, sources=pixels,
            )
    elif stage == "TONE":
        shared_features = appearance_scope.features(final_appearance)
        histogram = tone_scope.histogram(
            final_appearance, settings.tone, shared=shared_features,
        )
        reduction_started = time.perf_counter_ns()
        timings.append(("tone_histogram", transform_finished, reduction_started))
        _check_cancelled(cancel_event)
        reduction = "appearance_distribution"
        distribution = appearance_scope.analyze(
            final_appearance, tone_scope.peak_j(settings.tone), shared=shared_features,
        )
    elif stage == "WARP":
        reduction = "warp_density"
        warp = warp_scope.analyze(final_rgb[..., :3], final_appearance,
                                  settings.space)
    else:
        reduction = "output_chromaticity"
        output = output_scope.analyze(final_rgb, settings.space, affected)
    finished = time.perf_counter_ns()
    timings.append((reduction, reduction_started, finished))
    return _PixelAnalysis(
        _InputAnalysis(trace, histogram, distribution, white_target, warp, output),
        tuple(timings),
        started, finished,
    )


@dataclass(frozen=True)
class _AppearanceKey:
    editor: object


def _editor_key(key):
    return key.editor if isinstance(key, _AppearanceKey) else key


@dataclass(frozen=True)
class _Editor:
    binding: tuple
    frame: tuple
    stage: str
    dragging: bool = False


@dataclass(frozen=True)
class DisplayState:
    rgba: np.ndarray | None
    status: str
    error: str | None
    tone_histogram: np.ndarray | None = None
    appearance: appearance_scope.AppearanceScope | None = None
    appearance_status: str | None = None
    appearance_error: str | None = None
    warp: tuple[np.ndarray, ...] | None = None
    output: output_scope.OutputScope | None = None

    @property
    def brightness(self):
        return None if self.rgba is None else self.rgba[..., 3]


@dataclass(frozen=True)
class WhiteDragReceipt:
    editor: object
    binding: tuple
    frame: tuple
    capture_signature: str
    source_generation: int
    source_epoch: int
    grade_witness: str


@dataclass(frozen=True)
class _ScopeWatch:
    images: frozenset
    mesh_witnesses: object
    input_tree_pointers: frozenset
    owner_pointer: object
    owner_tree_pointer: object
    input_graph_covered: bool
    coverage_invariant: bool
    owner_kind: str
    has_render_layers: bool
    target_grade_pointer: int | None = None
    target_kernel_pointer: int | None = None
    superseded_output_pointers: frozenset = frozenset()

    @property
    def output_only_pointers(self):
        current = frozenset(
            pointer for pointer in (self.target_grade_pointer,
                                    self.target_kernel_pointer)
            if pointer is not None
        )
        return current | self.superseded_output_pointers


class ScopeRuntime:
    """Capture source pixels and derive Grade plots outside the draw callback."""

    def __init__(self, snapshot_scope, working_space, *, grade_settings, create_job,
                 gate=None, upstream_ready=None, clock=time.monotonic,
                 scheduler=None, consistency_keys=None, resource_ready=None,
                 analysis_executor=None, output_settings=None):
        self.snapshot_scope = snapshot_scope
        self.create_job = create_job
        self.grade_settings = grade_settings
        self.output_settings = output_settings or (lambda node: OutputSettings())
        self.working_space = working_space
        self.gate = gate
        self.upstream_ready = upstream_ready
        self.clock = clock
        # The application scheduler owns ordering when supplied. The scalar
        # scope policy below still owns generation and publication decisions.
        self.coordinator = scheduler
        self.consistency_keys = consistency_keys
        self.resource_ready = resource_ready
        self.scope_states = {}
        self.scheduler = policy.SchedulerState()
        self.demands = {}
        self.queue = deque()
        self.queued = {}
        self._plot_prerequisites = {}
        self._plot_grades = {}
        self._paused_capture = None
        self.on_display = None
        self.queue_tokens = count(1)
        self.payloads = {}
        self._input_analyses = {}
        self.displays = {}
        self.playing_scenes = set()
        self._playback_offer = None
        self.playback_inputs = {}
        self.last_captures = {}
        self.samples = OrderedDict()
        self.sample_bytes = 0
        self.analysis_caches = {}
        self.active = None
        self.analysis_active = None
        self.analysis_executor = (ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vectorscope-analysis",
        ) if analysis_executor is None else analysis_executor)
        self._shutting_down = False
        self.editors = {}
        self.revisions = {}
        self.source_epochs = {}
        self.epoch = count(1)
        self.dependencies = {}
        self.watches = {}
        self._observations = threading.Lock()
        self._main_thread = threading.main_thread()
        self.timing = None

    def _record_timing(self, stage, started, finished, ticket, metadata=None):
        callback = self.timing
        if callback is None or started is None:
            return
        try:
            payload = self.payloads.get(ticket.key)
            details = {"clock": "host", "operation": "vectorscope_capture",
                       "capture_generation": ticket.generation}
            if payload is not None:
                details["owner_kind"] = payload.route["owner_kind"]
            details.update(metadata or {})
            callback(stage, started, finished, ticket, details)
        except Exception:
            # Diagnostics must never make a scope unavailable.
            pass

    def _clock(self):
        return time.perf_counter_ns() if self.timing is not None else None

    def _revision(self, key):
        with self._observations:
            return self.revisions.get(key, 0)

    @staticmethod
    def _key(node_editor_key):
        if isinstance(node_editor_key, list):
            return tuple(node_editor_key)
        return node_editor_key

    @staticmethod
    def _digest(value):
        return hashlib.sha256(repr(value).encode("utf8")).hexdigest()

    @staticmethod
    def _selection(node):
        return (int(node.id_data.as_pointer()), int(node.as_pointer()))

    @staticmethod
    def _target(node):
        grade = getattr(node, "pg_grade", None)
        return int(node.as_pointer()), None if grade is None else int(grade.as_pointer())

    def _scope_state(self, key):
        return self.scope_states.get(key, policy.ScopeState())

    def _dispatch(self, key, event, *, samples=None, trace=None, capture=None, timings=()):
        previous = self._scope_state(key)
        transition = policy.step(policy.State(previous, self.scheduler), event)
        self.scope_states[key] = transition.state.scope
        self.scheduler = transition.state.scheduler
        effects = transition.effects
        if event.kind in {"request", "derived_request"}:
            scope = transition.state.scope
            if scope.desired_generation is None:
                self.demands.pop(key, None)
            else:
                self.demands[key] = _CaptureTicket(
                    key, scope.desired_generation, scope.capture_signature,
                    scope.source_signature, scope.analysis_signature,
                    scope.source_generation, scope.revision,
                )
        elif event.kind in {"release", "unavailable", "reset", "playback_end"}:
            scope = transition.state.scope
            if scope.desired_generation is None:
                self.demands.pop(key, None)
        if timings:
            ticket = self.demands[key]
            now = self._clock()
            self._record_timing("request", now, now, ticket)
            for stage, started, finished in timings:
                self._record_timing(stage, started, finished, ticket)
        queued_before = self.queued.get(key)
        self._apply(key, effects, event, samples=samples, trace=trace, capture=capture)
        queued_after = self.queued.get(key)
        replaced_capture = (
            effects.enqueue and queued_before is not None and queued_after is not None
            and queued_before[1].capture_signature != queued_after[1].capture_signature
        )
        self._sync_coordinator(
            key, wake=effects.enqueue or previous.waiting and not transition.state.scope.waiting,
            renew=replaced_capture,
        )
        if self.on_display is not None and (
                effects.publish or effects.clear or previous.failure_error
                != transition.state.scope.failure_error):
            self.on_display((_editor_key(key),))
        return effects

    def _apply(self, key, effects, event, *, samples=None, trace=None, capture=None):
        if effects.release_playback:
            self._release_playback_demand(key, error=self._scope_state(key).failure_error)
        if effects.clear:
            self.displays.pop(key, None)
            self._input_analyses.pop(key, None)
        if effects.remove_queue:
            self._remove_queued(key, event.ticket_generation)
        if effects.retain_samples and capture is not None:
            self._remember_samples(capture.capture_signature, samples)
            frozen = self.playback_inputs.get(key)
            if frozen is not None and frozen.signature == capture.capture_signature:
                frozen.samples = samples
            else:
                payload = self.payloads.get(key)
                demand = self.demands.get(key)
                if payload is not None and demand is not None and (
                        demand.capture_signature == capture.capture_signature):
                    self.last_captures[key] = (
                        capture.capture_signature,
                        _capture_domain(payload.route, payload.space, payload.affected_only),
                    )
        if effects.enqueue:
            ticket = self.demands.get(key)
            if ticket is not None:
                self._enqueue(ticket)
        if effects.publish:
            started = self._clock()
            if isinstance(trace, _InputAnalysis):
                receipt = capture or self.demands.get(key)
                if receipt is None:
                    raise RuntimeError("Input analysis publication has no capture receipt")
                self._input_analyses[key] = (receipt, trace)
                trace = trace.vectorscope
            else:
                self._input_analyses.pop(key, None)
            if trace is None:
                self.displays.pop(key, None)
            else:
                self.displays[key] = trace
            if started is not None:
                demand = capture or self.demands.get(key)
                readout = policy.status(self._scope_state(key), self._revision(key), True)
                if demand is not None:
                    self._record_timing("publish", started, self._clock(), demand, {
                        "current": readout.status == "current",
                        "capture_generation": (
                            demand.generation if capture is None else capture.generation
                        ),
                    })
        if effects.start:
            queued = self.queued.get(key)
            if queued is not None and queued[1].generation == event.ticket_generation:
                self._start(queued[1])
        if effects.cancel and self.active is not None:
            ticket, job = self.active.ticket, self.active.job
            if ticket.key == key and ticket.generation == self._scope_state(key).active_generation:
                if self.coordinator is None:
                    job.cancel()
                else:
                    self._pause_scheduled(key)
        analysis = self.analysis_active
        if (effects.cancel and analysis is not None and analysis.ticket.key == key
                and analysis.ticket.generation == self._scope_state(key).active_generation):
            analysis.cancel_event.set()
            analysis.future.cancel()

    def _enqueue(self, ticket):
        queued = self.queued.get(ticket.key)
        if queued is None:
            token = next(self.queue_tokens)
            self.queue.append((ticket.key, token))
        else:
            token, _previous = queued
        self.queued[ticket.key] = (token, ticket)

    @staticmethod
    def _task_key(key):
        return ("vectorscope_capture", key)

    def focus(self, key):
        if self.coordinator is not None:
            self.coordinator.focus(key)

    def _sync_coordinator(self, key, *, wake=False, renew=False, playback_active=None,
                          playback_capture=False):
        if self.coordinator is None:
            return policy.SchedulerDecision()
        key = self._key(key)
        task_key = self._task_key(key)
        task_present = self.coordinator.has(task_key)
        needs_gpu = self._capture_needs_gpu(key)
        prerequisites = self._plot_prerequisites.get(key, ()) if needs_gpu else ()
        configured = (
            task_present
            and tuple(self.coordinator.resources(task_key)) == (("gpu",) if needs_gpu else ())
            and tuple(self.coordinator.prerequisites(task_key)) == tuple(prerequisites)
        )
        scope = self._scope_state(key)
        worker = self.active if self.active is not None else self.analysis_active
        worker_key = None if worker is None else worker.ticket.key
        worker_generation = None if worker is None else worker.ticket.generation
        editor = self.editors.get(key)
        ticket = self.demands.get(key)
        cached = ticket is not None and self._cached_samples(ticket.capture_signature) is not None
        decision = policy.scheduler_decision(scope, policy.SchedulerEvent(
            "playback_capture" if playback_capture else "reconcile",
            task_present=task_present,
            task_configured=configured,
            renew=renew,
            wake=wake,
            phase_admitted=task_admitted("plot", self.coordinator.phase),
            cached_samples=cached,
            dragging=editor is not None and editor.dragging,
            gpu_required=needs_gpu,
            gpu_reserved="gpu" in self.coordinator.resources(task_key),
            worker_generation=worker_generation,
            ticket_generation=None if ticket is None else ticket.generation,
            worker_matches=worker_key == key,
            playback_active=playback_active,
            playback_requested=playback_capture,
        ))
        if decision.withdraw_task:
            self.coordinator.withdraw(task_key)
        if decision.register_task:
            self._submit_scheduler_task(key)
        if decision.wake_task:
            self.coordinator.wake(task_key)
        if decision.prioritize_plot is not None:
            self.coordinator.prioritize_plot(task_key, decision.prioritize_plot)
        if decision.set_playback_scope is not None and self.coordinator.has(task_key):
            self.coordinator.mark_playback_scope(task_key, decision.set_playback_scope)
        if decision.dispatch_playback_capture:
            # Only this synchronously dispatched ticket may open a capture
            # after the scene entered playback. The scheduler checks readiness.
            self._playback_offer = ticket
            try:
                self.coordinator.dispatch_playback_capture(task_key)
            finally:
                self._playback_offer = None
        return decision

    def _submit_scheduler_task(self, key):
        if self.coordinator is None:
            return
        task_key = self._task_key(key)
        editor_key = _editor_key(key)
        needs_gpu = self._capture_needs_gpu(key)
        prerequisites = self._plot_prerequisites.get(key, ()) if needs_gpu else ()
        self.coordinator.submit(
            task_key,
            "plot",
            lambda: self._advance_scheduled_with_resource(key),
            on_pause=lambda key=key: self._pause_scheduled(key),
            on_error=lambda error, key=key: self._scheduled_error(key, error),
            pause_group="capture",
            ready=lambda key=key: self._task_ready(key),
            editor=editor_key,
            prerequisites=prerequisites,
            resources=("gpu",) if needs_gpu else (),
            playback_capture=needs_gpu,
            playback_scope=key in self.playback_inputs,
            playback_scope_active=lambda: (key in self.playback_inputs
                                           and self.analysis_active is not None
                                           and self.analysis_active.ticket.key == key),
        )

    def _capture_needs_gpu(self, key):
        analysis_active = self.analysis_active
        if analysis_active is not None and analysis_active.ticket.key == key:
            return False
        ticket = self.demands.get(key)
        return (ticket is not None
                and self._cached_samples(ticket.capture_signature) is None)

    def _advance_scheduled_with_resource(self, key):
        if (self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            return self._advance_scheduled(key)
        needs_gpu = self.active is not None or self._capture_needs_gpu(key)
        # A new source can replace queued work during CPU analysis, and
        # cached samples may be evicted before the scheduler gives us a turn.
        if needs_gpu and "gpu" not in self.coordinator.resources(self._task_key(key)):
            self._sync_coordinator(key, renew=True)
            return 1 / 60
        if (needs_gpu and self.resource_ready is not None
                and not self.resource_ready()):
            return 1 / 60
        return self._advance_scheduled(key)

    def _task_ready(self, key):
        if self._paused_capture is not None:
            return False
        task_key = self._task_key(key)
        worker = self.active if self.active is not None else self.analysis_active
        worker_generation = None if worker is None else worker.ticket.generation
        worker_matches = worker is not None and worker.ticket.key == key
        needs_gpu = self._capture_needs_gpu(key)
        ticket = self.demands.get(key)
        capture_ready = (
            ticket is not None and (
                worker_matches or not needs_gpu or self.upstream_ready is None
                or self.upstream_ready(self._plot_grades.get(key, ()))
            )
        )
        return policy.scheduler_decision(self._scope_state(key), policy.SchedulerEvent(
            "ready",
            phase_admitted=task_admitted("plot", self.coordinator.phase),
            gpu_required=needs_gpu,
            gpu_reserved="gpu" in self.coordinator.resources(task_key),
            capture_ready=capture_ready,
            worker_generation=worker_generation,
            ticket_generation=(worker_generation if worker_matches else
                               None if ticket is None else ticket.generation),
            worker_matches=worker_matches,
            worker_is_analysis=self.analysis_active is not None,
        )).ready

    def _pause_scheduled(self, key):
        active = self.active
        if (active is not None and active.ticket.key == key
                and self._paused_capture is None):
            task_key = self._task_key(key)
            decision = policy.scheduler_decision(
                self._scope_state(key), policy.SchedulerEvent(
                    "pause_capture", ticket_generation=active.ticket.generation,
                    worker_generation=active.ticket.generation,
                    worker_matches=True,
                    gpu_reserved="gpu" in self.coordinator.resources(task_key),
                ),
            )
            if not decision.cancel_capture:
                return
            self._paused_capture = active.ticket
            active.job.cancel()
            if (decision.register_retirement and not self._shutting_down
                    and self.coordinator.phase != "closed"):
                self.coordinator.submit(
                    self._retirement_task_key(), "lifecycle", self._retire_paused_capture,
                    pause_group="capture", resources=("gpu",),
                )

    def _retirement_task_key(self):
        return ("vectorscope_retirement", id(self))

    def _scheduled_error(self, key, error):
        if key in self.queued:
            self._unavailable(key, error, self._revision(key))

    def _retire_paused_capture(self):
        if self.active is None:
            return None
        ticket, job, root = (
            self.active.ticket, self.active.job, self.active.root,
        )
        if self._paused_capture != ticket:
            return None
        if not self._worker_poll_authorized(ticket):
            return 1 / 60
        try:
            if not job.retired():
                return 1 / 60
        except Exception as error:
            self._scheduled_error(ticket.key, error)
            raise
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        self.active = None
        self._paused_capture = None
        frozen = self.playback_inputs.get(ticket.key)
        self._dispatch_ticket(
            ticket, "deferred", resume=True, playback_active=frozen is not None,
            cache_available=frozen is not None and frozen.samples is not None,
        )
        return None

    def _advance_scheduled(self, key):
        """Advance one capture phase for the coordinator's task slot."""
        queued = self.queued.get(key)
        active = self.active
        analysis_active = self.analysis_active
        if active is None and analysis_active is None and queued is None:
            return None
        if self._paused_capture is not None:
            return 1 / 60
        if analysis_active is not None:
            if analysis_active.ticket.key != key:
                return 1 / 60
            if not self._worker_poll_authorized(analysis_active.ticket):
                return 1 / 60
            self._poll_analysis_once()
            return (1 / 60 if self.analysis_active is not None or key in self.queued
                    else None)
        if active is not None and active.ticket.key != key:
            return 1 / 60
        if active is None:
            ticket = queued[1]
            self._schedule_ticket(ticket)
        else:
            if not self._worker_poll_authorized(active.ticket):
                return 1 / 60
            self._poll_active_once()
        return (1 / 60 if self.active is not None or self.analysis_active is not None
                or key in self.queued else None)

    def _worker_poll_authorized(self, ticket):
        worker = self.active if self.active is not None else self.analysis_active
        worker_matches = worker is not None and worker.ticket.key == ticket.key
        worker_generation = None if worker is None else worker.ticket.generation
        decision = policy.scheduler_decision(self._scope_state(ticket.key), policy.SchedulerEvent(
            "poll", ticket_generation=ticket.generation,
            worker_generation=worker_generation, worker_matches=worker_matches,
        ))
        return decision.poll_worker

    def _remove_queued(self, key, generation=None):
        queued = self.queued.get(key)
        if queued is None:
            return
        token, ticket = queued
        if generation is not None and ticket.generation != generation:
            return
        del self.queued[key]
        self.queue.remove((key, token))
        return queued

    def _dispatch_ticket(self, ticket, kind, *, samples=None, trace=None, **values):
        if kind == "capture_result":
            frozen = self.playback_inputs.get(ticket.key)
            values["playback_active"] = frozen is not None
            values["cache_available"] = frozen is not None and frozen.samples is not None
        return self._dispatch(
            ticket.key,
            policy.Event(kind, ticket_generation=ticket.generation, **values),
            samples=samples,
            trace=trace,
            capture=ticket,
        )

    def _schedule_ticket(self, ticket):
        editor = self.editors.get(ticket.key)
        frozen = self.playback_inputs.get(ticket.key)
        offer = self._playback_offer
        return self._dispatch(ticket.key, policy.Event(
            "schedule", ticket_generation=ticket.generation,
            playback_active=editor is not None and editor.frame[0] in self.playing_scenes,
            offered_generation=offer.generation if offer is not None and offer.key == ticket.key else None,
            capture_signature=None if frozen is None else frozen.signature,
            cache_available=frozen is not None and frozen.samples is not None,
        ))

    def _schedule_next(self):
        if self.coordinator is not None:
            return
        if self.active is not None or self.scheduler.busy:
            return
        for key, token in tuple(self.queue):
            queued = self.queued.get(key)
            if queued is None or queued[0] != token:
                continue
            ticket = queued[1]
            effects = self._schedule_ticket(ticket)
            if effects.start:
                return

    def _remember_samples(self, signature, rgba):
        rgba.setflags(write=False)
        previous = self.samples.pop(signature, None)
        if previous is not None:
            self.sample_bytes -= previous.nbytes
        self.samples[signature] = rgba
        self.sample_bytes += rgba.nbytes
        while (len(self.samples) > CACHE_LIMIT or self.sample_bytes > CACHE_BYTES):
            evicted, removed = self.samples.popitem(last=False)
            self.sample_bytes -= removed.nbytes
            # A cached task has neither capture prerequisites nor a GPU
            # reservation. It cannot reach its advance callback to repair them.
            if self.coordinator is not None:
                for key, (_token, ticket) in tuple(self.queued.items()):
                    if ticket.capture_signature == evicted:
                        self._sync_coordinator(key)

    def _cached_samples(self, signature):
        samples = self.samples.get(signature)
        if samples is not None:
            self.samples.move_to_end(signature)
        else:
            for frozen in self.playback_inputs.values():
                if frozen.signature == signature and frozen.samples is not None:
                    return frozen.samples
        return samples

    @staticmethod
    def _validated_samples(rgba):
        import numpy as np

        values = np.asarray(rgba, dtype=np.float32)
        if (values.ndim != 3 or values.shape[-1] != 4
                or values.size * values.dtype.itemsize > MAX_CAPTURE_BYTES
                or min(values.shape[:2]) < 1):
            raise ValueError("Vectorscope capture returned invalid or oversized RGBA pixels")
        return np.ascontiguousarray(values)

    @staticmethod
    def _mesh_witness(mesh):
        try:
            return routes.vectorscope_mesh_witness(mesh)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return None

    def _admit_playback(self, key, *, can_offer):
        editor = self.editors.get(key)
        if editor is None or editor.frame[0] not in self.playing_scenes:
            return
        ticket = self.demands.get(key)
        payload = self.payloads.get(key)
        domain = (None if payload is None else
                  _capture_domain(payload.route, payload.space, payload.affected_only))
        previous = self.last_captures.get(key)
        worker = self.analysis_active if self.active is None else self.active
        owner = (worker is not None and worker.ticket.key == key
                 and worker.ticket != self._paused_capture)
        samples = None if ticket is None else self._cached_samples(ticket.capture_signature)
        previous_samples = None if previous is None else self._cached_samples(previous[0])
        decision = policy.playback_admission(
            self._scope_state(key),
            cached=samples is not None,
            worker_generation=worker.ticket.generation if owner else None,
            previous_signature=previous[0] if previous_samples is not None else None,
            domain_matches=previous is not None and previous[1] == domain,
            can_offer=(can_offer and self.coordinator is not None and worker is None
                       and threading.current_thread() is self._main_thread),
        )
        if decision.offer_capture:
            self._sync_coordinator(key, playback_capture=True)
            # The synchronous turn may have produced pixels, started a
            # helper, failed readiness or left the task queued.
            return self._admit_playback(key, can_offer=False)
        if decision.release:
            self._release_playback_demand(key, error=decision.error)
        if decision.pin_signature is not None:
            if decision.pin_signature != ticket.capture_signature:
                samples = previous_samples
            elif samples is None and worker is self.analysis_active and owner:
                samples = worker.samples
            self.playback_inputs[key] = _PlaybackCapture(decision.pin_signature, domain, samples)
            self._sync_coordinator(key, playback_active=True)

    def _release_playback_demand(self, key, *, stopped=False, error=None):
        self.playback_inputs.pop(key, None)
        event = policy.Event("playback_end" if stopped else "release")
        appearance = _AppearanceKey(key)
        try:
            if error is None:
                self._dispatch(key, event)
            else:
                self._unavailable(key, error)
        finally:
            if error is None:
                self._dispatch(appearance, event)
            else:
                self._unavailable(appearance, error)
        self._sync_coordinator(key, playback_active=False)

    def _playback_boundary(self, scene_pointer, begin):
        active = policy.playback_boundary(
            scene_pointer in self.playing_scenes, begin, self._shutting_down,
        )
        if active is None:
            return ()
        if active:
            self.playing_scenes.add(scene_pointer)
        else:
            self.playing_scenes.remove(scene_pointer)
        keys = tuple(key for key, editor in self.editors.items()
                     if editor.frame[0] == scene_pointer)
        for key in keys:
            try:
                if active:
                    self._admit_playback(key, can_offer=True)
                else:
                    self.last_captures.pop(key, None)
                    self.source_epochs[key] = next(self.epoch)
                    self._mark_source_changed(key)
                    self._release_playback_demand(key, stopped=True)
            except Exception as error:
                # A host callback for one editor cannot abandon the scene
                # transition or leave another editor with an expired pin.
                decision = policy.playback_admission(self._scope_state(key), error=str(error))
                if decision.release:
                    try:
                        self._release_playback_demand(key, error=decision.error)
                    except Exception:
                        _LOG.exception("Could not report Gizmo playback failure")
        return keys

    def playback_begin(self, scene_pointer):
        return self._playback_boundary(scene_pointer, True)

    def playback_end(self, scene_pointer):
        return self._playback_boundary(scene_pointer, False)

    def has_editor(self, key):
        """Return whether the host still owns an observed editor binding."""
        key = self._key(key)
        with self._observations:
            return key in self.editors

    def observe_editor(self, key, context, node, viewport=None, *, frame, stage,
                       dragging, viewport_for=None, affected_only=False):
        """Reconcile one editor's input and appearance demands on the host timer."""
        if self._shutting_down or (self.coordinator is not None
                                  and not task_admitted("plot", self.coordinator.phase)):
            return None
        key = self._key(key)
        editor = _Editor(self._target(node), frame, stage, bool(dragging))
        with self._observations:
            previous = self.editors.get(key)
        if previous is not None and (previous.binding != editor.binding
                                     or previous.frame[0] != frame[0]):
            self.release(key)
        with self._observations:
            self.editors[key] = editor
        appearance = _AppearanceKey(key)
        appearance_enabled = stage == "TONE"
        input_revision = self._revision(key)
        appearance_revision = self._revision(appearance)
        try:
            if viewport_for is not None:
                viewport = viewport_for()
        except Exception as error:
            self._unavailable(key, error, input_revision)
            if appearance_enabled:
                self._unavailable(appearance, error, appearance_revision)
            return self.display_state(key, node, frame=frame, stage=stage)
        source = self._observe(key, context, node, viewport, affected_only)

        if not appearance_enabled:
            appearance_state = self._scope_state(appearance)
            if appearance_state.desired_generation is not None:
                self._release(appearance)
        elif source is not None:
            try:
                self._observe_appearance(key)
            except Exception as error:
                self._unavailable(appearance, error, appearance_revision)
        else:
            input_state = self._scope_state(key)
            if input_state.failure_error is not None:
                self._unavailable(appearance, input_state.failure_error, appearance_revision)
        self._sync_coordinator(key)
        return self.display_state(key, node, frame=frame, stage=stage)

    def _observe_appearance(self, editor):
        key = _AppearanceKey(editor)
        input_demand = self.demands.get(editor)
        if input_demand is None:
            return
        revision = self._revision(key)
        # Both Tone plots come from one analysis. Its completed distribution
        # remains usable even after the raw input pixels have been evicted.
        cached = self._cached_input_analysis(input_demand)
        effects = self._dispatch(key, policy.Event(
            "derived_request", capture_signature=input_demand.capture_signature,
            source_signature=input_demand.capture_signature,
            analysis_signature=input_demand.analysis_signature,
            source_generation=input_demand.source_generation,
            analysis_generation=input_demand.generation,
            ready=cached is not None, revision=revision,
        ))
        if effects.evaluate_derived and cached is not None:
            self._publish_appearance(input_demand, cached)

    def _cached_input_analysis(self, ticket):
        """Return a complete input result only for its exact source receipt."""
        cached = self._input_analyses.get(ticket.key)
        if cached is None:
            return None
        receipt, result = cached
        if (receipt.capture_signature != ticket.capture_signature
                or receipt.source_generation != ticket.source_generation
                or receipt.analysis_signature != ticket.analysis_signature):
            return None
        return result

    def _publish_appearance(self, input_ticket, analysis_result):
        editor = input_ticket.key
        current = self.demands.get(editor)
        key = _AppearanceKey(editor)
        appearance_ticket = self.demands.get(key)
        if (analysis_result.appearance is None or current is None
                or current.capture_signature != input_ticket.capture_signature
                or current.source_signature != input_ticket.source_signature
                or current.source_generation != input_ticket.source_generation
                or current.generation < input_ticket.generation
                or appearance_ticket is None
                or appearance_ticket.capture_signature != input_ticket.capture_signature
                or appearance_ticket.source_generation != input_ticket.source_generation):
            return
        # A revision can advance while an identical analysis is running.
        # Use the same generation the input publication satisfied.
        if current.analysis_signature == input_ticket.analysis_signature:
            input_ticket = current
        self._dispatch(key, policy.Event(
            "derived_result", ticket_generation=appearance_ticket.generation,
            capture_signature=appearance_ticket.capture_signature,
            source_signature=appearance_ticket.source_signature,
            analysis_signature=input_ticket.analysis_signature,
            source_generation=input_ticket.source_generation,
            analysis_generation=input_ticket.generation,
            revision=appearance_ticket.revision, success=True,
        ), trace=analysis_result.appearance)

    def _observe(self, key, context, node, viewport, affected_only):
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope observation must run on Blender's main thread")
        revision = self._revision(key)
        frame = self.editors[key].frame
        try:
            playing = self.editors[key].frame[0] in self.playing_scenes
            frozen = self.playback_inputs.get(key)
            if playing and frozen is None:
                return None
            route_started = self._clock()
            dependencies = []
            upstream = []
            watch = {}
            route_options = {"dependencies": dependencies,
                             "upstream_grades": upstream, "watch": watch}
            route = routes.describe_vectorscope(
                node, context, viewport,
                inspect_output=bool(self.editors[key].stage == "OUTPUT"
                                    and affected_only),
                **route_options,
            )
            route_finished = self._clock()
            settings = self.grade_settings(
                node, frame=frame, context=context,
                inspect_output=bool(self.editors[key].stage == "OUTPUT"
                                    and affected_only
                                    and not getattr(node, "mute", False)),
            )
            if not isinstance(settings, Settings):
                raise TypeError("Vectorscope Grade callback must return complete Settings")
            output_settings = self.output_settings(node)
            settings_finished = self._clock()
            space = settings.space
            selection = self._selection(node), self._target(node)
            if frozen is not None and policy.playback_domain(
                    _capture_domain(route, space, affected_only) == frozen.domain).release:
                self._release_playback_demand(key)
                return None
            pointers = frozenset(
                int(item.as_pointer()) for item in dependencies
                if getattr(item, "as_pointer", None) is not None
            )
            with self._observations:
                self.dependencies[key] = pointers
                previous_watch = self.watches.get(key)
                epoch = self.source_epochs.get(key)
                if epoch is None:
                    epoch = next(self.epoch)
                    self.source_epochs[key] = epoch
            mesh_witnesses = {}
            needs_mesh_witnesses = (route["owner_kind"] in {"material", "world"}
                                    or route["owner_kind"] == "compositor"
                                    and route.get("has_render_layers", False))
            if needs_mesh_witnesses:
                previous_meshes = ({} if previous_watch is None
                                   else previous_watch.mesh_witnesses)
                for dependency in dependencies:
                    kind = str(getattr(getattr(dependency, "bl_rna", None),
                                       "identifier", type(dependency).__name__))
                    if kind != "Mesh":
                        continue
                    pointer = int(dependency.as_pointer())
                    if pointer in previous_meshes:
                        mesh_witnesses[pointer] = previous_meshes[pointer]
                    else:
                        mesh_witnesses[pointer] = self._mesh_witness(dependency)
            input_dependencies = frozenset(watch.get("input_dependency_pointers", ()))
            superseded_outputs = frozenset() if previous_watch is None else frozenset(
                pointer for pointer in previous_watch.output_only_pointers
                if pointer in pointers and pointer not in input_dependencies
            )
            scope_watch = _ScopeWatch(
                frozenset(pointer for pointer, kind in (
                    (int(item.as_pointer()), str(getattr(
                        getattr(item, "bl_rna", None), "identifier", type(item).__name__)))
                    for item in dependencies
                    if getattr(item, "as_pointer", None) is not None
                ) if kind == "Image"),
                mesh_witnesses,
                frozenset(watch.get("input_tree_pointers", ())),
                watch.get("owner_pointer"), watch.get("owner_tree_pointer"),
                bool(watch.get("input_graph_covered", False)),
                bool(watch.get("coverage_invariant", False)),
                route["owner_kind"], bool(route.get("has_render_layers", False)),
                watch.get("target_grade_pointer"),
                watch.get("target_kernel_pointer"),
                superseded_outputs,
            )
            with self._observations:
                self.watches[key] = scope_watch
            source_signature = self._digest((selection, route["source_signature"]))
            capture_identity = (route["capture_signature"], selection, epoch,
                                bool(affected_only) if route.get("stack") else False)
            capture_signature = (frozen.signature if frozen is not None
                                 else self._digest(capture_identity))
            final_pixels = bool(getattr(node, "mute", False) or route.get("capture_output"))
            stage = self.editors[key].stage
            analysis_signature = self._analysis_signature(
                capture_signature, settings, stage=stage, final_pixels=final_pixels,
                affected_only=affected_only, output_settings=output_settings,
            )
            signature_finished = self._clock()
            previous = self.demands.get(key)
            changed = (previous is None or previous.capture_signature != capture_signature
                       or previous.analysis_signature != analysis_signature
                       or previous.source_signature != source_signature
                       or previous.revision != revision)
            grades = tuple(upstream)
            samples = self._cached_samples(capture_signature)
            cached_analysis = None
            if previous is not None and previous.source_signature == source_signature:
                # A drag may return to the published settings while a newer
                # request is still queued or running.
                wanted = (replace(previous, capture_signature=capture_signature,
                                  analysis_signature=analysis_signature)
                          if changed else previous)
                cached_analysis = self._cached_input_analysis(wanted)
            lookup_finished = self._clock()
            ready = (self.coordinator is not None or cached_analysis is not None
                     or samples is not None
                     or self.upstream_ready is None or self.upstream_ready(grades))
            if changed:
                payload = _Payload(route, settings, epoch, final_pixels, stage,
                                   affected_only, output_settings)
                timings = ()
                if route_started is not None:
                    timings = (
                        ("route_signature", route_started, route_finished),
                        ("grade_settings", route_finished, settings_finished),
                        ("analysis_signature", settings_finished, signature_finished),
                        ("cache_lookup", signature_finished, lookup_finished),
                    )
                self.payloads[key] = payload
                self._plot_grades[key] = grades
                if self.consistency_keys is not None:
                    self._plot_prerequisites[key] = tuple(self.consistency_keys(grades))
                self._dispatch(key, policy.Event(
                    "request", capture_signature=capture_signature,
                    source_signature=source_signature, analysis_signature=analysis_signature,
                    cache_available=cached_analysis is not None,
                    ready=ready, revision=revision,
                ), trace=cached_analysis, timings=timings)
                if self.coordinator is None and samples is not None and cached_analysis is None:
                    self._schedule_next()
            elif ready == self._scope_state(key).waiting:
                self._dispatch(key, policy.Event(
                    "request", capture_signature=capture_signature,
                    source_signature=source_signature, analysis_signature=analysis_signature,
                    ready=ready, revision=revision,
                ))
            return route, upstream
        except Exception as error:
            self._unavailable(key, error, revision)

    def _analysis_signature(self, capture_signature, settings, *, stage, output_settings,
                            final_pixels=False, affected_only=False):
        return self._digest((capture_signature, settings, stage, output_settings,
                             final_pixels, affected_only))

    def _white_drag_receipt(self, key, node, frame):
        demand = self.demands.get(key)
        payload = self.payloads.get(key)
        if (frame[0] in self.playing_scenes or demand is None
                or not isinstance(payload, _Payload)
                or getattr(node, "mute", False)
                or getattr(node, "pg_use_bake", False)
                or self._scope_state(key).waiting):
            return None
        with self._observations:
            editor = self.editors.get(key)
            if (editor is None or editor.frame != frame or editor.stage != "LINEAR"
                    or editor.binding != self._target(node)
                    or self.source_epochs.get(key) != payload.source_epoch):
                return None
        settings = self.grade_settings(node, frame=frame)
        witness = self._digest((replace(settings, linear=replace(settings.linear, source_xy=D65)),
                                self.output_settings(node)))
        return WhiteDragReceipt(key, self._target(node), frame, demand.capture_signature,
                                demand.source_generation, payload.source_epoch, witness)

    def begin_white_drag(self, key, node, *, frame):
        key = self._key(key)
        receipt = self._white_drag_receipt(key, node, frame)
        if (receipt is None or policy.status(
                self._scope_state(key), self._revision(key), True,
        ).status != "current"):
            return None
        demand = self.demands.get(key)
        settings = self.grade_settings(node, frame=frame)
        if (demand is None
                or demand.analysis_signature != self._analysis_signature(
                    demand.capture_signature, settings, stage="LINEAR",
                    output_settings=self.output_settings(node),
                )):
            return None
        cached = self._cached_input_analysis(demand)
        if cached is None or cached.white_target is None:
            return None
        return receipt, cached.white_target, settings

    def white_drag_current(self, receipt, node, *, frame, stage):
        return (stage == "LINEAR"
                and self._white_drag_receipt(receipt.editor, node, frame) == receipt)

    def display_state(self, key, node, *, frame, stage):
        """Read display receipts against live context without resolving a route."""
        key = self._key(key)
        appearance = _AppearanceKey(key)
        with self._observations:
            editor = self.editors.get(key)
            revision = self.revisions.get(key, 0)
            appearance_revision = self.revisions.get(appearance, 0)
            source_epoch = self.source_epochs.get(key)
        payload = self.payloads.get(key)
        space_matches = (not isinstance(payload, _Payload)
                         or payload.space == self.working_space())
        epoch_matches = not isinstance(payload, _Payload) or payload.source_epoch == source_epoch
        tone = stage == "TONE"
        cached_analysis = self._input_analyses.get(key)
        # During a tab change the last complete result can belong to another
        # panel. Never pass its histogram or chromaticity plot to Linear.
        value = None if cached_analysis is None else cached_analysis[1]
        if stage == "LINEAR":
            plot = self.displays.get(key)
        elif value is None:
            plot = None
        elif tone:
            plot = value.tone_histogram
        elif stage == "WARP":
            plot = value.warp
        else:
            plot = value.output
        readout = policy.project(
            self._scope_state(key), self._scope_state(appearance),
            editor is not None and editor.binding == self._target(node)
            and editor.stage == stage and editor.frame[0] == frame[0],
            editor is not None and frame == editor.frame and space_matches and epoch_matches,
            tone, plot is not None,
            revision, appearance_revision,
        )
        if frame[0] in self.playing_scenes:
            readout = policy.playback_readout(readout)
        if not readout.visible:
            return None
        plot = plot if readout.input_show_plot else None
        if stage == "WARP":
            return DisplayState(None, readout.input_status, readout.input_error, warp=plot)
        if stage == "OUTPUT":
            return DisplayState(None, readout.input_status, readout.input_error, output=plot)
        if readout.appearance_status == "none":
            return DisplayState(plot, readout.input_status, readout.input_error)
        trace = None
        if readout.appearance_show_plot:
            trace = self.displays.get(appearance)
        return DisplayState(None, readout.input_status, readout.input_error, plot, trace,
                            readout.appearance_status, readout.appearance_error)

    def record_draw(self, key, trace):
        if self.timing is None or self.displays.get(key) is not trace:
            return
        status = policy.status(self._scope_state(key), self._revision(key), True)
        if status.status != "current":
            return
        ticket = self.demands.get(key)
        if ticket is not None:
            now = self._clock()
            self._record_timing("draw", now, now, ticket)

    def _start(self, ticket):
        payload = self.payloads[ticket.key]
        root = None
        try:
            lookup_started = self._clock()
            samples = self._cached_samples(ticket.capture_signature)
            if samples is not None:
                lookup_finished = self._clock()
                self._begin_analysis(
                    ticket, payload, samples, "cached",
                    lookup_timing=(lookup_started, lookup_finished),
                )
                return
            gate = None if self.gate is None else self.gate()
            with nullcontext() if gate is None else gate.commit():
                direct_started = self._clock()
                rgba = capture_loaded_image(payload.route)
                direct_finished = self._clock()
                if rgba is None:
                    snapshot_started = self._clock()
                    root, snapshot, images = self.snapshot_scope(payload.route)
                    snapshot_finished = self._clock()
            self._record_timing("direct_readback", direct_started, direct_finished, ticket)
            if rgba is None:
                self._record_timing("snapshot", snapshot_started, snapshot_finished, ticket)
                inputs = {"snapshot_path": str(snapshot), "images": images,
                          "route": payload.route}
                profile = {} if self.timing is None else {"profile": True}
                job = self.create_job(inputs, operation="vectorscope_capture", **profile)
                self.active = _ActiveCapture(ticket, payload, job, root)
                self._dispatch_ticket(ticket, "started")
                return
            rgba = self._validated_samples(rgba)
            self._begin_analysis(ticket, payload, rgba, "direct")
        except PublicationDeferred:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self._dispatch_ticket(ticket, "deferred")
        except Exception as error:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self.active = None
            self._dispatch_ticket(
                ticket, "capture_result", error=str(error),
                revision=self._revision(ticket.key),
            )

    def poll(self):
        """Advance at most one helper response without waiting for its render."""
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope helper polling must run on Blender's main thread")
        if self.coordinator is not None:
            worker = self.active if self.active is not None else self.analysis_active
            if worker is not None:
                self._sync_coordinator(worker.ticket.key)
            return bool(self.active is not None or self.analysis_active is not None
                        or self.queued)
        if self.active is None:
            if self.analysis_active is not None:
                return self._poll_analysis_once()
            self._schedule_next()
            return (self.active is not None or self.analysis_active is not None
                    or bool(self.queue))
        return self._poll_active_once()

    def _poll_active_once(self):
        active = self.active
        if not self._worker_poll_authorized(active.ticket):
            return True
        ticket, payload, job, root = (
            active.ticket, active.payload, active.job, active.root,
        )
        rgba = None
        try:
            poll_started = self._clock()
            worker_result = job.advance()
            self._record_timing("helper_poll", poll_started, self._clock(), ticket)
            if worker_result is None:
                return True
            scope = self._scope_state(ticket.key)
            if (policy.result_current(scope, ticket.generation)
                    and (self.coordinator is None or scope.capture_signature == ticket.capture_signature)):
                rgba = self._validated_samples(worker_result["rgba"])
            if rgba is not None and self.timing is not None and job.timings:
                metadata = {"helper_reused": job.helper_reused,
                            "capture_width": rgba.shape[1], "capture_height": rgba.shape[0]}
                for stage, started, finished, clock in job.timings:
                    self._record_timing(stage, started, finished, ticket,
                                        dict(metadata, clock=clock))
        except Exception as error:
            failure = str(error)
        else:
            failure = None
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        self.active = None
        if failure is None and rgba is not None:
            try:
                self._begin_analysis(ticket, payload, rgba, "helper")
            except Exception as error:
                self._dispatch_ticket(
                    ticket, "capture_result", success=False, error=str(error),
                    revision=self._revision(ticket.key),
                )
                return bool(self.queue)
            return bool(self.analysis_active is not None or self.queue)
        self._dispatch_ticket(
            ticket, "capture_result", success=failure is None,
            error=failure, revision=self._revision(ticket.key),
            allow_lagging=self.coordinator is None,
            samples=None,
        )
        return bool(self.queue)

    def _begin_analysis(self, ticket, payload, samples, source, *, lookup_timing=None):
        if self.analysis_active is not None:
            raise RuntimeError("Vectorscope analysis worker already has active demand")
        samples.setflags(write=False)
        cancel_event = threading.Event()
        # The main thread owns the editor map. A delayed worker must not
        # recreate a cache after the editor was released or reset.
        cache = self.analysis_caches.setdefault(ticket.key, _AnalysisCache())
        identity = (ticket.capture_signature, ticket.source_generation, payload.source_epoch)
        cache.use_source(identity)
        future = self.analysis_executor.submit(
            payload.evaluate, samples, cache, identity, cancel_event,
        )
        self.analysis_active = _ActiveAnalysis(
            ticket, samples, future, source, cancel_event, lookup_timing,
        )
        if self.coordinator is not None:
            task_key = self._task_key(ticket.key)
            decision = policy.scheduler_decision(self._scope_state(ticket.key),
                                                 policy.SchedulerEvent(
                "analysis_started", ticket_generation=ticket.generation,
                worker_generation=ticket.generation, worker_matches=True,
                gpu_reserved="gpu" in self.coordinator.resources(task_key),
            ))
            if decision.release_gpu:
                self.coordinator.release_resources(task_key, ("gpu",))
        if future.done():
            self._poll_analysis_once()

    def _poll_analysis_once(self):
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope analysis publication must run on Blender's main thread")
        active = self.analysis_active
        if active is not None and not self._worker_poll_authorized(active.ticket):
            return True
        if active is None or not active.future.done():
            return active is not None
        self.analysis_active = None
        ticket = active.ticket
        try:
            analyzed = active.future.result()
            if active.lookup_timing is not None:
                started, finished = active.lookup_timing
                self._record_timing("cache_lookup", started, finished, ticket)
            if active.source == "cached":
                self._record_timing(
                    "cached_density", analyzed.started, analyzed.finished, ticket,
                    {"capture_width": active.samples.shape[1],
                     "capture_height": active.samples.shape[0]},
                )
            for stage, started, finished in analyzed.timings:
                self._record_timing(stage, started, finished, ticket,
                                    {"capture_width": active.samples.shape[1],
                                     "capture_height": active.samples.shape[0]})
            scope = self._scope_state(ticket.key)
            current = (policy.result_current(scope, ticket.generation)
                       and (self.coordinator is None
                            or scope.capture_signature == ticket.capture_signature))
            result = analyzed.value if current else None
            failure = None
        except CancelledError:
            result = None
            failure = None
        except Exception as error:
            result = None
            failure = str(error)

        effects = self._dispatch_ticket(
            ticket, "capture_result", success=result is not None,
            error=failure, revision=self._revision(ticket.key),
            analysis_signature=ticket.analysis_signature,
            allow_lagging=result is not None,
            samples=active.samples,
            trace=result,
        )
        if effects.publish and result is not None:
            self._publish_appearance(ticket, result)
        return bool(self.analysis_active is not None or self.queued)

    def invalidate(self, _scene=None, changed_ids=()):
        """Advance only source revisions whose captured dependencies changed."""
        identifiers = {}
        for value in changed_ids:
            try:
                pointer = int(value.as_pointer())
                kind = str(getattr(getattr(value, "bl_rna", None),
                                   "identifier", type(value).__name__))
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                continue
            if pointer:
                identifiers[pointer] = (kind, value)
        if not identifiers:
            return ()
        affected = []
        with self._observations:
            for key, dependencies in self.dependencies.items():
                watch = self.watches.get(key)
                if watch is None:
                    if dependencies & identifiers.keys():
                        self.source_epochs[key] = next(self.epoch)
                        self._mark_source_changed(key)
                        affected.append(key)
                    continue

                matching = {pointer: identifiers[pointer]
                            for pointer in dependencies & identifiers.keys()}
                output_pointers = watch.output_only_pointers
                matching = {pointer: value for pointer, value in matching.items()
                            if pointer not in output_pointers}
                changed = False
                pixels_changed = False
                current_meshes = dict(watch.mesh_witnesses)
                for pointer, (kind, value) in matching.items():
                    if kind == "Image":
                        if pointer in watch.images:
                            changed = True
                            pixels_changed = True
                        continue
                    if kind == "Mesh":
                        relevant = (watch.owner_kind in {"material", "world"}
                                    or watch.owner_kind == "compositor"
                                    and watch.has_render_layers)
                        if not relevant:
                            continue
                        previous = current_meshes.get(pointer)
                        if pointer not in current_meshes:
                            changed = True
                            pixels_changed = True
                            continue
                        current = self._mesh_witness(value)
                        if previous is None or current is None or current != previous:
                            changed = True
                            pixels_changed = True
                            current_meshes[pointer] = current
                        continue
                    if kind in {"Curve", "Curves", "PointCloud", "Volume"}:
                        if (watch.owner_kind in {"material", "world"}
                                or watch.owner_kind == "compositor"
                                and watch.has_render_layers):
                            changed = True
                            pixels_changed = True
                        continue
                    if watch.owner_kind in {"material", "world"}:
                        if not self._covered_shader_dependency(pointer, watch):
                            changed = True
                    elif (watch.owner_kind == "compositor" and watch.has_render_layers
                          and not (watch.input_graph_covered
                                   and pointer in watch.input_tree_pointers)):
                        changed = True

                if changed:
                    # Recheck semantic dependencies against the next frozen route.
                    # Pixel payload changes that lack a complete route signature
                    # also advance the capture epoch immediately.
                    if pixels_changed:
                        self.source_epochs[key] = next(self.epoch)
                    self._mark_source_changed(key)
                    affected.append(key)
                if current_meshes != watch.mesh_witnesses:
                    self.watches[key] = _ScopeWatch(
                        watch.images, current_meshes, watch.input_tree_pointers,
                        watch.owner_pointer, watch.owner_tree_pointer,
                        watch.input_graph_covered, watch.coverage_invariant,
                        watch.owner_kind,
                        watch.has_render_layers,
                        watch.target_grade_pointer,
                        watch.target_kernel_pointer,
                        watch.superseded_output_pointers,
                    )
        return tuple(dict.fromkeys(_editor_key(key) for key in affected))

    def _mark_source_changed(self, key):
        """Dirty the source receipt and its paired appearance receipt."""
        self.revisions[key] = self.revisions.get(key, 0) + 1
        if isinstance(key, _AppearanceKey):
            return
        appearance = _AppearanceKey(key)
        editor = self.editors.get(key)
        if editor is not None and editor.stage == "TONE":
            self.revisions[appearance] = self.revisions.get(appearance, 0) + 1

    def frame_changed(self, scene_pointer):
        """Invalidate all demands belonging to a scene before frame evaluation."""
        affected = []
        with self._observations:
            for key, editor in self.editors.items():
                if editor.frame[0] != scene_pointer:
                    continue
                if scene_pointer not in self.playing_scenes:
                    self.source_epochs[key] = next(self.epoch)
                    self._mark_source_changed(key)
                affected.append(_editor_key(key))
        return tuple(dict.fromkeys(affected))

    @staticmethod
    def _covered_shader_dependency(pointer, watch):
        return (watch.coverage_invariant and (
            pointer in watch.input_tree_pointers
            or pointer == watch.owner_pointer
            or pointer == watch.owner_tree_pointer
        ))

    def linear_changed(self, owner):
        return self._affected_editors(owner)

    def tone_changed(self, owner):
        return self._affected_editors(owner)

    def appearance_changed(self, owner):
        return self._affected_editors(owner)

    def _affected_editors(self, owner):
        try:
            pointer = int(owner.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return ()
        with self._observations:
            keys = []
            for key, editor in self.editors.items():
                if pointer not in editor.binding:
                    continue
                appearance = _AppearanceKey(key)
                self.revisions[key] = self.revisions.get(key, 0) + 1
                if editor.stage == "TONE":
                    self.revisions[appearance] = self.revisions.get(appearance, 0) + 1
                keys.append(key)
            return tuple(keys)

    def _forget_observation(self, key, *, release_binding=False):
        self.playback_inputs.pop(key, None)
        self.last_captures.pop(key, None)
        self.payloads.pop(key, None)
        if not isinstance(key, _AppearanceKey):
            self.analysis_caches.pop(key, None)
        self._plot_prerequisites.pop(key, None)
        self._plot_grades.pop(key, None)
        with self._observations:
            self.dependencies.pop(key, None)
            self.watches.pop(key, None)
            self.source_epochs.pop(key, None)
            if release_binding:
                if not isinstance(key, _AppearanceKey):
                    self.editors.pop(key, None)
                self.revisions.pop(key, None)

    def _unavailable(self, node_editor_key, error, revision=None):
        key = self._key(node_editor_key)
        current_revision = self._revision(key) if revision is None else revision
        self._forget_observation(key)
        self._dispatch(key, policy.Event("unavailable", error=str(error),
                                         revision=current_revision))

    def release(self, node_editor_key):
        key = self._key(node_editor_key)
        self.release_appearance(key)
        self._release(key)

    def release_appearance(self, node_editor_key):
        editor = self._key(node_editor_key)
        self._release(_AppearanceKey(editor))

    def _release(self, key):
        self._forget_observation(key, release_binding=True)
        self._dispatch(key, policy.Event("release"))

    def reset(self):
        for key in tuple(self.scope_states):
            self._dispatch(key, policy.Event("reset"))
        self.payloads.clear()
        self.analysis_caches.clear()
        self._plot_prerequisites.clear()
        self._plot_grades.clear()
        self.samples.clear()
        self.playback_inputs.clear()
        self.playing_scenes.clear()
        self.last_captures.clear()
        self.sample_bytes = 0
        with self._observations:
            self.dependencies.clear()
            self.watches.clear()
            self.source_epochs.clear()
            self.editors.clear()
            self.revisions.clear()

    def begin_shutdown(self):
        """Withdraw all demand before the borrowed job owner is stopped."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self.reset()

    def finish_shutdown(self):
        """Forget borrowed capture state after its owner has retired jobs."""
        if self.active is not None:
            ticket, job, root = (
                self.active.ticket, self.active.job, self.active.root,
            )
            retired = getattr(job, "retired", None)
            if not callable(retired) or not retired():
                raise RuntimeError("Cannot finish scope shutdown before capture retirement")
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self.active = None
            self._paused_capture = None
            self._dispatch_ticket(
                ticket, "capture_result",
                allow_lagging=False,
            )
        self.analysis_executor.shutdown(wait=True, cancel_futures=True)
        self.analysis_active = None
        self.analysis_caches.clear()
        self.scope_states.clear()
        self.payloads.clear()
        self.displays.clear()


__all__ = ("ScopeRuntime",)
