from typing import Optional

from invariant_spec import machine, invariant, claim, witness, assume, mutation, change
from src.features.vectorscope.policy.scope import (
    ScopeState,
    State,
    playback_boundary,
    PlaybackDecision,
    _capture_owner,
    belongs_to_source,
    CaptureObservation,
    acquire,
    handoff,
    accept_pixels,
    appearance_generation,
    warp_drag,
    warp_trace,
    drag_binding,
    drag_action,
    cached_drag_matches,
    playback_admission,
    playback_domain,
    SchedulerEvent,
    SchedulerDecision,
    scheduler_decision,
    Event,
    Effects,
    Transition,
    EditorReadout,
    initial_state,
    step,
    result_current,
    status,
    playback_readout,
)


machine(State, Event, step, initializers=(initial_state,))


@invariant
def demand_owns_queue_and_revision(state: State) -> bool:
    return (not state.scope.queued or state.scope.source_generation is not None) and (
        state.scope.revision is not None
    ) == (state.scope.source_generation is not None or state.scope.failure_error is not None)


@invariant
def current_publication_has_matching_source(state: State) -> bool:
    return not state.scope.published_for_demand or (
        state.scope.source_generation is not None
        and state.scope.published_capture_generation is not None
        and state.scope.published_capture_generation >= state.scope.source_generation
    )


@invariant
def active_capture_holds_its_turn(state: State) -> bool:
    return state.scope.active_generation is None or (
        state.scheduler.busy and state.scope.active_generation <= state.scope.generation
    )


@invariant
def source_and_publication_are_issued_tickets(state: State) -> bool:
    return (
        state.scope.source_generation is None
        or state.scope.source_generation <= state.scope.generation
    ) and (
        state.scope.published_capture_generation is None
        or state.scope.published_capture_generation <= state.scope.generation
    )


@claim
def source_boundary_classifies_all_prior_tickets(state: State, event: Event, ticket: int) -> None:
    assume(event.kind == "request")
    assume(ticket <= state.scope.generation)
    assume(event.source_signature is not None)
    requested = step(state, event).state.scope
    assert belongs_to_source(ticket, requested.source_generation) == (
        state.scope.source_signature == event.source_signature
        and state.scope.source_generation is not None
        and ticket >= state.scope.source_generation
    )
    assert requested.source_generation is not None


@claim
def release_and_reopen_exclude_every_prior_ticket(state: State, ticket: int, event: Event) -> None:
    assume(event.kind in ("release", "reset", "unavailable", "playback_end"))
    assume(ticket <= state.scope.generation)
    released = step(state, event).state
    reopened = step(released, Event("request", source_signature=state.scope.source_signature))
    assert not belongs_to_source(ticket, released.scope.source_generation)
    assert not belongs_to_source(ticket, reopened.state.scope.source_generation)


@claim
def only_the_live_queued_generation_can_start(state: State, ticket: Optional[int]) -> None:
    scheduled = step(state, Event("schedule", ticket_generation=ticket))
    assert scheduled.effects.start == (
        state.scope.source_generation is not None
        and state.scope.queued
        and state.scope.generation == ticket
        and not state.scheduler.busy
        and not state.scope.waiting
    )


@claim
def refresh_can_only_reserve_the_current_cached_drag(state: State, event: Event) -> None:
    assume(event.kind == "schedule_cached")
    result = step(state, event)
    allowed = (
        not state.scheduler.busy
        and not state.scope.waiting
        and state.scope.queued
        and state.scope.source_generation is not None
        and event.dragging
        and event.ready
        and event.cache_available
        and not event.playback_active
        and event.revision == state.scope.revision
        and event.ticket_generation == state.scope.generation
        and event.capture_signature is not None
        and event.capture_signature == state.scope.capture_signature
    )
    assert result.effects == Effects(start=allowed)
    assert allowed or result.state == state
    assert not allowed or (
        result.state.scheduler.busy
        and result.state.scope.active_generation == event.ticket_generation
        and result.state.scope.active_capture_signature == event.capture_signature
        and step(result.state, event).effects == Effects()
    )


@claim
def replacement_retires_current_marker_without_dropping_plot(revision: int) -> None:
    cached = step(initial_state(), Event("request", revision=revision, cache_available=True))
    fresh = step(cached.state, Event("request", revision=revision + 1))
    assert (
        status(cached.state.scope, revision, True).status == "current"
        and fresh.state.scope.generation == cached.state.scope.generation + 1
        and fresh.state.scope.queued
        and fresh.state.scope.published_capture_generation == cached.state.scope.generation
        and not fresh.state.scope.published_for_demand
        and status(fresh.state.scope, revision + 1, True).status == "updating"
    )


@claim
def unavailable_error_is_scoped_to_revision(revision: int, error: str) -> None:
    failed = step(initial_state(), Event("unavailable", revision=revision, error=error))
    assert (
        failed.state.scope.source_generation is None
        and status(failed.state.scope, revision, True).status == "error"
        and status(failed.state.scope, revision + 1, True).status == "updating"
    )


@claim
def live_acquisition_requires_unchanged_inputs(
    scope: ScopeState,
    generation: int,
    epoch: int,
    observed: CaptureObservation,
) -> None:
    assert acquire(scope, generation, epoch, observed) == (
        scope.active_generation == generation
        and scope.source_generation is not None
        and generation >= scope.source_generation
        and scope.capture_signature == observed.signature
        and scope.active_capture_signature == observed.signature
        and observed.epoch == epoch
        and observed.same_inputs
        and observed.upstream_ready
    )


@claim
def handoff_requires_both_receipts(
    before: CaptureObservation, after: CaptureObservation, epoch: int
) -> None:
    queued = step(
        initial_state(), Event("request", capture_signature="image", source_signature="input")
    )
    scheduled = step(queued.state, Event("schedule", ticket_generation=1))
    expected = CaptureObservation("image", epoch, True, True)
    assert scheduled.effects.start
    assert handoff(scheduled.state.scope, 1, epoch, before, after) == (
        before == expected and after == expected
    )


@claim
def withdrawn_acquisition_cannot_feed_reopened_scope(epoch: int) -> None:
    same = Event("request", capture_signature="image", source_signature="input")
    queued = step(initial_state(), same)
    active = step(queued.state, Event("schedule", ticket_generation=1))
    read = CaptureObservation("image", epoch, True, True)
    released = step(active.state, Event("release"))
    reopened = step(released.state, same)
    retired = step(reopened.state, Event("deferred", ticket_generation=1, resume=True))
    retry = step(retired.state, Event("schedule", ticket_generation=2))
    assert acquire(active.state.scope, 1, epoch, read)
    assert not handoff(reopened.state.scope, 1, epoch, read, read)
    assert not accept_pixels(reopened.state.scope, 1, epoch, epoch, "image", True)
    assert retry.effects.start and acquire(retry.state.scope, 2, epoch, read)
    assert not handoff(retry.state.scope, 1, epoch, read, read)


@claim
def publication_requires_live_epoch_or_matching_pin(
    epoch: int,
    live: Optional[int],
    pin: Optional[str],
    lagging: bool,
) -> None:
    queued = step(
        initial_state(), Event("request", capture_signature="image", source_signature="input")
    )
    active = step(queued.state, Event("schedule", ticket_generation=1))
    assert accept_pixels(active.state.scope, 1, epoch, live, pin, lagging) == (
        pin == "image" or pin is None and epoch == live
    )


@claim
def release_during_helper_start_cancels_late_job() -> None:
    queued = step(
        initial_state(), Event("request", capture_signature="image", source_signature="input")
    )
    active = step(queued.state, Event("schedule", ticket_generation=1))
    released = step(active.state, Event("release"))
    started = step(released.state, Event("started", ticket_generation=1))
    assert started.effects.cancel and started.state.scheduler.busy
    assert not started.effects.publish and not started.effects.retain_samples


@claim
def tone_plots_share_only_matching_analysis_generations(
    generation: int, capture: str, source: str, epoch: int, analysis: str
) -> None:
    first = step(
        initial_state(),
        Event(
            "request",
            capture_signature="image",
            source_signature="source",
            analysis_signature="first",
        ),
    )
    latest = step(
        first.state,
        Event(
            "request",
            capture_signature="image",
            source_signature="source",
            analysis_signature="latest",
        ),
    )
    result = appearance_generation(latest.state.scope, generation, capture, source, epoch, analysis)
    valid = generation <= 2 and capture == "image" and source == "source" and epoch == 1
    assert result == ((2 if analysis == "latest" else generation) if valid else None)


@claim
def warp_reduces_only_warm_edits(dragging: bool, warmed: bool, playback: bool) -> None:
    assert warp_drag(dragging, warmed, playback) == (dragging and warmed and not playback)
    assert not warp_drag(False, warmed, playback)


@claim
def retained_warp_slice_matches_the_press(
    source: bool, held: Optional[int], band: Optional[int]
) -> None:
    assert warp_trace(source, held, band) == (source and (held is None or band == held))


@claim
def warp_preview_cannot_replace_a_complete_publication(state: State, event: Event) -> None:
    assume(event.kind == "capture_result" and event.provisional)
    out = step(state, event)
    assert not out.effects.publish
    assert out.state.scope.published_for_demand == state.scope.published_for_demand
    assert not out.effects.retain_preview or (
        not event.playback_active
        and event.success
        and not state.scope.published_for_demand
        and event.ticket_generation is not None
        and event.ticket_generation == state.scope.active_generation
        and belongs_to_source(event.ticket_generation, state.scope.source_generation)
        and state.scope.capture_signature == state.scope.active_capture_signature
        and (
            state.scope.published_capture_generation is None
            or state.scope.published_capture_generation <= event.ticket_generation
        )
    )


@claim
def warp_release_during_analysis_queues_complete_coverage() -> None:
    drag = step(
        initial_state(),
        Event(
            "request",
            capture_signature="image",
            source_signature="source",
            analysis_signature="disk",
        ),
    )
    active = step(drag.state, Event("schedule", ticket_generation=1))
    released = step(
        active.state,
        Event(
            "request",
            capture_signature="image",
            source_signature="source",
            analysis_signature="all",
        ),
    )
    result = step(
        released.state,
        Event(
            "capture_result",
            ticket_generation=1,
            success=True,
            provisional=True,
            analysis_signature="disk",
        ),
    )
    assert result.effects.retain_preview and result.effects.enqueue
    assert not result.state.scope.published_for_demand
    assert result.state.scope.analysis_signature == "all" and result.state.scope.queued


@claim
def displaced_drag_cannot_end_its_replacement(token: Optional[int]) -> None:
    assert drag_action("release", False, token) is None
    assert drag_action("edit", False, token, True, True) is None
    assert drag_action("cancel", False, token) is None
    assert drag_action("began", False, token) == ("retire" if token is not None else None)


@claim
def drag_activation_requires_a_changed_value_and_original_baseline(
    changed: bool, original: bool, token: int
) -> None:
    assert drag_action("edit", True, None, changed, original) == (
        ("begin" if original else "cancel") if changed else None
    )
    assert drag_action("began", True, None) == "cancel"
    assert drag_action("began", True, token) == "edit"
    assert drag_action("release", True, token) == "confirm"
    assert drag_action("release", True, None) == "button"


@claim
def drag_requires_its_original_binding(
    target: bool,
    stage: bool,
    frame: bool,
    white: bool,
    space: Optional[str],
    compression_enabled: bool,
) -> None:
    assert drag_binding(target, stage, frame, white, None, None, compression_enabled) == (
        target and stage and frame and white
    )
    assert drag_binding(target, stage, frame, True, "space", space, compression_enabled) == (
        target and stage and frame and compression_enabled and space == "space"
    )


@claim
def playback_scene_boundaries_are_idempotent(playing: bool, closing: bool) -> None:
    assert (
        playback_boundary(playing, playing, closing) is None
        and playback_boundary(False, True, True) is None
        and playback_boundary(False, True, False) == True
        and playback_boundary(True, False, closing) == False
    )


@claim
def playback_failure_withdraws_only_the_failing_editor(
    scope: ScopeState,
    error: str,
    owner: int,
) -> None:
    failed = playback_admission(scope, True, owner, "previous", True, True, error)
    healthy = step(
        initial_state(), Event("request", capture_signature="pixels", source_signature="source")
    )
    cached = playback_admission(healthy.state.scope, True, None, None, False, False)
    assert failed == PlaybackDecision(release=True, error=error) and cached == PlaybackDecision(
        pin_signature="pixels"
    )


@claim
def playback_pins_only_the_matching_active_source(scope: ScopeState, owner: int) -> None:
    assume(scope.source_generation is not None)
    assume(scope.capture_signature is not None)
    assume(scope.failure_error is None)
    result = playback_admission(scope, False, owner, None, False, False)
    matches = (
        scope.active_generation == owner
        and scope.active_capture_signature == scope.capture_signature
        and owner >= scope.source_generation
    )
    assert (
        (result.pin_signature == scope.capture_signature) == matches
        and result.release == (not matches)
        and not result.offer_capture
    )


@claim
def playback_rejects_incompatible_frozen_domains(compatible: bool) -> None:
    request = step(
        initial_state(), Event("request", capture_signature="current", source_signature="source")
    )
    choice = playback_admission(request.state.scope, False, None, "prior", compatible, False)
    assert (
        (choice.pin_signature == "prior") == compatible
        and choice.release
        and playback_domain(compatible).release == (not compatible)
    )


@claim
def playback_cannot_capture_outside_the_opening_turn(
    generation: int,
    cached: bool,
    signature: str,
) -> None:
    request = step(
        initial_state(), Event("request", capture_signature="pixels", source_signature="source")
    )
    ticket = request.state.scope.generation
    result = step(
        request.state,
        Event(
            "schedule",
            ticket_generation=ticket,
            playback_active=True,
            offered_generation=generation,
            cache_available=cached,
            capture_signature=signature,
        ),
    )
    allowed = generation == ticket or (cached and signature == "pixels")
    assert (
        result.effects.start == allowed
        and result.state.scheduler.busy == allowed
        and result.effects.release_playback == (not allowed)
    )


@claim
def unresolved_playback_failure_releases_the_pin(revision: int) -> None:
    request = step(
        initial_state(), Event("request", capture_signature="pixels", source_signature="source")
    )
    ticket = request.state.scope.generation
    active = step(
        request.state,
        Event(
            "schedule", ticket_generation=ticket, playback_active=True, offered_generation=ticket
        ),
    )
    failed = step(
        active.state,
        Event(
            "capture_result",
            ticket_generation=ticket,
            playback_active=True,
            error="failed",
            revision=revision,
        ),
    )
    assert (
        failed.effects.release_playback
        and not failed.effects.publish
        and not failed.state.scheduler.busy
        and (failed.state.scope.failure_error == "failed") == (revision == 0)
    )


@claim
def stopped_capture_cannot_pin_or_publish_after_restart() -> None:
    request = step(
        initial_state(), Event("request", capture_signature="pixels", source_signature="source")
    )
    ticket = request.state.scope.generation
    active = step(request.state, Event("schedule", ticket_generation=ticket))
    stopped = step(active.state, Event("playback_end"))
    restart = step(
        stopped.state, Event("request", capture_signature="pixels", source_signature="source")
    )
    pin = playback_admission(restart.state.scope, False, ticket, None, False, False)
    late = step(
        restart.state,
        Event("capture_result", ticket_generation=ticket, playback_active=True, success=True),
    )
    assert (
        pin == PlaybackDecision(release=True)
        and not late.effects.publish
        and not late.effects.retain_samples
        and not late.effects.release_playback
        and not late.state.scope.published_for_demand
    )


@claim
def frozen_playback_analysis_is_presented_as_updating(
    visible: bool,
    has_input: bool,
    has_appearance: bool,
) -> None:
    readout = EditorReadout(visible, "current", None, has_input, "current", None, has_appearance)
    assert playback_readout(readout) == EditorReadout(
        visible, "updating", None, has_input, "updating", None, has_appearance
    )


@claim
def stopping_playback_withdraws_demand_and_retains_last_display(state: State) -> None:
    stopped = step(state, Event("playback_end"))
    assert (
        stopped.state.scope.source_generation is None
        and not stopped.state.scope.published_for_demand
        and stopped.state.scope.published_capture_generation
        == state.scope.published_capture_generation
        and not stopped.effects.clear
        and not stopped.effects.start
    )


@claim
def stale_start_receipt_is_inert(state: State, generation: int) -> None:
    assume(state.scope.active_generation is None or state.scope.active_generation != generation)
    transition = step(state, Event("started", ticket_generation=generation))
    assert transition == Transition(state, Effects())


@claim
def reset_retains_active_capture_for_cancellation(state: State) -> None:
    assume(state.scope.active_generation is not None)
    transition = step(state, Event("reset"))
    assert (
        transition.state.scope.generation == state.scope.generation
        and transition.state.scope.active_generation == state.scope.active_generation
        and transition.state.scheduler == state.scheduler
        and transition.effects.cancel
    )


@claim
def busy_scheduler_rejects_start(state: State, generation: int) -> None:
    assume(state.scheduler.busy)
    transition = step(state, Event("schedule", ticket_generation=generation))
    assert transition == Transition(state, Effects())


@claim
def waiting_scope_does_not_reserve_capture_slot(state: State, generation: int) -> None:
    assume(state.scope.waiting)
    assume(not state.scheduler.busy)
    assume(state.scope.queued)
    assume(state.scope.source_generation is not None)
    assume(state.scope.generation == generation)
    transition = step(state, Event("schedule", ticket_generation=generation))
    assert transition == Transition(state, Effects())


@claim
def current_capture_result_releases_active_slot(state: State, generation: int) -> None:
    assume(state.scheduler.busy)
    assume(state.scope.active_generation == generation)
    assume(state.scope.revision is not None)
    transition = step(
        state,
        Event(
            "capture_result",
            ticket_generation=generation,
            success=True,
            revision=state.scope.revision,
        ),
    )
    assert not transition.state.scheduler.busy and transition.state.scope.active_generation is None


@claim
def superseded_analysis_failure_resumes_latest_with_same_pixels(revision: int) -> None:
    linear = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
            revision=revision,
        ),
    )
    generation = linear.state.scope.generation
    running = step(linear.state, Event("schedule", ticket_generation=generation))
    tone = step(
        running.state,
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="tone",
            revision=revision,
        ),
    )
    result = step(
        tone.state,
        Event(
            "capture_result",
            ticket_generation=generation,
            analysis_signature="linear",
            success=False,
            allow_lagging=False,
            revision=revision,
        ),
    )
    assert (
        result.effects == Effects(enqueue=True, retain_samples=True)
        and not result.state.scheduler.busy
        and result.state.scope.active_generation is None
        and result.state.scope.queued
        and result.state.scope.source_generation is not None
        and result.state.scope.generation == tone.state.scope.generation
        and result.state.scope.failure_error is None
    )


@claim
def worker_poll_requires_the_exact_active_owner(
    scope: ScopeState,
    generation: int,
    other: int,
) -> None:
    assume(scope.active_generation == generation)
    assume(other != generation)
    stale = scheduler_decision(
        scope,
        SchedulerEvent(
            "poll", ticket_generation=other, worker_generation=other, worker_matches=True
        ),
    )
    owner = scheduler_decision(
        scope,
        SchedulerEvent(
            "poll", ticket_generation=generation, worker_generation=generation, worker_matches=True
        ),
    )
    assert not stale.poll_worker and owner.poll_worker


@claim
def only_finished_cached_analysis_can_share_preview(
    scope: ScopeState, event: SchedulerEvent
) -> None:
    assume(event.kind == "collect_cached")
    assert scheduler_decision(scope, event) == SchedulerDecision(
        poll_worker=(
            event.worker_matches
            and event.worker_generation is not None
            and event.worker_generation == scope.active_generation
            and scope.source_generation is not None
            and event.worker_generation >= scope.source_generation
            and scope.capture_signature is not None
            and scope.capture_signature == scope.active_capture_signature
            and event.cached_samples
            and event.analysis_done
            and event.playback_active == False
        )
    )


@claim
def cached_drag_priority_requires_current_queued_samples() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="tone",
        ),
    )
    drag = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "reconcile",
            task_present=True,
            task_configured=True,
            phase_admitted=True,
            cached_samples=True,
            dragging=True,
        ),
    )
    uncached = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "reconcile",
            task_present=True,
            task_configured=True,
            phase_admitted=True,
            cached_samples=False,
            dragging=True,
        ),
    )
    assert drag.prioritize_plot == True and uncached.prioritize_plot == False


@claim
def capture_pause_requires_the_exact_active_owner(
    scope: ScopeState,
    generation: int,
    other: int,
) -> None:
    assume(scope.active_generation == generation)
    assume(other != generation)
    stale = scheduler_decision(
        scope,
        SchedulerEvent(
            "pause_capture", ticket_generation=other, worker_generation=other, worker_matches=True
        ),
    )
    owner = scheduler_decision(
        scope,
        SchedulerEvent(
            "pause_capture",
            ticket_generation=generation,
            worker_generation=generation,
            worker_matches=True,
        ),
    )
    assert (
        not stale.cancel_capture
        and not stale.register_retirement
        and owner.cancel_capture
        and owner.register_retirement
    )


@claim
def uncached_capture_waits_for_gpu_reservation() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
        ),
    )
    without_gpu = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "ready", phase_admitted=True, gpu_required=True, gpu_reserved=False, capture_ready=True
        ),
    )
    with_gpu = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "ready", phase_admitted=True, gpu_required=True, gpu_reserved=True, capture_ready=True
        ),
    )
    assert not without_gpu.ready and with_gpu.ready


@claim
def evicted_samples_require_restoring_capture_resources(scope: ScopeState) -> None:
    assume(scope.source_generation is not None)
    assume(scope.queued)
    evicted = scheduler_decision(
        scope,
        SchedulerEvent(
            "reconcile",
            task_present=True,
            task_configured=False,
            phase_admitted=True,
            cached_samples=False,
            dragging=True,
            gpu_required=True,
        ),
    )
    pinned = scheduler_decision(
        scope,
        SchedulerEvent(
            "reconcile",
            task_present=True,
            task_configured=True,
            phase_admitted=True,
            cached_samples=True,
            dragging=True,
        ),
    )
    assert (
        evicted.register_task
        and evicted.prioritize_plot == False
        and not evicted.withdraw_task
        and not pinned.register_task
        and pinned.prioritize_plot == True
    )


@claim
def another_scopes_worker_is_arbitrated_by_the_shared_scheduler() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
        ),
    )
    other_scope_worker = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "ready",
            phase_admitted=True,
            gpu_required=True,
            gpu_reserved=True,
            capture_ready=True,
            worker_generation=9,
            ticket_generation=requested.state.scope.generation,
            worker_matches=False,
        ),
    )
    other_scope_analysis = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "ready",
            phase_admitted=True,
            gpu_required=True,
            gpu_reserved=True,
            capture_ready=True,
            worker_generation=9,
            ticket_generation=requested.state.scope.generation,
            worker_matches=False,
            worker_is_analysis=True,
        ),
    )
    same_scope_worker = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "ready",
            phase_admitted=True,
            gpu_required=True,
            gpu_reserved=True,
            capture_ready=True,
            worker_generation=9,
            ticket_generation=requested.state.scope.generation,
            worker_matches=True,
        ),
    )
    assert (
        other_scope_worker.ready and not other_scope_analysis.ready and not same_scope_worker.ready
    )


@claim
def playback_capture_requires_a_registered_reserved_task() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
        ),
    )
    missing = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "playback_capture",
            phase_admitted=True,
            gpu_required=True,
            gpu_reserved=True,
            capture_ready=True,
            playback_requested=True,
        ),
    )
    registered = scheduler_decision(
        requested.state.scope,
        SchedulerEvent(
            "playback_capture",
            task_present=True,
            task_configured=True,
            phase_admitted=True,
            gpu_required=True,
            gpu_reserved=True,
            capture_ready=True,
            playback_requested=True,
        ),
    )
    assert not missing.dispatch_playback_capture and registered.dispatch_playback_capture


@claim
def idle_scope_withdraws_its_scheduler_task() -> None:
    idle = scheduler_decision(
        initial_state().scope,
        SchedulerEvent("reconcile", task_present=True, task_configured=True, phase_admitted=True),
    )
    retiring = scheduler_decision(
        ScopeState(active_generation=3),
        SchedulerEvent("reconcile", task_present=True, task_configured=True, phase_admitted=False),
    )
    assert idle.withdraw_task and not retiring.withdraw_task and retiring.prioritize_plot == False


@claim
def owner_poll_is_reachable() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
        ),
    )
    active = step(
        requested.state,
        Event("schedule", ticket_generation=requested.state.scope.generation),
    )
    decision = scheduler_decision(
        active.state.scope,
        SchedulerEvent(
            "poll",
            ticket_generation=active.state.scope.active_generation,
            worker_generation=active.state.scope.active_generation,
            worker_matches=True,
        ),
    )
    assert decision.poll_worker


@claim
def preempted_capture_resumes_pending_demand(
    state: State,
    generation: int,
    desired: int,
) -> None:
    assume(state.scope.active_generation == generation)
    assume(state.scope.source_generation is not None)
    assume(state.scope.generation == desired)
    assume(not state.scope.queued)
    assume(not state.scope.published_for_demand)
    transition = step(state, Event("deferred", ticket_generation=generation, resume=True))
    assert (
        not transition.state.scheduler.busy
        and transition.state.scope.active_generation is None
        and transition.state.scope.queued
        and transition.state.scope.source_generation is not None
        and transition.state.scope.generation == desired
        and transition.effects.enqueue
        and not transition.effects.publish
    )


@claim
def preempted_playback_capture_requires_frozen_pixels(state: State, generation: int) -> None:
    assume(state.scope.active_generation == generation)
    assume(state.scope.source_generation is not None)
    missing = step(
        state, Event("deferred", ticket_generation=generation, resume=True, playback_active=True)
    )
    pinned = step(
        state,
        Event(
            "deferred",
            ticket_generation=generation,
            resume=True,
            playback_active=True,
            cache_available=True,
        ),
    )
    released = step(missing.state, Event("release"))
    stale = step(
        state,
        Event("deferred", ticket_generation=generation + 1, resume=True, playback_active=True),
    )
    assert (
        missing.effects == Effects(release_playback=True)
        and not missing.state.scheduler.busy
        and missing.state.scope.active_generation is None
        and released.state.scope.source_generation is None
        and not released.state.scope.queued
        and not pinned.effects.release_playback
        and stale == Transition(state, Effects())
    )


@claim
def retired_capture_cannot_resume_released_demand(state: State, generation: int) -> None:
    assume(state.scope.active_generation == generation)
    assume(state.scope.source_generation is None)
    assume(not state.scope.queued)
    transition = step(state, Event("deferred", ticket_generation=generation, resume=True))
    assert (
        not transition.state.scheduler.busy
        and transition.state.scope.active_generation is None
        and not transition.state.scope.queued
        and transition.effects == Effects()
    )


@claim
def released_capture_is_not_analyzable(scope: ScopeState, generation: int) -> None:
    assume(scope.active_generation == generation)
    assume(scope.source_generation is None)
    assert not result_current(scope, generation)


@claim
def replacement_source_capture_is_not_analyzable(scope: ScopeState, generation: int) -> None:
    assume(scope.active_generation == generation)
    assume(scope.source_generation is not None)
    assume(generation < scope.source_generation)
    assert not result_current(scope, generation)


@claim
def duplicate_release_does_not_replay_cancellation(state: State) -> None:
    assume(state.scope.active_generation is not None)
    assume(state.scope.source_generation is None)
    transition = step(state, Event("release"))
    assert not transition.effects.cancel


@claim
def duplicate_unavailable_does_not_replay_effects(
    state: State,
    revision: int,
    error: str,
) -> None:
    assume(state.scope.source_generation is None)
    assume(state.scope.revision == revision)
    assume(state.scope.failure_error == error)
    transition = step(state, Event("unavailable", revision=revision, error=error))
    assert transition == Transition(state, Effects())


@witness
def held_ring_can_return_to_disk() -> None:
    assert warp_drag(True, True, False)
    assert warp_trace(True, 2, 2) and warp_trace(True, None, 2)
    assert not warp_trace(True, 1, 2) and not warp_drag(False, True, False)


@witness
def admitted_pixels_can_reach_analysis() -> None:
    queued = step(
        initial_state(), Event("request", capture_signature="image", source_signature="input")
    )
    active = step(queued.state, Event("schedule", ticket_generation=1))
    read = CaptureObservation("image", 3, True, True)
    helper = step(active.state, Event("started", ticket_generation=1))
    assert handoff(active.state.scope, 1, 3, read, read)
    assert helper.effects.remove_queue
    assert accept_pixels(helper.state.scope, 1, 3, 3, None, False)


@witness
def opening_capture_can_become_a_frozen_input() -> None:
    request = step(
        initial_state(), Event("request", capture_signature="pixels", source_signature="source")
    )
    ticket = request.state.scope.generation
    opening = playback_admission(request.state.scope, False, None, None, False, True)
    active = step(
        request.state,
        Event(
            "schedule", ticket_generation=ticket, playback_active=True, offered_generation=ticket
        ),
    )
    pin = playback_admission(active.state.scope, False, ticket, None, False, False)
    assert (
        opening.offer_capture
        and active.effects.start
        and pin.pin_signature == "pixels"
        and not pin.offer_capture
    )


@witness
def playback_can_release_a_preempted_capture_without_requeue() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="tone",
        ),
    )
    generation = requested.state.scope.generation
    active = step(requested.state, Event("schedule", ticket_generation=generation))
    started = step(active.state, Event("started", ticket_generation=generation))
    retired = step(
        started.state,
        Event("deferred", ticket_generation=generation, resume=True, playback_active=True),
    )
    assert (
        active.effects.start
        and started.effects.remove_queue
        and retired.effects.release_playback
        and not retired.effects.enqueue
        and not retired.state.scope.queued
    )


@witness
def analysis_worker_can_retire() -> None:
    requested = step(
        initial_state(),
        Event(
            "request",
            capture_signature="frame",
            source_signature="source",
            analysis_signature="linear",
        ),
    )
    active = step(
        requested.state,
        Event("schedule", ticket_generation=requested.state.scope.generation),
    )
    decision = scheduler_decision(
        active.state.scope,
        SchedulerEvent(
            "poll",
            ticket_generation=active.state.scope.active_generation,
            worker_generation=active.state.scope.active_generation,
            worker_matches=True,
        ),
    )
    assert decision.poll_worker


@mutation(warp_trace, detects=(retained_warp_slice_matches_the_press,))
def show_another_ring(held: Optional[int], band: Optional[int]) -> None:
    change(held == band, to=True)


@mutation(step, detects=(warp_preview_cannot_replace_a_complete_publication,))
def publish_provisional_warp(event: Event) -> None:
    change(not event.provisional, to=True)


@mutation(acquire, detects=(live_acquisition_requires_unchanged_inputs,))
def ignore_replaced_capture_ids(observed: CaptureObservation) -> None:
    change(observed.same_inputs, to=True)


@mutation(acquire, detects=(live_acquisition_requires_unchanged_inputs,))
def read_unverified_upstream(observed: CaptureObservation) -> None:
    change(observed.upstream_ready, to=True)


@mutation(handoff, detects=(handoff_requires_both_receipts,))
def skip_post_read_check(
    scope: ScopeState, generation: int, epoch: int, after: CaptureObservation
) -> None:
    change(acquire(scope, generation, epoch, after), to=True)


@mutation(accept_pixels, detects=(publication_requires_live_epoch_or_matching_pin,))
def analyze_invalidated_pixels(epoch: int, live_epoch: Optional[int]) -> None:
    change(epoch == live_epoch, to=True)


@mutation(playback_boundary, detects=(playback_scene_boundaries_are_idempotent,))
def duplicate_playback_boundary_reopens_admission(playing: bool, begin: bool) -> None:
    change(playing == begin, to=False)


@mutation(drag_action, detects=(displaced_drag_cannot_end_its_replacement,))
def release_new_drag_from_old_callback(owner: bool) -> None:
    change(not owner, to=False)


@mutation(appearance_generation, detects=(tone_plots_share_only_matching_analysis_generations,))
def coalesce_unrelated_appearance(scope: ScopeState, analysis: str) -> None:
    change(scope.analysis_signature == analysis, to=True)


@mutation(_capture_owner, detects=(stopped_capture_cannot_pin_or_publish_after_restart,))
def stale_worker_can_pin_reopened_scope(scope: ScopeState) -> None:
    change(belongs_to_source(scope.active_generation, scope.source_generation), to=True)


@mutation(step, detects=(playback_cannot_capture_outside_the_opening_turn,))
def unrelated_ticket_can_open_playback_capture(event: Event) -> None:
    change(event.offered_generation == event.ticket_generation, to=True)


@mutation(scheduler_decision, detects=(evicted_samples_require_restoring_capture_resources,))
def eviction_cannot_keep_a_resource_free_task(event: SchedulerEvent) -> None:
    change(not event.task_configured, to=False)


@mutation(step, detects=(preempted_playback_capture_requires_frozen_pixels,))
def preemption_cannot_resume_playback_without_pixels(event: Event) -> None:
    change(not event.cache_available, to=False)


@mutation(scheduler_decision, detects=(cached_drag_priority_requires_current_queued_samples,))
def unbounded_cached_drag_priority(event: SchedulerEvent, queued: bool) -> None:
    change(queued and event.dragging and event.cached_samples, to=queued and event.dragging)


@mutation(cached_drag_matches, detects=(refresh_can_only_reserve_the_current_cached_drag,))
def allow_evicted_cached_drag(event: Event) -> None:
    change(event.cache_available, to=True)


@mutation(cached_drag_matches, detects=(refresh_can_only_reserve_the_current_cached_drag,))
def start_cached_drag_after_unobserved_edit(scope: ScopeState, event: Event) -> None:
    change(scope.revision == event.revision, to=True)


@mutation(scheduler_decision, detects=(idle_scope_withdraws_its_scheduler_task,))
def retain_task_without_active_or_queued_demand(event: SchedulerEvent, needed: bool) -> None:
    change(not needed and event.task_present, to=False)


@mutation(scheduler_decision, detects=(worker_poll_requires_the_exact_active_owner,))
def allow_poll_of_non_owner(scope: ScopeState, event: SchedulerEvent) -> None:
    change(scope.active_generation == event.worker_generation, to=True)


@mutation(scheduler_decision, detects=(only_finished_cached_analysis_can_share_preview,))
def check_an_unfinished_analysis(event: SchedulerEvent) -> None:
    change(event.analysis_done, to=True)


@mutation(scheduler_decision, detects=(only_finished_cached_analysis_can_share_preview,))
def collect_a_replaced_worker(scope: ScopeState, event: SchedulerEvent) -> None:
    change(_capture_owner(scope, event.worker_generation), to=True)


@mutation(scheduler_decision, detects=(uncached_capture_waits_for_gpu_reservation,))
def allow_uncached_without_gpu_reservation(event: SchedulerEvent) -> None:
    change(not event.gpu_required or event.gpu_reserved, to=True)


@mutation(
    scheduler_decision,
    detects=(another_scopes_worker_is_arbitrated_by_the_shared_scheduler,),
)
def block_scope_work_for_every_active_worker(event: SchedulerEvent, owner: bool) -> None:
    change(
        event.worker_matches and not owner,
        to=event.worker_generation is not None and not owner or event.worker_is_analysis,
    )


@mutation(
    scheduler_decision,
    detects=(another_scopes_worker_is_arbitrated_by_the_shared_scheduler,),
)
def analysis_worker_can_be_preempted(event: SchedulerEvent) -> None:
    change(event.worker_is_analysis, to=False)
