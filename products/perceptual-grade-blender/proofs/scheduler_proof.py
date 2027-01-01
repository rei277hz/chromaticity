from typing import Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    requires,
    claim,
    assume,
    witness,
    mutation,
    change,
)
from src.policy.scheduler import (
    WorkPriority,
    precedes,
    may_preempt,
    service_identity,
    next_retry_attempt,
    retry_delay_ms,
    State,
    Event,
    Effects,
    owner_action,
    prefer_group_turn,
    independent_service,
    allows_cached_start,
    _choose,
    _dispatch,
    _served,
    _live_plot,
    preempt_effect,
    new,
    _phase_admits,
    step,
    admitted,
)


machine(State, Event, step, initializers=(new,))


@invariant
def preview_has_one_deadline(state: State) -> bool:
    return (state.preview_key is None) == (state.preview_deadline_ns is None)


@contract(retry_delay_ms)
def retry_delay_ms_contract(attempt: int, result: int) -> None:
    requires(attempt >= 1)


@claim
def frame_reconciliation_precedes_preview_and_yields_to_recovery() -> None:
    frame = WorkPriority("frame", 1)
    preview = WorkPriority("consistency", 2, preview_turn=True)
    lifecycle = WorkPriority("lifecycle", 3)
    assert (
        precedes(frame, preview)
        and precedes(lifecycle, frame)
        and not admitted("frame", "recovering")
    )


@claim
def render_precedes_plot() -> None:
    render = WorkPriority("render", 1)
    plot = WorkPriority("plot", 2, foreground=True)
    assert precedes(render, plot) and not precedes(plot, render)


@claim
def newest_plot_generation_precedes_older_plot() -> None:
    newest = WorkPriority("plot", 9)
    older = WorkPriority("plot", 8)
    assert precedes(newest, older)


@claim
def consistency_precedes_bake() -> None:
    consistency = WorkPriority("consistency", 1)
    bake = WorkPriority("bake", 9)
    assert precedes(consistency, bake)


@claim
def foreground_plot_precedes_background_plot() -> None:
    foreground = WorkPriority("plot", 2, foreground=True)
    background = WorkPriority("plot", 3)
    assert precedes(foreground, background)


@claim
def promoted_consistency_has_plot_rank() -> None:
    promoted = WorkPriority("consistency", 2, promoted=True)
    plot = WorkPriority("plot", 1)
    assert precedes(promoted, plot)


@claim
def promoted_consistency_does_not_precede_foreground_plot() -> None:
    promoted = WorkPriority("consistency", 1, promoted=True)
    foreground = WorkPriority("plot", 2, foreground=True)
    assert not precedes(promoted, foreground)


@claim
def higher_priority_plot_can_pause_consistency() -> None:
    plot = WorkPriority("plot", 2, foreground=True)
    consistency = WorkPriority("consistency", 1)
    assert may_preempt(plot, consistency)


@claim
def preview_turn_precedes_plot() -> None:
    preview = WorkPriority("consistency", 1, preview_turn=True)
    plot = WorkPriority("plot", 9)
    assert precedes(preview, plot) and may_preempt(preview, plot)


@claim
def plot_cannot_preempt_preview_turn() -> None:
    preview = WorkPriority("consistency", 1, preview_turn=True)
    plot = WorkPriority("plot", 9)
    assert not may_preempt(plot, preview)


@claim
def interactive_plot_owes_only_a_waiting_preview(service_key: Optional[int], now: int) -> None:
    event = Event("served", task_kind="plot", service_key=service_key, now_ns=now, interactive=True)
    after, effects = step(new(), event)
    assert effects == Effects()
    assert after == (
        new() if service_key is None else State("ready", service_key, now + 100000000, "preview")
    )


@claim
def interactive_plot_yields_to_replaced_preview() -> None:
    plot = step(new(), Event("select", interactive_plot_id=8, preview_id=4, plot_id=8))[1]
    served_plot = step(
        new(),
        Event("served", task_kind="plot", service_key=12, interactive=True),
    )[0]
    preview = step(served_plot, Event("select", plot_id=9, interactive_plot_id=9, preview_id=5))[1]
    assert (
        plot == Effects("dispatch", 8, "plot")
        and served_plot.owed == "preview"
        and preview == Effects("dispatch", 5, "preview")
    )


@claim
def continuous_interactive_drag_alternates_across_same_preview() -> None:
    after_plot = step(
        new(),
        Event("served", task_kind="plot", service_key=12, interactive=True),
    )[0]
    preview_choice = step(
        after_plot, Event("select", plot_id=8, interactive_plot_id=8, preview_id=4)
    )[1]
    after_preview = step(
        after_plot,
        Event(
            "served",
            task_kind="preview",
            service_key=12,
            now_ns=1,
            plot_pending=True,
            preview_continues=True,
            interactive=True,
        ),
    )[0]
    next_choice = step(
        after_preview, Event("select", plot_id=9, interactive_plot_id=9, preview_id=5)
    )[1]
    assert (
        preview_choice == Effects("dispatch", 4, "preview")
        and after_preview.owed == "plot"
        and next_choice == Effects("dispatch", 9, "plot")
    )


@claim
def retirement_cannot_lend_its_gpu(
    kind: str, preview: bool, cached: bool, resource: bool, prerequisite: bool, playback: bool
) -> None:
    writer = WorkPriority("retirement", 1)
    assert independent_service(kind, preview, cached, resource, prerequisite, playback) == (
        (kind == "plot" and cached or kind == "consistency" and preview)
        and not (resource or prerequisite or playback)
    )
    assert not may_preempt(WorkPriority("plot", 2, foreground=True), writer)
    assert not may_preempt(WorkPriority("consistency", 3, preview_turn=True), writer)
    assert precedes(WorkPriority("lifecycle", 2), writer)


@claim
def retirement_sharing_respects_live_barriers(state: State, event: Event) -> None:
    assume(event.kind == "select" and event.mode == "alongside_retirement")
    after, effect = step(state, event)
    assert after == state
    assert effect == Effects() or (
        state.phase == "ready"
        and state.playback_scope_id is None
        and event.critical_id is None
        and event.frame_id is None
        and not event.boundary
        and effect.dispatch_kind in ("preview", "plot")
    )


@claim
def continuous_retirement_preserves_cpu_turns(state: State) -> None:
    assume(state.phase == "ready" and state.playback_scope_id is None)
    poll = step(state, Event("select", critical_id=1, plot_id=2, preview_id=3))
    settled = step(poll[0], Event("settle", task_id=1, completed=False))
    select = Event(
        "select", mode="alongside_retirement", plot_id=2, interactive_plot_id=2, preview_id=3
    )
    assert poll[1] == Effects("dispatch", 1, "critical")
    assert settled == (state, Effects())
    assert step(settled[0], select)[1] == (
        Effects("dispatch", 3, "preview")
        if state.owed == "preview"
        else Effects("dispatch", 2, "plot")
    )


@claim
def only_the_offered_plot_may_share_preview(state: State, event: Event) -> None:
    assume(event.kind == "served")
    after, effect = step(state, event)
    assert after == (state if state.phase == "closed" else _served(state, event))
    assert effect == (
        Effects("check_plot", event.plot_id)
        if event.task_kind in ("preview", "output_retry")
        and state.phase == "ready"
        and not event.boundary
        and state.playback_scope_id is None
        and event.frame_id is None
        and event.critical_id is None
        and event.task_id is not None
        and event.plot_id == event.task_id
        else Effects()
    )


@claim
def only_deferred_output_can_yield_a_cached_start(kind: str, in_backoff: bool) -> None:
    retry = WorkPriority("output_retry", 2)
    assert allows_cached_start(kind, in_backoff) == (kind == "output_retry" and not in_backoff)
    assert precedes(WorkPriority("render", 3), retry)
    assert precedes(retry, WorkPriority("frame", 1))
    assert precedes(retry, WorkPriority("plot", 4, foreground=True))


@claim
def output_retry_preserves_turns_and_checks_the_live_plot(state: State, event: Event) -> None:
    assume(event.kind == "served" and event.task_kind == "output_retry")
    after, check = step(state, event)
    assert after == state
    assert check == (
        Effects("check_plot", event.plot_id)
        if state.phase == "ready"
        and state.playback_scope_id is None
        and event.frame_id is None
        and event.critical_id is None
        and not event.boundary
        and event.plot_id is not None
        and event.task_id == event.plot_id
        else Effects()
    )


@claim
def repeated_output_retries_allow_cached_drag_progress() -> None:
    state = new()
    choice = Event("select", critical_id=2, plot_id=3)
    served = Event("served", task_kind="output_retry", plot_id=3, task_id=3)
    after, check = step(state, served)
    offer = Event("cached_plot", plot_id=4, task_id=4, interactive=True)
    next_turn = step(after, Event("served", task_kind="plot", interactive=True))[0]
    assert step(state, choice)[1] == Effects("dispatch", 2, "critical")
    assert check == Effects("check_plot", 3)
    assert step(after, offer)[1] == Effects("dispatch", 4, "cached_plot")
    assert step(next_turn, Event("select", critical_id=2, plot_id=4))[1] == Effects(
        "dispatch", 2, "critical"
    )


@claim
def collecting_a_result_preserves_the_next_drag_turn() -> None:
    waiting = step(new(), Event("served", task_kind="plot", service_key=12, interactive=True))[0]
    selected = step(waiting, Event("select", plot_id=8, preview_id=4))[1]
    after, check = step(
        waiting,
        Event(
            "served",
            task_kind="preview",
            service_key=12,
            plot_id=8,
            task_id=8,
            interactive=True,
            plot_pending=True,
            preview_continues=True,
        ),
    )
    assert selected == Effects("dispatch", 4, "preview")
    assert check == Effects("check_plot", 8)
    assert after == State("ready", 12, 100000000, "plot")
    assert step(after, Event("select", plot_id=9, preview_id=4))[1] == Effects(
        "dispatch", 9, "plot"
    )


@claim
def cached_dispatch_requires_the_live_interactive_offer(state: State, event: Event) -> None:
    assume(event.kind == "cached_plot")
    after, effect = step(state, event)
    assert after == state
    assert effect == (
        Effects("dispatch", event.task_id, "cached_plot")
        if state.phase == "ready"
        and state.owed != "preview"
        and state.playback_scope_id is None
        and event.critical_id is None
        and event.frame_id is None
        and event.interactive
        and event.task_id is not None
        and event.task_id == event.plot_id
        else Effects()
    )


@claim
def collected_plot_can_restart_once_before_next_preview() -> None:
    waiting = step(new(), Event("served", task_kind="plot", service_key=12, interactive=True))[0]
    after, check = step(
        waiting,
        Event(
            "served",
            task_kind="preview",
            service_key=12,
            plot_id=8,
            task_id=8,
            plot_pending=True,
            preview_continues=True,
            interactive=True,
        ),
    )
    offer = Event("cached_plot", plot_id=9, task_id=9, interactive=True)
    served = step(after, Event("served", task_kind="plot", service_key=12, interactive=True))[0]
    assert check == Effects("check_plot", 8)
    assert step(after, offer)[1] == Effects("dispatch", 9, "cached_plot")
    assert served == waiting
    assert step(served, offer)[1] == Effects()
    assert step(served, Event("select", preview_id=4, plot_id=9))[1] == Effects(
        "dispatch", 4, "preview"
    )


@claim
def ordinary_plot_obeys_preview_deadline_and_yields_at_boundary() -> None:
    after_preview = step(
        new(),
        Event(
            "served",
            task_kind="preview",
            service_key=12,
            now_ns=10,
            plot_pending=True,
            preview_continues=True,
        ),
    )[0]
    before = step(after_preview, Event("select", now_ns=100000009, plot_id=8, preview_id=4))[1]
    at = step(after_preview, Event("select", now_ns=100000010, plot_id=8, preview_id=4))[1]
    assert (
        after_preview.preview_deadline_ns == 100000010
        and before == Effects("dispatch", 4, "preview")
        and at == Effects("dispatch", 8, "plot")
    )


@claim
def playback_pin_serves_owner_or_its_receipt_only() -> None:
    pinned = step(new(), Event("pin", task_id=7))[0]
    owner = step(pinned, Event("select", playback_id=7, receipt_id=4, plot_id=9, preview_id=5))[1]
    receipt = step(pinned, Event("select", receipt_id=4, plot_id=9, preview_id=5))[1]
    assert owner == Effects("dispatch", 7, "playback") and receipt == Effects(
        "dispatch", 4, "receipt"
    )


@claim
def conflict_owner_blocks_equal_or_lower_priority_work() -> None:
    preview = WorkPriority("consistency", 2, preview_turn=True)
    plot = WorkPriority("plot", 9)
    assert (
        owner_action(plot, preview) == "block"
        and owner_action(WorkPriority("render", 1), preview) == "pause"
    )


@claim
def equal_priority_stack_turn_changes_only_for_last_owner() -> None:
    left = WorkPriority("consistency", 2)
    right = WorkPriority("consistency", 1)
    assert (
        owner_action(left, right, same_group=True, last_owner=True) == "pause"
        and owner_action(left, right, same_group=True, last_owner=False) == "block"
        and prefer_group_turn(
            left, right, same_group=True, last_candidate=True, last_incumbent=False
        )
    )


@claim
def frame_boundary_excludes_unrelated_ordinary_work() -> None:
    selection = step(
        new(),
        Event(
            "select", boundary=True, plot_id=8, interactive_plot_id=8, preview_id=4, fallback_id=9
        ),
    )[1]
    assert selection == Effects("dispatch", 4, "preview")


@claim
def render_can_preempt_preview_turn() -> None:
    render = WorkPriority("render", 2)
    preview = WorkPriority("consistency", 1, preview_turn=True)
    assert may_preempt(render, preview)


@claim
def ordinary_work_is_fenced_during_recovery() -> None:
    assert (
        not admitted("plot", "recovering")
        and not admitted("consistency", "recovering")
        and not admitted("bake", "recovering")
    )


@claim
def startup_admits_consistency_but_fences_interactive_work() -> None:
    assert (
        admitted("render", "starting")
        and admitted("lifecycle", "starting")
        and admitted("consistency", "starting")
        and not admitted("plot", "starting")
        and not admitted("bake", "starting")
    )


@claim
def render_is_admitted_during_recovery() -> None:
    assert admitted("render", "recovering")


@claim
def retry_delay_is_bounded() -> None:
    assert retry_delay_ms(1) == 200 and retry_delay_ms(10) == 3200


@claim
def capped_attempt_preserves_all_delays(attempt: int) -> None:
    assume(attempt >= 0)
    retry = next_retry_attempt(attempt)
    assert 1 <= retry and retry <= 5 and retry_delay_ms(retry) == retry_delay_ms(attempt + 1)


@claim
def replacement_preserves_service_until_withdrawn(first: int, replacement: int, fresh: int) -> None:
    assume(first < replacement)
    assume(replacement < fresh)
    original = service_identity(first, None)
    retained = service_identity(replacement, original)
    reopened = service_identity(fresh, None)
    assert original == first and retained == first and reopened == fresh and reopened != retained


@claim
def closed_admission_is_terminal(event: Event) -> None:
    closed = step(new(), Event("closed"))[0]
    assert step(closed, event) == (closed, Effects())


@claim
def changed_host_data_fences_admission(kind: str) -> None:
    assert not admitted(kind, "changing")


@claim
def direct_selection_is_phase_fenced() -> None:
    starting = step(new(), Event("starting"))[0]
    changing = step(new(), Event("changing"))[0]
    recovering = step(new(), Event("recovering"))[0]
    selection = Event("select", plot_id=7)
    assert (
        step(starting, selection)[1] == Effects()
        and step(changing, selection)[1] == Effects()
        and step(recovering, selection)[1] == Effects()
        and step(new(), selection)[1] == Effects("dispatch", 7, "plot")
    )


@claim
def render_selection_respects_phase_policy() -> None:
    starting = step(new(), Event("starting"))[0]
    changing = step(new(), Event("changing"))[0]
    recovering = step(new(), Event("recovering"))[0]
    selection = Event("select", mode="render", render_id=7)
    assert (
        step(starting, selection)[1] == Effects("dispatch", 7, "critical")
        and step(recovering, selection)[1] == Effects("dispatch", 7, "critical")
        and step(changing, selection)[1] == Effects()
    )


@claim
def startup_selection_dispatches_only_admitted_work() -> None:
    starting = step(new(), Event("starting"))[0]
    consistency = step(starting, Event("select", fallback_kind="consistency", fallback_id=4))[1]
    plot = step(starting, Event("select", fallback_kind="plot", fallback_id=5))[1]
    critical = step(starting, Event("select", critical_id=6))[1]
    assert (
        consistency == Effects("dispatch", 4, "fallback")
        and plot == Effects()
        and critical == Effects("dispatch", 6, "critical")
    )


@claim
def recovery_selection_dispatches_only_critical_work() -> None:
    recovering = step(new(), Event("recovering"))[0]
    critical = step(recovering, Event("select", critical_id=6))[1]
    ordinary = step(recovering, Event("select", plot_id=7))[1]
    assert critical == Effects("dispatch", 6, "critical") and ordinary == Effects()


@claim
def playback_capture_yields_to_ready_higher_work() -> None:
    capture = step(new(), Event("select", mode="playback_capture", playback_capture_id=7))[1]
    critical = step(
        new(), Event("select", mode="playback_capture", critical_id=1, playback_capture_id=7)
    )[1]
    frame = step(
        new(), Event("select", mode="playback_capture", frame_id=2, playback_capture_id=7)
    )[1]
    playback = step(
        new(), Event("select", mode="playback_capture", playback_id=3, playback_capture_id=7)
    )[1]
    receipt = step(
        new(), Event("select", mode="playback_capture", receipt_id=4, playback_capture_id=7)
    )[1]
    assert (
        capture == Effects("dispatch", 7, "playback")
        and critical == Effects()
        and frame == Effects()
        and playback == Effects()
        and receipt == Effects()
    )


@claim
def priority_policy_authorizes_only_higher_owner_pause() -> None:
    render = WorkPriority("render", 1)
    preview = WorkPriority("consistency", 2, preview_turn=True)
    plot = WorkPriority("plot", 3)
    pause = preempt_effect(render, preview, False, False, 2)
    block = preempt_effect(plot, preview, False, False, 2)
    assert (
        owner_action(render, preview) == "pause"
        and owner_action(plot, preview) == "block"
        and pause == Effects("pause", 2)
        and block == Effects()
    )


@claim
def promotion_never_redirects_a_pause_to_the_dependent_plot(
    plot_order: int,
    owner_id: int,
) -> None:
    render = WorkPriority("render", 1)
    owner = WorkPriority("consistency", plot_order, promoted=True)
    render_pause = preempt_effect(render, owner, False, False, owner_id)
    group_pause = preempt_effect(owner, owner, True, True, owner_id)
    assert render_pause == Effects("pause", owner_id) and group_pause == Effects("pause", owner_id)


@claim
def withdraw_and_failure_effects_authorize_cleanup() -> None:
    pinned = step(new(), Event("pin", task_id=7))[0]
    withdraw = step(pinned, Event("withdraw", service_key=4, task_id=7))
    failure = step(pinned, Event("failed", task_id=7))
    pause_failure = step(pinned, Event("pause_failed", task_id=7))
    assert (
        withdraw[0].playback_scope_id is None
        and withdraw[1] == Effects("remove_and_pause", 7)
        and failure[1] == Effects("pause_and_report", 7)
        and pause_failure[1] == Effects("report", 7)
    )


@claim
def settlement_and_resource_cleanup_require_effects() -> None:
    complete = step(new(), Event("settle", task_id=7, completed=True))[1]
    pending = step(new(), Event("settle", task_id=7, completed=False))[1]
    release = step(new(), Event("release", task_id=7, resource="gpu"))[1]
    assert (
        complete == Effects("remove_and_release", 7)
        and pending == Effects()
        and release == Effects("release_resource", 7, resource="gpu")
    )


@claim
def selection_has_exactly_one_target_or_no_effect(state: State, event: Event) -> None:
    assume(event.kind == "select")
    after, effect = step(state, event)
    assert after == state
    assert effect == Effects() or (
        effect.action == "dispatch"
        and effect.task_id is not None
        and effect.dispatch_kind
        in ("critical", "frame", "playback", "receipt", "plot", "preview", "fallback")
        and effect.resource is None
    )


@claim
def cleanup_targets_only_the_observed_task(state: State, event: Event) -> None:
    assume(
        event.kind
        in ("withdraw", "replace", "failed", "pause_failed", "settle", "release", "yield_preview")
    )
    effect = step(state, event)[1]
    assert effect == (
        Effects()
        if event.task_id is None or state.phase == "closed"
        else Effects("remove_and_pause", event.task_id)
        if event.kind == "withdraw"
        else Effects("pause", event.task_id)
        if event.kind == "replace"
        else Effects("pause_and_report", event.task_id)
        if event.kind == "failed"
        else Effects("report", event.task_id)
        if event.kind == "pause_failed"
        else Effects("remove_and_release", event.task_id)
        if event.kind == "settle" and event.completed
        else Effects("release_resource", event.task_id, resource=event.resource)
        if event.kind == "release" and event.resource is not None
        else Effects("yield_preview", event.task_id)
        if event.kind == "yield_preview" and event.another_preview
        else Effects()
    )


@claim
def replacement_ends_only_the_named_preview(state: State, event: Event) -> None:
    assume(state.phase != "closed" and event.kind == "replace")
    assume(state.preview_key is not None)
    after = step(state, event)[0]
    assert after.preview_key == (
        None if event.service_key == state.preview_key else state.preview_key
    )
    assert after.preview_deadline_ns == (
        None if event.service_key == state.preview_key else state.preview_deadline_ns
    )
    assert after.owed == (None if event.service_key == state.preview_key else state.owed)
    assert after.playback_scope_id == (
        None if event.task_id == state.playback_scope_id else state.playback_scope_id
    )


@claim
def close_effect_clears_scheduler_owners() -> None:
    closed = step(new(), Event("closed"))
    assert closed[0].phase == "closed" and closed[1] == Effects("clear_tasks")


@witness
def plot_and_preview_can_progress_while_writer_retires() -> None:
    choice = Event(
        "select", mode="alongside_retirement", plot_id=2, interactive_plot_id=2, preview_id=3
    )
    first = step(new(), choice)
    after = step(first[0], Event("served", task_kind="plot", service_key=3, interactive=True))[0]
    assert first[1] == Effects("dispatch", 2, "plot")
    assert step(after, choice)[1] == Effects("dispatch", 3, "preview")


@witness
def recovery_can_complete() -> None:
    started = step(new(), Event("recovering"))[0]
    assert step(started, Event("ready"))[0] == new()


@mutation(independent_service, detects=(retirement_cannot_lend_its_gpu,))
def admit_gpu_work_during_retirement(resource: bool) -> None:
    change(not resource, to=True)


@mutation(allows_cached_start, detects=(only_deferred_output_can_yield_a_cached_start,))
def share_after_failed_output(in_backoff: bool) -> None:
    change(not in_backoff, to=True)


@mutation(step, detects=(output_retry_preserves_turns_and_checks_the_live_plot,))
def starve_plot_during_output_retry(event: Event) -> None:
    change(event.task_kind in ("preview", "output_retry"), to=event.task_kind == "preview")


@mutation(precedes, detects=(render_precedes_plot,))
def ignore_class_order(candidate_rank: int, incumbent_rank: int) -> None:
    change(candidate_rank < incumbent_rank, to=True)


@mutation(_phase_admits, detects=(ordinary_work_is_fenced_during_recovery,))
def recovery_admits_bake(phase: str) -> None:
    change(phase == "ready", to=True)


@mutation(_choose, detects=(interactive_plot_yields_to_replaced_preview,))
def interactive_priority_cannot_bypass_preview(event: Event) -> None:
    change(event.interactive_plot_id is not None, to=False)


@mutation(_served, detects=(interactive_plot_owes_only_a_waiting_preview,))
def invent_waiting_preview(event: Event) -> None:
    change(
        event.task_kind == "plot" and event.service_key is not None, to=event.task_kind == "plot"
    )


@mutation(_choose, detects=(ordinary_plot_obeys_preview_deadline_and_yields_at_boundary,))
def preview_deadline_is_strictly_enforced(state: State, event: Event) -> None:
    change(event.now_ns >= state.preview_deadline_ns, to=False)


@mutation(
    _live_plot,
    detects=(
        only_the_offered_plot_may_share_preview,
        cached_dispatch_requires_the_live_interactive_offer,
    ),
)
def redirect_collection_to_a_replacement(event: Event) -> None:
    change(event.task_id == event.plot_id, to=True)


@mutation(_live_plot, detects=(only_the_offered_plot_may_share_preview,))
def collect_during_frame_reconciliation(event: Event) -> None:
    change(event.frame_id is None, to=True)


@mutation(step, detects=(cached_dispatch_requires_the_live_interactive_offer,))
def allow_idle_plot_on_refresh(event: Event) -> None:
    change(event.interactive, to=True)


@mutation(step, detects=(collected_plot_can_restart_once_before_next_preview,))
def skip_waiting_preview_on_cached_start(state: State) -> None:
    change(state.owed != "preview", to=True)


@mutation(step, detects=(closed_admission_is_terminal,))
def closed_state_cannot_be_bypassed(state: State) -> None:
    change(state.phase == "closed", to=False)


@mutation(_choose, detects=(direct_selection_is_phase_fenced,))
def direct_selection_cannot_skip_phase_gate(state: State) -> None:
    change(state.phase != "ready", to=False)


@mutation(_choose, detects=(playback_capture_yields_to_ready_higher_work,))
def playback_capture_cannot_skip_higher_work(event: Event) -> None:
    change(
        (
            event.critical_id is not None
            or event.frame_id is not None
            or event.playback_id is not None
            or event.receipt_id is not None
        ),
        to=False,
    )


@mutation(owner_action, detects=(priority_policy_authorizes_only_higher_owner_pause,))
def owner_pause_respects_priority(candidate: WorkPriority, owner: WorkPriority) -> None:
    change(may_preempt(candidate, owner), to=False)


@mutation(preempt_effect, detects=(promotion_never_redirects_a_pause_to_the_dependent_plot,))
def promotion_must_not_redirect_owner_pause(owner: WorkPriority, owner_id: int) -> None:
    change(owner_id, to=owner.order)


@mutation(prefer_group_turn, detects=(equal_priority_stack_turn_changes_only_for_last_owner,))
def group_turn_respects_last_owner(last_candidate: bool, last_incumbent: bool) -> None:
    change(last_candidate != last_incumbent, to=False)


@mutation(step, detects=(withdraw_and_failure_effects_authorize_cleanup,))
def withdrawal_requires_policy_effect(event: Event) -> None:
    change(event.kind == "withdraw", to=False)


@mutation(step, detects=(settlement_and_resource_cleanup_require_effects,))
def settlement_cannot_bypass_policy_effects(event: Event) -> None:
    change(event.kind == "settle", to=False)


@mutation(_dispatch, detects=(selection_has_exactly_one_target_or_no_effect,))
def dispatch_without_a_task(task_id: Optional[int]) -> None:
    change(task_id is None, to=False)


@mutation(step, detects=(cleanup_targets_only_the_observed_task,))
def yield_without_a_waiting_preview(event: Event) -> None:
    change(event.another_preview, to=True)


@mutation(step, detects=(replacement_ends_only_the_named_preview,))
def replace_unrelated_preview(event: Event, state: State) -> None:
    change(event.service_key == state.preview_key, to=True)


@mutation(step, detects=(close_effect_clears_scheduler_owners,))
def closed_phase_must_clear_scheduler_owners(event: Event) -> None:
    change(event.kind == "closed", to=False)
