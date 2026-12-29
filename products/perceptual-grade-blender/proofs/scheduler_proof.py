from invariant_spec import machine, contract, requires, claim, witness, mutation, change
from src.policy.scheduler import (
    WorkPriority,
    precedes,
    may_preempt,
    retry_delay_ms,
    State,
    Event,
    Effects,
    owner_action,
    prefer_group_turn,
    _choose,
    preempt_effect,
    new,
    _phase_admits,
    step,
    admitted,
)


machine(State, Event, step, initializers=(new,))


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
def interactive_plot_yields_to_replaced_preview() -> None:
    plot = step(new(), Event("select", interactive_plot_id=8, preview_id=4, plot_id=8))[1]
    served_plot = step(
        new(),
        Event("served", task_kind="plot", service_key=12, preview_pending=True, interactive=True),
    )[0]
    preview = step(served_plot, Event("select", plot_id=9, interactive_plot_id=9, preview_id=5))[1]
    assert plot.dispatch_id == 8 and served_plot.owed == "preview" and preview.dispatch_id == 5


@claim
def continuous_interactive_drag_alternates_across_same_preview() -> None:
    after_plot = step(
        new(),
        Event("served", task_kind="plot", service_key=12, preview_pending=True, interactive=True),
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
        preview_choice.dispatch_id == 4
        and after_preview.owed == "plot"
        and next_choice.dispatch_id == 9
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
        and before.dispatch_id == 4
        and at.dispatch_id == 8
    )


@claim
def playback_pin_serves_owner_or_its_receipt_only() -> None:
    pinned = step(new(), Event("pin", task_id=7))[0]
    owner = step(pinned, Event("select", playback_id=7, receipt_id=4, plot_id=9, preview_id=5))[1]
    receipt = step(pinned, Event("select", receipt_id=4, plot_id=9, preview_id=5))[1]
    assert (
        owner.dispatch_id == 7
        and owner.dispatch_kind == "playback"
        and receipt.dispatch_id == 4
        and receipt.dispatch_kind == "receipt"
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
    assert selection.dispatch_id == 4 and selection.dispatch_kind == "preview"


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
        step(starting, selection)[1].dispatch_id is None
        and step(changing, selection)[1].dispatch_id is None
        and step(recovering, selection)[1].dispatch_id is None
        and step(new(), selection)[1].dispatch_id == 7
    )


@claim
def render_selection_respects_phase_policy() -> None:
    starting = step(new(), Event("starting"))[0]
    changing = step(new(), Event("changing"))[0]
    recovering = step(new(), Event("recovering"))[0]
    selection = Event("select", mode="render", render_id=7)
    assert (
        step(starting, selection)[1].dispatch_id == 7
        and step(recovering, selection)[1].dispatch_id == 7
        and step(changing, selection)[1].dispatch_id is None
    )


@claim
def startup_selection_dispatches_only_admitted_work() -> None:
    starting = step(new(), Event("starting"))[0]
    consistency = step(starting, Event("select", fallback_kind="consistency", fallback_id=4))[1]
    plot = step(starting, Event("select", fallback_kind="plot", fallback_id=5))[1]
    critical = step(starting, Event("select", critical_id=6))[1]
    assert consistency.dispatch_id == 4 and plot.dispatch_id is None and critical.dispatch_id == 6


@claim
def recovery_selection_dispatches_only_critical_work() -> None:
    recovering = step(new(), Event("recovering"))[0]
    critical = step(recovering, Event("select", critical_id=6))[1]
    ordinary = step(recovering, Event("select", plot_id=7))[1]
    assert critical.dispatch_id == 6 and ordinary.dispatch_id is None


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
        capture.dispatch_id == 7
        and critical.dispatch_id is None
        and frame.dispatch_id is None
        and playback.dispatch_id is None
        and receipt.dispatch_id is None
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
        and pause.pause_id == 2
        and block.pause_id is None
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
    assert render_pause.pause_id == owner_id and group_pause.pause_id == owner_id


@claim
def withdraw_and_failure_effects_authorize_cleanup() -> None:
    pinned = step(new(), Event("pin", task_id=7))[0]
    withdraw = step(pinned, Event("withdraw", service_key=4, task_id=7))
    failure = step(pinned, Event("failed", task_id=7))
    pause_failure = step(pinned, Event("pause_failed", task_id=7))
    assert (
        withdraw[0].playback_scope_id is None
        and withdraw[1].pause_id == 7
        and withdraw[1].remove_task_id == 7
        and failure[1].pause_id == 7
        and failure[1].report_id == 7
        and pause_failure[1].report_id == 7
        and pause_failure[1].pause_id is None
    )


@claim
def settlement_and_resource_cleanup_require_effects() -> None:
    complete = step(new(), Event("settle", task_id=7, completed=True))[1]
    pending = step(new(), Event("settle", task_id=7, completed=False))[1]
    release = step(new(), Event("release", task_id=7, resource="gpu"))[1]
    assert (
        complete.remove_task_id == 7
        and complete.release_task_id == 7
        and pending.remove_task_id is None
        and pending.release_task_id is None
        and release.release_resource_id == 7
        and release.release_resource == "gpu"
    )


@claim
def close_effect_clears_scheduler_owners() -> None:
    closed = step(new(), Event("closed"))
    assert closed[0].phase == "closed" and closed[1].clear_tasks


@witness
def recovery_can_complete() -> None:
    started = step(new(), Event("recovering"))[0]
    assert step(started, Event("ready"))[0] == new()


@mutation(precedes, detects=(render_precedes_plot,))
def ignore_class_order(candidate_rank: int, incumbent_rank: int) -> None:
    change(candidate_rank < incumbent_rank, to=True)


@mutation(_phase_admits, detects=(ordinary_work_is_fenced_during_recovery,))
def recovery_admits_bake(phase: str) -> None:
    change(phase == "ready", to=True)


@mutation(_choose, detects=(interactive_plot_yields_to_replaced_preview,))
def interactive_priority_cannot_bypass_preview(event: Event) -> None:
    change(event.interactive_plot_id is not None, to=False)


@mutation(_choose, detects=(ordinary_plot_obeys_preview_deadline_and_yields_at_boundary,))
def preview_deadline_is_strictly_enforced(state: State, event: Event) -> None:
    change(event.now_ns >= state.preview_deadline_ns, to=False)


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


@mutation(step, detects=(close_effect_clears_scheduler_owners,))
def closed_phase_must_clear_scheduler_owners(event: Event) -> None:
    change(event.kind == "closed", to=False)
