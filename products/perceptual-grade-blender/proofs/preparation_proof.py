from typing import Literal

from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.policy.preparation import (
    State,
    Event,
    Effects,
    new,
    serial_admission,
    step,
    stage_receipt,
    collect_slot,
    successor,
    publication_allowed,
    evaluation_depth,
    frame_action,
    recipient,
)


machine(State, Event, step, initializers=(new,))


@contract(new)
def new_contract(result: State) -> None:
    ensures(result.desired_signature is None and result.running_signature is None)


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    ensures(
        result[0].desired_signature
        == (event.signature if event.kind == "request" else state.desired_signature)
    )
    ensures(
        result[0].running_signature
        == (
            (event.signature if state.running_signature is None else state.running_signature)
            if event.kind == "request"
            else (
                state.running_signature
                if event.kind == "preparation_preview"
                or event.signature is None
                or event.signature != state.running_signature
                else (
                    state.desired_signature
                    if event.kind == "preparation_withdrawn"
                    or state.desired_signature != event.signature
                    else None
                )
            )
        )
    )
    ensures(
        result[1].prepare_signature
        == (
            event.signature
            if event.kind == "request" and state.running_signature is None
            else (
                state.desired_signature
                if (
                    event.kind == "preparation_withdrawn"
                    or event.kind == "preparation_result"
                    and state.desired_signature != event.signature
                )
                and event.signature is not None
                and event.signature == state.running_signature
                else None
            )
        )
    )
    ensures(
        result[1].preview_signature
        == (
            event.signature
            if event.kind == "preparation_preview"
            and event.signature is not None
            and event.signature == state.running_signature
            and event.error is None
            else None
        )
    )
    ensures(
        result[1].result_signature
        == (
            event.signature
            if event.kind == "preparation_result"
            and event.signature is not None
            and event.signature == state.running_signature
            and state.desired_signature is not None
            and (event.error is None or event.signature == state.desired_signature)
            else None
        )
    )
    ensures(result[1].error == (event.error if result[1].result_signature is not None else None))
    ensures(
        result[1].prepare_signature is None
        or result[1].prepare_signature == result[0].running_signature
    )


@claim
def serial_worker_only_starts_for_live_demand(demanded: bool) -> None:
    assert (serial_admission(demanded) == "prepare") == demanded
    assert (serial_admission(demanded) == "withdrawn") == (not demanded)


@claim
def clean_withdrawal_restarts_latest_demand_even_if_equal(state: State) -> None:
    assume(state.running_signature is not None)
    out = step(state, Event("preparation_withdrawn", state.running_signature))
    assert out == (
        State(state.desired_signature, state.desired_signature),
        Effects(prepare_signature=state.desired_signature),
    )


@claim
def idle_request_starts_preparation() -> None:
    updated = step(new(), Event("request", "a"))
    assert (
        updated[0] == State("a", "a")
        and updated[1].prepare_signature == "a"
        and updated[1].preview_signature is None
        and updated[1].result_signature is None
    )


@claim
def running_request_only_replaces_latest_demand() -> None:
    first = step(new(), Event("request", "a"))
    second = step(first[0], Event("request", "b"))
    assert second[0] == State("b", "a") and second[1] == Effects()


@claim
def preview_receipt_keeps_worker_occupied() -> None:
    started = step(new(), Event("request", "a"))
    queued = step(started[0], Event("request", "b"))
    preview = step(queued[0], Event("preparation_preview", "a"))
    assert (
        preview[0] == queued[0]
        and preview[1].preview_signature == "a"
        and preview[1].prepare_signature is None
        and preview[1].result_signature is None
    )


@claim
def final_receipt_starts_latest_successor() -> None:
    started = step(new(), Event("request", "a"))
    queued_b = step(started[0], Event("request", "b"))
    queued_c = step(queued_b[0], Event("request", "c"))
    final = step(queued_c[0], Event("preparation_result", "a"))
    assert (
        final[0] == State("c", "c")
        and final[1].prepare_signature == "c"
        and final[1].result_signature == "a"
    )


@claim
def current_final_receipt_does_not_restart() -> None:
    started = step(new(), Event("request", "a"))
    final = step(started[0], Event("preparation_result", "a"))
    assert (
        final[0] == State("a", None)
        and final[1].prepare_signature is None
        and final[1].result_signature == "a"
    )


@claim
def obsolete_failure_does_not_publish_error() -> None:
    started = step(new(), Event("request", "a"))
    queued = step(started[0], Event("request", "b"))
    final = step(queued[0], Event("preparation_result", "a", "failed"))
    assert (
        final[0] == State("b", "b")
        and final[1].prepare_signature == "b"
        and final[1].result_signature is None
        and final[1].error is None
    )


@claim
def unmatched_receipt_is_ignored() -> None:
    started = step(new(), Event("request", "a"))
    preview = step(started[0], Event("preparation_preview", "b"))
    final = step(started[0], Event("preparation_result", "b"))
    assert preview == (started[0], Effects()) and final == (started[0], Effects())


@witness
def preview_does_not_consume_latest_queued_request() -> None:
    started = step(new(), Event("request", "a"))
    latest_b = step(started[0], Event("request", "b"))
    latest_c = step(latest_b[0], Event("request", "c"))
    preview = step(latest_c[0], Event("preparation_preview", "a"))
    final = step(preview[0], Event("preparation_result", "a"))
    assert (
        preview[0].running_signature == "a"
        and preview[1].preview_signature == "a"
        and preview[1].prepare_signature is None
        and final[1].prepare_signature == "c"
    )


@mutation(step, detects=(clean_withdrawal_restarts_latest_demand_even_if_equal,))
def withdrawn_request_loses_returning_demand(event: Event) -> None:
    change(event.kind == "preparation_withdrawn", to=False)


@mutation(serial_admission, detects=(serial_worker_only_starts_for_live_demand,))
def run_undemanded_work(demanded: bool) -> None:
    change(demanded, to=True)


@claim
def full_result_survives_preview_in_both_queues(progressive: bool) -> None:
    first = stage_receipt(False, False, False, False)
    coordinator = stage_receipt(True, first == "success", True, False)
    selected = collect_slot(True, False, coordinator is not None, progressive)
    host = stage_receipt(True, selected == "success", True, False)
    assert coordinator is None and selected == "success" and host is None


@claim
def failure_outranks_every_preview(progressive: bool, preview: bool) -> None:
    slot = stage_receipt(True, True, preview, True)
    assert slot == "error"
    assert collect_slot(True, slot == "error", preview, progressive) == "error"


@claim
def detached_or_withdrawn_preview_never_publishes(progressive: bool, failed: bool) -> None:
    assert collect_slot(False, failed, True, progressive) is None
    assert collect_slot(True, False, True, False) is None


@claim
def successor_waits_for_frame_and_receipt(
    scheduled: bool,
    running: bool,
    pending: bool,
    frame: bool,
    current: bool,
    busy: bool,
    analysis: bool,
) -> None:
    action = successor(scheduled, running, pending, frame, current, busy, analysis)
    assert (action == "start") == (
        scheduled and not (running or pending or frame or current or busy or analysis)
    )
    assert (action == "withdraw") == (scheduled and current and not (running or pending or frame))


@claim
def nested_evaluation_keeps_publication_fenced(depth: int) -> None:
    assume(depth >= 0)
    assert evaluation_depth(evaluation_depth(depth, True), False) == depth
    assert evaluation_depth(depth, False) >= 0
    assert depth <= 1 or not publication_allowed(evaluation_depth(depth, False) > 0, False)


@claim
def frame_release_requires_grade_and_bake(
    current: bool,
    changing: bool,
    phase: Literal["pending", "observe", "refresh", "bake"],
    outcome: Literal["ready", "deferred", "failed", "gone"],
) -> None:
    action = frame_action(current, changing, phase, outcome)
    admitted = current and not changing and outcome == "ready"
    assert (action is None) == (not current)
    assert (action == "release") == (
        (current and outcome == "gone") or (admitted and phase == "bake")
    )
    assert (action == "protect") == (
        current and not changing and outcome == "failed" and (phase == "refresh" or phase == "bake")
    )
    assert (action == "observe") == (admitted and phase == "pending")
    assert (action == "refresh") == (admitted and phase == "observe")
    assert (action == "bake") == (admitted and phase == "refresh")
    assert not current or outcome != "deferred" or action == "retry"


@claim
def replacement_frame_survives_earlier_receipts() -> None:
    assert frame_action(True, False, "pending", "ready") == "observe"
    assert frame_action(True, False, "observe", "ready") == "refresh"
    assert frame_action(False, False, "refresh", "ready") is None
    assert frame_action(True, False, "refresh", "ready") == "bake"
    assert frame_action(True, False, "bake", "deferred") == "retry"
    assert frame_action(True, False, "bake", "failed") == "protect"
    assert frame_action(False, False, "bake", "failed") is None
    assert frame_action(False, False, "bake", "ready") is None
    assert not publication_allowed(False, True)


@mutation(frame_action, detects=(frame_release_requires_grade_and_bake,))
def forget_failed_frame(outcome: Literal["ready", "deferred", "failed", "gone"]) -> None:
    change(outcome == "failed", to=False)


@claim
def unobserved_frame_fences_publication(changing: bool, queued: bool) -> None:
    assert publication_allowed(changing, queued) == (not changing and not queued)


@mutation(stage_receipt, detects=(full_result_survives_preview_in_both_queues,))
def downgrade_pending_result(same_input: bool, full: bool, preview: bool) -> None:
    change(same_input and full and preview, to=False)


@mutation(successor, detects=(successor_waits_for_frame_and_receipt,))
def overtake_queued_publication(
    scheduled: bool, running: bool, awaiting_publication: bool, frame_pending: bool
) -> None:
    change(
        not scheduled or running or awaiting_publication or frame_pending,
        to=not scheduled or running or frame_pending,
    )


@claim
def only_the_live_recipient_can_apply(
    live: bool, same: bool, current: bool, preview: bool, failed: bool
) -> None:
    action = recipient(live, same, current, preview, failed)
    assert (action == "apply") == (live and same and (current or (preview and not failed)))
    assert (action == "retry") == (live and not same and (current or (preview and not failed)))
    assert not (failed and not current) or action is None


@mutation(recipient, detects=(only_the_live_recipient_can_apply,))
def overwrite_reentrant_edit(same_state: bool) -> None:
    change(not same_state, to=False)
