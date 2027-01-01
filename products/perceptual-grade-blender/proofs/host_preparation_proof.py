from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.policy.host_preparation import (
    State,
    Event,
    Effects,
    Retirement,
    retirement,
    new,
    retiring,
    _queue,
    _retirement,
    step,
)


machine(State, Event, step, initializers=(new,))


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State("new"))


@claim
def withdraw_only_undemanded_work_without_backend_failure(state: State, event: Event) -> None:
    out = step(state, event)
    assert (out[1].complete == "withdrawn") == (
        event.admitted
        and not event.demanded
        and (
            state.phase == "interrupted"
            and event.kind == "closed"
            and event.current
            or not event.blocked
            and (
                state.phase == "new"
                and event.kind == "submit"
                or state.phase == "queued"
                and event.kind == "reconcile"
            )
        )
    )


@claim
def retirement_poll_preserves_failure_delivery(
    state: State,
    admitted: bool,
    demanded: bool,
) -> None:
    poll = retirement(state, admitted, demanded)
    assert poll == (
        Retirement(200, False)
        if state.phase == "blocked"
        else (
            Retirement(10, True)
            if state.phase in ("running", "previewed", "cancelling")
            and (not admitted or not demanded)
            else Retirement()
        )
    )


@claim
def yielded_lane_checks_blocked_ownership(state: State) -> None:
    assert retiring(state) == (state.phase in ("cancelling", "blocked"))


@claim
def claim_requires_selected_live_demand(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action != "claim" or (
        state.phase == "queued"
        and event.kind == "select"
        and event.selected
        and event.available
        and event.admitted
        and event.demanded
        and not event.blocked
        and out[0].phase == "running"
    )


@claim
def blocked_writer_rejects_waiters(state: State, event: Event) -> None:
    assume(event.blocked)
    assume(
        (state.phase == "new" and event.kind == "submit")
        or (state.phase == "queued" and event.kind == "reconcile")
    )
    out = step(state, event)
    assert out == (State("retired"), Effects(complete="failure"))


@claim
def stale_owner_events_are_inert(state: State, event: Event) -> None:
    assume(state.phase not in ("new", "queued"))
    assume(not event.current)
    out = step(state, event)
    assert out == (state, Effects())


@claim
def poll_requires_live_owner(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action not in ("poll", "cancel_and_poll") or (
        event.current
        and event.kind == "turn"
        and state.phase in ("running", "previewed", "cancelling")
    )


@claim
def preview_requires_progressive_active_writer(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action != "preview" or (
        state.phase == "running"
        and event.kind == "preview"
        and event.progressive
        and event.admitted
        and event.current
        and out[0].phase == "previewed"
    )


@claim
def shared_preview_is_not_cancelled(state: State, event: Event) -> None:
    assume(state.phase == "previewed")
    assume(
        event.kind == "turn"
        and event.current
        and event.demanded
        and event.admitted
        and not event.preempt
    )
    out = step(state, event)
    assert out == (state, Effects("poll"))


@claim
def cooperative_cancellation_is_sent_once(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action not in ("cancel", "cancel_and_poll") or (
        state.phase in ("running", "previewed")
        and event.current
        and event.cancellable
        and out[0].phase == "cancelling"
        and out[1].action not in ("release", "release_and_requeue")
    )


@claim
def superseded_preview_retires_before_replacement(state: State, event: Event) -> None:
    assume(state.phase == "previewed")
    assume(event.kind == "turn" and event.current and not event.demanded)
    out = step(state, event)
    assert out == (
        (State("cancelling"), Effects("cancel_and_poll"))
        if event.cancellable
        else (State("interrupted"), Effects("close"))
    )


@claim
def release_requires_confirmed_retirement(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action not in ("release", "release_and_requeue") or (
        event.current
        and event.kind == "closed"
        and state.phase in ("finishing", "interrupted", "failing", "blocked")
    )


@claim
def failed_close_retains_ownership(state: State, event: Event) -> None:
    assume(state.phase in ("finishing", "interrupted", "failing"))
    assume(event.current and event.kind == "close_failed")
    out = step(state, event)
    assert out == (State("blocked"), Effects(complete="failure"))


@claim
def blocked_writer_only_retries_retirement(state: State, event: Event) -> None:
    assume(state.phase == "blocked")
    out = step(state, event)
    assert out == (
        (State("retired"), Effects("release"))
        if event.current and event.kind == "closed"
        else (state, Effects("close" if event.current and event.kind == "turn" else None))
    )


@claim
def resume_requires_live_demand_and_retirement(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].action not in ("enqueue", "release_and_requeue") or (
        (
            state.phase == "new"
            and event.kind == "submit"
            and not event.blocked
            or state.phase == "interrupted"
            and event.current
            and event.kind == "closed"
            and out[1].action == "release_and_requeue"
        )
        and event.admitted
        and event.demanded
        and out[0].phase == "queued"
    )


@claim
def only_retired_full_results_can_succeed(state: State, event: Event) -> None:
    out = step(state, event)
    assert out[1].complete != "result" or (
        event.current
        and event.admitted
        and event.kind == "closed"
        and state.phase == "finishing"
        and out[1].action == "release"
    )


@claim
def full_result_wins_cancellation_race(state: State, event: Event) -> None:
    assume(state.phase == "cancelling")
    assume(event.current and event.kind == "full")
    out = step(state, event)
    assert out == (State("finishing"), Effects("close"))


@claim
def no_reuse_after_retirement(state: State, event: Event) -> None:
    assume(state.phase == "retired")
    out = step(state, event)
    assert out == (state, Effects())


@witness
def returning_demand_resumes_after_cancellation() -> None:
    submit = step(new(), Event("submit", admitted=True, demanded=True))
    claim_result = step(
        submit[0], Event("select", admitted=True, demanded=True, available=True, selected=True)
    )
    preview = step(claim_result[0], Event("preview", current=True, admitted=True, progressive=True))
    cancel = step(preview[0], Event("turn", current=True, admitted=True, cancellable=True))
    ack = step(cancel[0], Event("cancelled", current=True))
    resume = step(ack[0], Event("closed", current=True, admitted=True, demanded=True))
    assert (
        claim_result[1].action == "claim"
        and preview[1].action == "preview"
        and cancel[1].action == "cancel_and_poll"
        and ack[1].action == "close"
        and resume == (State("queued"), Effects("release_and_requeue"))
    )


@witness
def blocked_owner_released_without_second_completion() -> None:
    submit = step(new(), Event("submit", admitted=True, demanded=True))
    claim_result = step(
        submit[0], Event("select", admitted=True, demanded=True, available=True, selected=True)
    )
    preview = step(claim_result[0], Event("preview", current=True, admitted=True, progressive=True))
    cancel = step(preview[0], Event("turn", current=True, admitted=True, cancellable=True))
    full = step(cancel[0], Event("full", current=True))
    failed = step(full[0], Event("close_failed", current=True))
    retry = step(failed[0], Event("turn", current=True))
    retired = step(retry[0], Event("closed", current=True))
    assert (
        full[1].action == "close"
        and failed[1].complete == "failure"
        and retry[1].action == "close"
        and retired == (State("retired"), Effects("release"))
    )


@mutation(retirement, detects=(retirement_poll_preserves_failure_delivery,))
def blocked_owner_starves_failure_delivery() -> None:
    change(Retirement(200), to=Retirement(200, True))


@mutation(_queue, detects=(claim_requires_selected_live_demand,))
def claim_unselected_work(event: Event) -> None:
    change(event.selected, to=True)


@mutation(_retirement, detects=(failed_close_retains_ownership,))
def release_on_failed_close() -> None:
    change(Effects(complete="failure"), to=Effects("release", complete="failure"))


@mutation(_retirement, detects=(resume_requires_live_demand_and_retirement,))
def resume_without_demand(event: Event) -> None:
    change(event.demanded, to=True)


@claim
def writer_phases_are_distinguishable(first: State, second: State) -> None:
    assume(first.phase != second.phase)
    submit = Event("submit", admitted=True, demanded=True)
    select = Event("select", admitted=True, demanded=True, available=True, selected=True)
    turn = Event("turn", current=True)
    preview = Event("preview", current=True, admitted=True, progressive=True)
    closed = Event("closed", current=True, admitted=True, demanded=True)
    submit_differs = step(first, submit)[1] != step(second, submit)[1]
    select_differs = step(first, select)[1] != step(second, select)[1]
    turn_differs = step(first, turn)[1] != step(second, turn)[1]
    preview_differs = step(first, preview)[1] != step(second, preview)[1]
    closed_differs = step(first, closed)[1] != step(second, closed)[1]
    assert submit_differs or select_differs or turn_differs or preview_differs or closed_differs
