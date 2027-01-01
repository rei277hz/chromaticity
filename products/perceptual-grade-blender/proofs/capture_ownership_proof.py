from invariant_spec import machine, claim, witness, assume, mutation, change
from src.policy.capture_ownership import State, Event, Effects, new, needs_cancel_retry, step


machine(State, Event, step, initializers=(new,))


@claim
def stale_owner_is_inert(state: State, event: Event) -> None:
    assume(not event.current)
    assert step(state, event) == (state, Effects())


@claim
def retired_owner_is_inert(state: State, event: Event) -> None:
    assume(state.phase == "retired")
    assert step(state, event) == (state, Effects())


@claim
def release_requires_physical_retirement(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert (effects.action == "release") == (
        event.current
        and event.kind == "retirement"
        and event.retired
        and state.phase in ("cancelling", "retry_cancel", "settling", "failed")
    )
    assert (after.phase == "retired") == (effects.action == "release" or state.phase == "retired")


@claim
def receipt_waits_for_retirement(state: State, event: Event) -> None:
    assume(state.phase in ("running", "cancelling"))
    assume(event.current and event.kind == "receipt")
    assert step(state, event) == (
        State("failed") if event.failed and state.phase == "running" else State("settling"),
        Effects("inspect"),
    )


@claim
def pending_retirement_rechecks_without_advancing(state: State, event: Event) -> None:
    assume(event.current and event.kind == "turn")
    assume(
        state.phase in ("settling", "failed")
        or state.phase == "cancelling"
        and not event.accept_result
    )
    assert step(state, event) == (state, Effects("inspect"))


@claim
def failed_cancellation_retries(state: State) -> None:
    failed, first = step(State("cancelling"), Event("cancel_failed", True))
    retry, second = step(failed, Event("turn", True))
    assert needs_cancel_retry(state) == (state.phase == "retry_cancel")
    assert needs_cancel_retry(failed) and not needs_cancel_retry(retry)
    assert first == Effects()
    assert retry == State("cancelling") and second == Effects("cancel_and_inspect")


@claim
def pause_preserves_ownership(state: State, event: Event) -> None:
    assume(event.current and event.kind == "pause")
    assert step(state, event) == (
        (State("cancelling"), Effects("cancel")) if state.phase == "running" else (state, Effects())
    )


@claim
def shutdown_only_checks_retirement(state: State, event: Event) -> None:
    assume(event.current and event.kind == "shutdown" and state.phase != "retired")
    assert step(state, event) == (State("settling"), Effects("inspect"))


@claim
def advance_requires_running_or_cooperative_owner(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert (effects.action == "advance") == (
        event.current
        and event.kind == "turn"
        and (state.phase == "running" or state.phase == "cancelling" and event.accept_result)
    )
    assert effects.action != "advance" or (after == state and effects == Effects("advance"))


@claim
def failed_poll_cancels_live_worker(state: State, event: Event) -> None:
    assume(event.current and event.kind == "retirement" and not event.retired)
    assert step(state, event) == (
        (State("cancelling"), Effects("cancel")) if state.phase == "failed" else (state, Effects())
    )


@witness
def failed_poll_then_retirement() -> None:
    running, poll = step(new(), Event("turn", True))
    failed, check = step(running, Event("receipt", True, failed=True))
    pending, hold = step(failed, Event("retirement", True))
    waiting, retry = step(pending, Event("turn", True))
    done, cleanup = step(waiting, Event("retirement", True, retired=True))
    assert poll.action == "advance" and check.action == "inspect"
    assert hold.action == "cancel" and retry.action == "inspect"
    assert cleanup.action == "release" and done.phase == "retired"


@witness
def interrupted_capture_retries_cancel() -> None:
    paused, cancel = step(new(), Event("pause", True))
    blocked, hold = step(paused, Event("cancel_failed", True))
    waiting, retry = step(blocked, Event("turn", True))
    done, cleanup = step(waiting, Event("retirement", True, retired=True))
    assert cancel.action == "cancel" and hold == Effects() and retry.action == "cancel_and_inspect"
    assert cleanup.action == "release" and done.phase == "retired"


@mutation(step, detects=(stale_owner_is_inert,))
def release_stale_owner(event: Event) -> None:
    change(not event.current, to=False)


@mutation(step, detects=(release_requires_physical_retirement,))
def release_without_retirement(event: Event) -> None:
    change(event.retired, to=True)


@mutation(step, detects=(failed_cancellation_retries,))
def abandon_failed_cancellation() -> None:
    change(Effects("cancel_and_inspect"), to=Effects("inspect"))


@mutation(step, detects=(failed_poll_cancels_live_worker,))
def ignore_failed_poll(state: State) -> None:
    change(state.phase == "failed", to=False)


@claim
def capture_phases_are_distinguishable(first: State, second: State) -> None:
    assume(first.phase != second.phase)
    turn = Event("turn", True)
    cooperative = Event("turn", True, accept_result=True)
    live = Event("retirement", True)
    turn_differs = step(first, turn)[1] != step(second, turn)[1]
    cooperative_differs = step(first, cooperative)[1] != step(second, cooperative)[1]
    live_differs = step(first, live)[1] != step(second, live)[1]
    assert turn_differs or cooperative_differs or live_differs
