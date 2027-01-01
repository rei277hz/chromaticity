from typing import Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    ensures,
    claim,
    assume,
    mutation,
    change,
)
from src.policy.helper import (
    State,
    Event,
    Effects,
    Action,
    new,
    admitting,
    active_id,
    close_problem,
    _shutdown,
    _cancelled,
    successor,
    dispatch_allowed,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def ready_has_passed_probe(state: State) -> bool:
    return state.phase != "ready" or (
        state.owner_role in (None, "work") and not state.close_requested
    )


@invariant
def starting_has_queued_probe(state: State) -> bool:
    return state.phase != "starting" or (
        state.owner_id is not None
        and state.owner_role == "queued_probe"
        and not state.close_requested
    )


@invariant
def probing_occupies_slot(state: State) -> bool:
    return state.phase != "probing" or (
        state.owner_id is not None
        and state.owner_role == "active_probe"
        and not state.close_requested
    )


@invariant
def at_most_one_owned_job_identity(state: State) -> bool:
    return (
        state.owner_id is None
        and state.owner_role is None
        or state.owner_id is not None
        and state.owner_role in ("queued_probe", "active_probe", "work")
    )


@invariant
def retired_work_has_no_ids(state: State) -> bool:
    return state.phase not in ("stopped", "retiring", "failed", "closed") or (
        state.owner_id is None and state.owner_role is None
    )


@invariant
def closed_requested(state: State) -> bool:
    return state.phase != "closed" or state.close_requested


@invariant
def running_phases_have_no_error(state: State) -> bool:
    return state.phase not in ("starting", "probing", "ready") or state.error is None


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State("stopped", None, None, None))


@claim
def ready_requires_successful_probe(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert (
        out[0].phase != "ready"
        or state.phase == "ready"
        or (
            state.phase == "probing"
            and event.kind == "probe_result"
            and event.success
            and event.job_id == state.owner_id
            and state.owner_role == "active_probe"
        )
    )


@claim
def cancelled_probe_withdraws_startup() -> None:
    out = step(
        State("probing", 7, "active_probe", None), Event("cancelled", job_id=7, transport="channel")
    )
    assert (
        out[0].phase == "stopping"
        and out[0].close_requested
        and active_id(out[0]) == 7
        and out[1].actions == (Action("deadline", stage="stopping"), Action("send_shutdown"))
    )


@claim
def cancel_before_hello_waits_for_exit() -> None:
    out = step(State("starting", 7, "queued_probe", None), Event("cancel", job_id=7))
    assert (
        out[0].phase == "terminating"
        and out[0].owner_id == 7
        and out[0].owner_role == "queued_probe"
        and active_id(out[0]) is None
        and out[0].close_requested
        and out[1].actions == (Action("deadline", stage="terminating"), Action("terminate"))
    )


@claim
def queued_probe_has_no_active_receipt_until_hello(job: int, event: Event) -> None:
    starting = step(new(), Event("launch", job_id=job))[0]
    stopping = step(starting, Event("cancel", job_id=job, transport="channel"))[0]
    after = step(stopping, event)[0]
    assert (
        active_id(starting) is None
        and active_id(stopping) is None
        and active_id(after) is None
        and not dispatch_allowed(after, job, True)
    )


@claim
def late_probe_success_cannot_revive_cancelled_helper() -> None:
    late = step(
        State("stopping", 7, "active_probe", None, True),
        Event("probe_result", job_id=7, success=True),
    )
    assert late == (State("stopping", 7, "active_probe", None, True), Effects())


@claim
def stale_job_receipt_is_ignored(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(event.kind == "result")
    assume(state.phase == "ready")
    assume(state.owner_id is not None)
    assume(event.job_id is not None)
    assume(event.job_id != state.owner_id)
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def terminal_poll_never_touches_transport(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("retiring", "failed", "closed"))
    assume(event.kind == "poll")
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def shutdown_does_not_cleanup_live_process() -> None:
    out = step(State("ready", 8, "work", None), Event("shutdown", transport="channel"))
    assert out[0].phase == "stopping" and out[1].actions == (
        Action("deadline", stage="stopping"),
        Action("send_shutdown"),
    )


@claim
def exit_authorizes_failure_and_cleanup() -> None:
    out = step(
        State("terminating", 8, "work", "original"), Event("exited", error="later", exit_code=23)
    )
    assert out[0] == State("retiring", None, None, "original") and out[1].actions == (
        Action("clear_deadline"),
        Action("publish_failure", 8, "original"),
        Action("fail_queued", error="original"),
        Action("cleanup"),
    )


@claim
def cleanup_failure_retains_owner_and_error() -> None:
    out = step(State("retiring", None, None, "original"), Event("cleanup_result", error="cleanup"))
    assert out == (State("retiring", None, None, "original"), Effects())


@claim
def shutdown_fences_admission(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    out = step(state, Event("shutdown", transport="channel"))
    assert not admitting(out[0]) and out[0].close_requested


@claim
def cancel_request_retains_active_slot() -> None:
    out = step(State("ready", 8, "work", None), Event("cancel", job_id=8))
    assert out[0] == State("ready", 8, "work", None) and out[1].actions == (
        Action("send_cancel", 8),
    )


@claim
def cancel_acknowledgement_dispatches_successor() -> None:
    out = step(State("ready", 8, "work", None), Event("cancelled", job_id=8, next_id=9))
    assert active_id(out[0]) == 9 and out[1].actions == (
        Action("publish_cancelled", 8),
        Action("dispatch", 9),
    )


@claim
def stale_stage_timeout_has_no_effects(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(event.kind == "timeout")
    assume(event.stage != state.phase)
    assume(running_phases_have_no_error(state))
    out = step(state, event)
    assert out == (state, Effects())


@claim
def stopping_timeout_requests_termination() -> None:
    out = step(State("stopping", 8, "work", None, True), Event("timeout", stage="stopping"))
    assert (
        out[0].phase == "terminating"
        and active_id(out[0]) == 8
        and out[1].actions == (Action("deadline", stage="terminating"), Action("terminate"))
    )


@claim
def terminating_timeout_requests_kill() -> None:
    out = step(
        State("terminating", 8, "work", "failed", True), Event("timeout", stage="terminating")
    )
    assert (
        out[0].phase == "killing"
        and active_id(out[0]) == 8
        and out[1].actions == (Action("deadline", stage="killing"), Action("kill"))
    )


@claim
def killing_timeout_marks_unretired() -> None:
    out = step(State("killing", 8, "work", "failed", True), Event("timeout", stage="killing"))
    assert (
        out[0].phase == "unretired"
        and active_id(out[0]) == 8
        and out[1].actions == (Action("clear_deadline"),)
        and close_problem(out[0]) is not None
    )


@claim
def duplicate_exit_does_not_republish(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("retiring", "failed", "closed"))
    assume(running_phases_have_no_error(state))
    out = step(state, Event("exited"))
    assert out == (state, Effects())


@claim
def repeated_shutdown_preserves_stage_deadline(state: State) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(state.phase in ("stopping", "terminating", "killing", "unretired"))
    assume(state.close_requested)
    assume(running_phases_have_no_error(state))
    out = step(state, Event("shutdown"))
    assert out == (state, Effects())


@claim
def first_causal_error_is_preserved(state: State, event: Event) -> None:
    assume(ready_has_passed_probe(state))
    assume(starting_has_queued_probe(state))
    assume(probing_occupies_slot(state))
    assume(retired_work_has_no_ids(state))
    assume(closed_requested(state))
    assume(running_phases_have_no_error(state))
    assume(state.error is not None)
    assume(event.kind != "launch")
    out = step(state, event)
    assert out[0].error == state.error


@claim
def successful_probe_admits_work_with_idle_slot(next_id: Optional[int]) -> None:
    out = step(
        State("probing", 1, "active_probe", None),
        Event("probe_result", job_id=1, success=True, next_id=next_id),
    )
    assert (
        out[0] == State("ready", None, None, None)
        and admitting(out[0])
        and out[1].actions == (Action("publish_result", 1),)
    )


@claim
def cancelled_startup_exit_publishes_cancellation() -> None:
    out = step(
        State("terminating", 1, "active_probe", None, True),
        Event("exited", exit_code=-15, error="signal"),
    )
    assert (
        out[0].phase == "retiring"
        and out[0].error is None
        and out[1].actions
        == (
            Action("clear_deadline"),
            Action("publish_cancelled", 1),
            Action("cancel_queued"),
            Action("cleanup"),
        )
    )


@claim
def startup_exit_publishes_probe_failure() -> None:
    out = step(State("starting", 7, "queued_probe", None), Event("exited", error="worker exited"))
    assert (
        out[0].phase == "retiring"
        and out[0].error == "worker exited"
        and out[1].actions
        == (
            Action("clear_deadline"),
            Action("publish_failure", 7, "worker exited"),
            Action("fail_queued", error="worker exited"),
            Action("cleanup"),
        )
    )


@mutation(_cancelled, detects=(cancelled_probe_withdraws_startup,))
def cancelled_probe_becomes_ready(state: State, event: Event) -> None:
    change(_shutdown(state, event.transport), to=(State("ready", None, None, None), Effects()))


@mutation(step, detects=(terminal_poll_never_touches_transport,))
def poll_after_terminal_cleanup(state: State) -> None:
    change(state.phase in ("stopped", "retiring", "failed", "closed"), to=False)


@mutation(_shutdown, detects=(shutdown_does_not_cleanup_live_process,))
def cleanup_before_physical_exit() -> None:
    change(
        Effects((Action("deadline", stage="stopping"), Action("send_shutdown"))),
        to=Effects((Action("deadline", stage="stopping"), Action("cleanup"))),
    )


@claim
def queue_selection_skips_finishing_and_retired_jobs(
    active: int, candidate: int, earlier: Optional[int], queued: bool
) -> None:
    selected = successor(active, earlier, candidate, queued)
    assert selected == (
        candidate if earlier is None and queued and candidate != active else earlier
    )


@claim
def completion_hands_off_only_to_selected_job(active: int, next_job: int, later: int) -> None:
    assume(active != next_job)
    first = successor(active, None, active, True)
    selected = successor(active, first, next_job, True)
    retained = successor(active, selected, later, True)
    state = State("ready", active, "work", None)
    after, effects = step(state, Event("result", active, next_id=retained))
    assert effects.actions == (Action("publish_result", active), Action("dispatch", next_job))
    assert dispatch_allowed(after, next_job, True)
    assert not dispatch_allowed(after, active, True)


@claim
def delayed_dispatch_requires_current_waiter(state: State, job: int, queued: bool) -> None:
    assert dispatch_allowed(state, job, queued) == (
        active_id(state) == job
        and queued
        and (
            state.phase == "probing"
            and state.owner_role == "active_probe"
            or state.phase == "ready"
            and state.owner_role == "work"
        )
    )


@mutation(successor, detects=(queue_selection_skips_finishing_and_retired_jobs,))
def requeue_finishing_owner(active: Optional[int], candidate: int) -> None:
    change(candidate == active, to=False)


@mutation(dispatch_allowed, detects=(delayed_dispatch_requires_current_waiter,))
def send_superseded_job(state: State, identity: int) -> None:
    change(state.owner_id == identity, to=True)


@claim
def launch_and_probe_are_deadline_ordered(job: int) -> None:
    starting, launch = step(new(), Event("launch", job_id=job))
    probing, hello = step(starting, Event("hello"))
    assert launch.actions == (Action("deadline", stage="starting"), Action("launch"))
    assert hello.actions == (Action("clear_deadline"), Action("dispatch", job))
    assert active_id(probing) == job


@claim
def idle_exit_settles_queue_before_cleanup(error: str) -> None:
    state = State("ready", None, None, None)
    after, effects = step(state, Event("exited", error=error))
    assert after.error == error
    assert effects.actions == (
        Action("clear_deadline"),
        Action("fail_queued", error=error),
        Action("cleanup"),
    )
