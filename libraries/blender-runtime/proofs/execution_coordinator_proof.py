"""execution workflow authority for the current Blender product. Scalar identities name separately
owned payloads. Physical retirement, native replacement, verified readback and restoration are
explicit adapter receipts; logical actions do not establish their truth.
"""

from dataclasses import replace

from invariant_spec import machine, invariant, claim, witness, assume, mutation, change
from src.coordinators.execution import State, Event, new, step


machine(State, Event, step, initializers=(new,))


@invariant
def identity(state: State) -> bool:
    return state.job >= 0 and state.generation >= 0 and state.attempt >= 0


@invariant
def bounded_retry(state: State) -> bool:
    return 0 <= state.retries <= 1


@claim
def deliver_waits_for_physical_retirement(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    after = step(state, event)
    assert (
        after[1].action != 'deliver' or (event.kind == 'retired' and event.accepted
            and state.terminal and state.outcome == 'success' and not state.stopping)
    )


@claim
def stale_attempt_cannot_deliver(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    assume(
        event.attempt != state.attempt or event.generation != state.generation
        or event.job != state.job
    )
    after = step(state, event)
    assert after[1].action != 'deliver'


@claim
def probe_never_retries_or_falls_back(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    assume(not state.retryable)
    after = step(state, event)
    assert (
        after[1].action not in ('fallback', 'ask_retry') and not (event.kind == 'retry_decision'
            and after[1].action == 'start')
    )


@claim
def cancelled_attempt_cannot_deliver(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    assume(state.outcome == 'cancelled')
    after = step(state, event)
    assert after[1].action != 'deliver'


@claim
def startup_rebind_preserves_job_budget(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    assume(event.kind == 'rebind')
    after = step(state, event)
    assert (
        not after[1].accepted or (state.phase == 'starting' and event.accepted
            and after[0].retries == state.retries
            and after[0].generation == state.generation + 1
            and after[0].attempt == state.attempt + 1 and after[1].action == 'start')
    )


@claim
def local_rejection_never_falls_back(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    assume(event.kind == 'rejected')
    after = step(state, event)
    assert (
        not after[1].accepted or (state.phase == 'starting' and event.accepted
            and after[1].action == 'fail' and after[0].phase == 'failed')
    )


@witness
def delivery_is_possible(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    after = step(state, event)
    assert after[1].action == 'deliver'


@witness
def probe_failure_finishes_without_retry(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    after = step(state, event)
    assert not state.retryable and event.kind == 'retired' and after[1].action == 'fail'


@witness
def confirmed_startup_rebind_is_possible(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    after = step(state, event)
    assert event.kind == 'rebind' and after[1].action == 'start'


@witness
def local_payload_rejection_is_possible(state: State, event: Event) -> None:
    assume(identity(state))
    assume(bounded_retry(state))
    after = step(state, event)
    assert event.kind == 'rejected' and after[1].action == 'fail'


@mutation(step, detects=(deliver_waits_for_physical_retirement,))
def delivery_ignores_terminal_receipt(state: State) -> None:
    change(not state.terminal, to=False)


@mutation(step, detects=(probe_never_retries_or_falls_back,))
def probe_failure_falls_back(state: State) -> None:
    change(state.gpu and state.retryable, to=state.gpu)


@mutation(step, detects=(startup_rebind_preserves_job_budget,))
def rebind_consumes_job_retry(state: State) -> None:
    change(
        (
            replace(state, generation=state.generation + 1, attempt=state.attempt + 1,
                terminal=False, outcome='none')
        ),
        to=(
            replace(state, generation=state.generation + 1, attempt=state.attempt + 1,
                terminal=False, outcome='none', retries=state.retries + 1)
        ),
    )
