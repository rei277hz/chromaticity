"""Current production startup policy. Native receipts and scalar registry identities remain
adapter assumptions. Inductive state closure and relational properties are checked from this
exact source.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.startup import Effects, Event, State, new, event_valid, apply_failed, step


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return state.failures >= 0


@contract(new)
def new_contract(failures: int, result: State) -> None:
    requires(0 <= failures < 2)


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(event_valid(state, event))


@claim
def startup_budget_bounded(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'failed')
    after = step(state, event)
    assert after[1].accepted == (state.failures < 1)


@claim
def failed_start_is_recorded(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'failed')
    after = step(state, event)
    assert after[0].failures == state.failures + 1


@claim
def dispatch_resets_budget(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'dispatch')
    after = step(state, event)
    assert after[0].failures == 0 and after[1].accepted


@claim
def exhausted_failure_cannot_restart(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'failed' and state.failures >= 1)
    after = step(state, event)
    assert not after[1].accepted


@witness
def first_failed_start_retries(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'failed' and after[1].accepted


@witness
def second_failed_start_rejected(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'failed' and state.failures == 1 and not after[1].accepted


@mutation(apply_failed, detects=(exhausted_failure_cannot_restart,))
def exhausted_start_is_retried(state: State) -> None:
    change(state.failures + 1 < 2, to=True)
