"""Current production retry policy. Native receipts and scalar registry identities remain adapter
assumptions. Inductive state closure and relational properties are checked from this exact
source.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.retry import Effects, Event, State, new, event_valid, apply_crashed, step


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return 0 <= state.retries <= 1


@contract(new)
def new_contract(retries: int, result: State) -> None:
    requires(0 <= retries <= 1)


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(event_valid(state, event))


@claim
def crash_retry_bounded(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'crashed' and state.retries == 1)
    after = step(state, event)
    assert not after[1].accepted


@claim
def deterministic_failure_not_retried(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'failed')
    after = step(state, event)
    assert after[0] == state and not after[1].accepted


@claim
def rebind_preserves_budget(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'rebind')
    after = step(state, event)
    assert after[0] == state and after[1].accepted


@claim
def accepted_crash_consumes_one_retry(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert (
        not ((event.kind == 'crashed' and after[1].accepted))
        or (after[0].retries == state.retries + 1)
    )


@claim
def retry_budget_never_decreases(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert after[0].retries >= state.retries


@witness
def first_crash_retry(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'crashed' and after[1].accepted


@mutation(apply_crashed, detects=(accepted_crash_consumes_one_retry,))
def crash_does_not_consume_budget(state: State, accepted: bool) -> None:
    change(state.retries + 1 if accepted else state.retries, to=state.retries)
