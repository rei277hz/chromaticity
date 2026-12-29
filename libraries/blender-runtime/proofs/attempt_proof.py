"""Current production attempt policy. Native receipts and scalar registry identities remain
adapter assumptions. Inductive state closure and relational properties are checked from this
exact source.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.attempt import (
    Effects, Event, State, new, occupied, event_valid, apply_detach, step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return (
        state.identity > 0 and state.generation >= 0 and state.interests >= 0
        and 0 <= state.phase <= 3 and (state.phase != 0 or state.interests > 0)
        and (state.phase != 1 or state.interests > 0)
        and (state.phase != 2 or state.interests == 0)
        and (state.phase != 3 or state.interests == 0)
    )


@contract(new)
def new_contract(identity: int, generation: int, interests: int, result: State) -> None:
    requires(identity > 0)
    requires(generation >= 0)
    requires(interests > 0)


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(event_valid(state, event))


@claim
def foreign_attempt_ignored(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.identity != state.identity or event.generation != state.generation)
    after = step(state, event)
    assert after[0] == state and not after[1].accepted


@claim
def cancellation_retains_occupancy(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(
        state.phase == 1 and state.interests == 1 and event.kind == 'detach'
        and event.identity == state.identity and event.generation == state.generation
    )
    after = step(state, event)
    assert (
        after[1].accepted and occupied(after[0]) and after[0].phase == 2
        and after[0].interests == 0
    )


@claim
def retirement_is_explicit(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert (
        not ((occupied(state) and not occupied(after[0])))
        or (event.kind == 'retire' and after[1].accepted)
    )


@claim
def retired_attempt_is_absorbing(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.phase == 3)
    after = step(state, event)
    assert after[0] == state and not after[1].accepted


@claim
def start_requires_current_interest(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'start')
    after = step(state, event)
    assert (
        not after[1].accepted or (state.phase == 0 and state.interests > 0
            and event.identity == state.identity and event.generation == state.generation)
    )


@claim
def rejected_attempt_preserves_state(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert not ((not after[1].accepted)) or (after[0] == state)


@witness
def start_admitted(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'start' and after[1].accepted


@witness
def cancellation_is_still_occupied(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'detach' and after[0].phase == 2 and occupied(after[0])


@mutation(apply_detach, detects=(cancellation_retains_occupancy,))
def detach_releases_running_attempt(state: State) -> None:
    change((3 if state.phase == 0 else 2), to=3)
