"""Current production gpu policy. Native receipts and scalar registry identities remain adapter
assumptions. Inductive state closure and relational properties are checked from this exact
source.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.gpu import (
    Effects, Event, State, gpu_available, new, event_valid, apply_validated, step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return (
        0 <= state.phase <= 2 and state.attempt >= 0 and state.generation >= 0
        and (state.phase == 0 or state.attempt > 0)
    )


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(event_valid(state, event))


@claim
def validation_binds_probe(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'validated')
    after = step(state, event)
    assert (
        not after[1].accepted or (state.phase == 2 and event.attempt == state.attempt
            and event.generation == state.generation and event.validated)
    )


@claim
def probing_disables_gpu(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.phase == 2)
    after = step(state, event)
    assert not gpu_available(state)


@claim
def generation_never_regresses(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert after[0].generation >= state.generation


@claim
def restored_availability_requires_validation(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert (
        not ((not gpu_available(state) and gpu_available(after[0])))
        or (event.kind == 'validated' and after[1].accepted and event.validated)
    )


@claim
def rejected_gpu_receipt_preserves_state(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert not ((not after[1].accepted)) or (after[0] == state)


@witness
def probe_admitted(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'probe' and after[1].accepted


@witness
def validation_admitted(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'validated' and after[1].accepted


@mutation(apply_validated, detects=(validation_binds_probe,))
def unvalidated_probe_is_accepted(event: Event) -> None:
    change(event.validated, to=True)
