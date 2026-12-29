"""Scalar native-edge lifecycle and compensation decisions. Edge multiplicity is trusted
collection bookkeeping supplied by the runtime.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.edge_effect import (
    EffectState, Effects, Event, new, event_valid, apply_ARM, step,
)


machine(EffectState, Event, step, initializers=(new,))


@invariant
def state_domain(state: EffectState) -> bool:
    return (
        state.occurrence > 0 and state.before >= 0 and state.after >= 0 and state.current >= 0
        and (state.current == state.before or state.current == state.after)
        and (not state.retired or (state.known and not state.armed))
        and (not state.failed or state.armed)
    )


@contract(new)
def new_contract(occurrence: int, before: int, after: int, result: EffectState) -> None:
    requires(occurrence > 0)
    requires(before >= 0)
    requires(after >= 0)


@contract(step)
def step_contract(
    state: EffectState,
    event: Event,
    result: tuple[EffectState, Effects],
) -> None:
    requires(event_valid(state, event))


@claim
def foreign_effect_does_not_change_state(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.occurrence != state.occurrence)
    after = step(state, event)
    assert after[0] == state


@claim
def retired_effect_is_absorbing(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.retired)
    after = step(state, event)
    assert after[0] == state


@claim
def arm_revokes_known_value(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(
        event.kind == 'ARM' and event.occurrence == state.occurrence and not state.retired
        and not state.armed
    )
    after = step(state, event)
    assert not after[0].known and after[0].armed


@claim
def failed_compensation_retains_uncertainty(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(
        event.kind == 'COMPENSATION_FAILED' and event.occurrence == state.occurrence
        and not state.retired and state.armed
    )
    after = step(state, event)
    assert not after[0].known and after[0].failed and not after[0].retired


@claim
def commit_requires_known_applied_value(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert (
        not ((event.kind == 'COMMIT' and not state.retired and after[0].retired))
        or (state.applied and state.known and not state.failed)
    )


@claim
def compensation_restores_original_edge(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(
        event.kind == 'COMPENSATED' and event.occurrence == state.occurrence
        and not state.retired and state.armed
    )
    after = step(state, event)
    assert after[0].current == state.before and after[0].known and after[0].retired


@witness
def arm_is_possible(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'ARM' and not state.armed and after[0].armed


@witness
def compensation_is_possible(state: EffectState, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'COMPENSATED' and not state.retired and after[0].retired


@mutation(apply_ARM, detects=(arm_revokes_known_value,))
def arm_keeps_old_authority(state: EffectState, update_known: bool) -> None:
    change(False if update_known else state.known, to=state.known)
