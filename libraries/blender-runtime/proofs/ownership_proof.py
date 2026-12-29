"""Current production ownership policy. Native receipts and scalar registry identities remain
adapter assumptions. Inductive state closure and relational properties are checked from this
exact source.
"""

from invariant_spec import (
    machine, invariant, contract, requires, claim, witness, assume, mutation, change,
)
from src.policies.ownership import (
    Effects, Event, State, admits, resolves, new, valid, event_valid, apply_recovered, apply_retry,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return valid(state)


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(event_valid(state, event))


@claim
def recovery_waits_for_borrows(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'recovered' and state.borrows != 0)
    after = step(state, event)
    assert not after[1].accepted


@claim
def recovery_requires_current_safe_token(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'recovered')
    after = step(state, event)
    assert (
        not after[1].accepted or (event.token == state.token and state.phase == 2
            and not state.unsafe and state.borrows == 0)
    )


@claim
def unsafe_state_cannot_retain_or_borrow(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.unsafe and event.kind in ('retain', 'borrow'))
    after = step(state, event)
    assert after[0] == state and not after[1].accepted


@claim
def unsafe_replacement_is_sticky(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.unsafe)
    after = step(state, event)
    assert after[0].unsafe


@claim
def replacement_records_outstanding_native_ownership(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'replace' and (state.cells > 0 or state.borrows > 0))
    after = step(state, event)
    assert after[0].unsafe


@claim
def replacement_begin_advances_epoch(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'begin')
    after = step(state, event)
    assert (
        after[0].epoch == state.epoch + 1 and after[0].token == state.token + 1
        and after[0].phase == 1
    )


@claim
def fenced_ownership_blocks_capture(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(state.phase != 0 and state.phase != 2)
    after = step(state, event)
    assert not admits(state, 'capture')


@claim
def resolution_requires_current_safe_epoch(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert (
        not resolves(state, event.token) or (event.token == state.epoch and not state.unsafe
            and state.phase in (0, 2))
    )


@claim
def replacement_revokes_old_resolution(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'begin')
    after = step(state, event)
    assert not resolves(after[0], state.epoch)


@claim
def fenced_or_failed_cannot_resolve(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind in ('defer', 'fail'))
    after = step(state, event)
    assert not resolves(after[0], after[0].epoch)


@claim
def accounting_preserves_resolution(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind in ('retain', 'drop', 'borrow', 'release'))
    after = step(state, event)
    assert resolves(after[0], event.token) == resolves(state, event.token)


@claim
def retry_requires_failed_current_safe_generation(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'retry')
    after = step(state, event)
    assert (
        not after[1].accepted or (state.phase == 3 and event.token == state.token
            and not state.unsafe and state.borrows == 0 and after[0].phase == 2)
    )


@claim
def retry_preserves_native_ownership_and_epoch(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'retry')
    after = step(state, event)
    assert (
        after[0].epoch == state.epoch and after[0].token == state.token
        and after[0].cells == state.cells and after[0].borrows == state.borrows
        and after[0].unsafe == state.unsafe
    )


@claim
def retry_rejection_preserves_state(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'retry')
    after = step(state, event)
    assert after[1].accepted or after[0] == state


@witness
def clean_recovery_admitted(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'recovered' and after[1].accepted


@witness
def replacement_detects_borrow(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert event.kind == 'replace' and state.borrows > 0 and after[0].unsafe


@witness
def active_resolution_possible(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert state.phase == 0 and resolves(state, event.token)


@witness
def rebind_resolution_possible(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    after = step(state, event)
    assert state.phase == 2 and resolves(state, event.token)


@witness
def failed_rebind_can_retry(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event_valid(state, event))
    assume(event.kind == 'retry')
    after = step(state, event)
    assert state.phase == 3 and after[1].accepted


@mutation(apply_recovered, detects=(recovery_waits_for_borrows,))
def recovery_ignores_borrows(state: State) -> None:
    change(state.borrows == 0, to=True)


@mutation(resolves, detects=(resolution_requires_current_safe_epoch,))
def resolution_ignores_epoch(state: State, generation: int) -> None:
    change(generation == state.epoch, to=True)


@mutation(resolves, detects=(resolution_requires_current_safe_epoch,))
def resolution_ignores_unsafe(state: State) -> None:
    change(not state.unsafe, to=True)


@mutation(resolves, detects=(resolution_requires_current_safe_epoch,))
def resolution_ignores_phase(state: State) -> None:
    change(state.phase in (0, 2), to=True)


@mutation(apply_retry, detects=(retry_requires_failed_current_safe_generation,))
def retry_ignores_generation(state: State, event: Event) -> None:
    change(event.token == state.token, to=True)


@mutation(apply_retry, detects=(retry_requires_failed_current_safe_generation,))
def retry_ignores_borrows(state: State) -> None:
    change(state.borrows == 0, to=True)
