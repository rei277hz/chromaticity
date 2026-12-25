"""Scalar authority for native leases: generation and ingress ordering, admission, validated
retirement and recovery. Exact token membership and proposed ledger edits are trusted adapter
observations covered by ordinary runtime tests.
"""

from invariant_spec import (
    machine, invariant, contract, ensures, claim, witness, assume, mutation, change,
)
from src.policies.native_evaluation import State, Event, new, available, step


machine(State, Event, step, initializers=(new,))


@invariant
def state_domain(state: State) -> bool:
    return state.generation >= 1 and state.revision >= 0 and state.serial >= 0


@contract(available)
def available_contract(
    state: State,
    generation: int,
    revision: int,
    readers: bool,
    native_busy: bool,
    result: bool,
) -> None:
    ensures(
        result == (generation == state.generation and revision == state.revision and not readers
            and not state.failed and not state.closed and not native_busy)
    )


@claim
def out_of_order_observation_preserves_state(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(not (event.revision == state.revision + 1))
    after = step(state, event)
    assert after[0] == state and not after[1].consumed


@claim
def foreign_generation_preserves_authority(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.generation != state.generation)
    after = step(state, event)
    assert (
        after[0].generation == state.generation and after[0].serial == state.serial
        and after[0].failed == state.failed and after[0].closed == state.closed
        and not after[1].accepted
    )


@claim
def ordered_foreign_observation_is_consumed(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.revision == state.revision + 1)
    assume(event.generation != state.generation)
    after = step(state, event)
    assert after[0].revision == event.revision and after[1].consumed and not after[1].accepted


@claim
def begin_requires_fresh_validated_ledger(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.kind == 'begin')
    after = step(state, event)
    assert (
        not after[1].accepted or (event.lease is not None and event.lease > state.serial
            and event.ledger_valid and after[0].serial == event.lease)
    )


@claim
def finish_requires_validated_known_lease(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.kind == 'finish')
    after = step(state, event)
    assert (
        not after[1].accepted or (event.known and event.ledger_valid and event.validated
            and after[0].serial == state.serial)
    )


@claim
def unmatched_finish_cannot_release(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.kind == 'finish' and not event.known)
    after = step(state, event)
    assert after[0].serial == state.serial and not after[1].accepted


@claim
def pending_ingress_blocks_readiness(
    state: State,
    generation: int,
    revision: int,
    native_busy: bool,
    readers: bool,
) -> None:
    assume(state_domain(state))
    assume(revision != state.revision)
    assert not available(state, generation, revision, readers, native_busy)


@claim
def outstanding_lease_blocks_readiness(
    state: State,
    generation: int,
    revision: int,
    native_busy: bool,
    readers: bool,
) -> None:
    assume(state_domain(state))
    assume(readers)
    assert not available(state, generation, revision, readers, native_busy)


@claim
def native_job_blocks_readiness(
    state: State,
    generation: int,
    revision: int,
    readers: bool,
) -> None:
    assume(state_domain(state))
    assert not available(state, generation, revision, readers, True)


@claim
def failed_or_closed_blocks_readiness(
    state: State,
    generation: int,
    revision: int,
    native_busy: bool,
    readers: bool,
) -> None:
    assume(state_domain(state))
    assume(state.failed or state.closed)
    assert not available(state, generation, revision, readers, native_busy)


@claim
def readiness_requires_current_generation(
    state: State,
    generation: int,
    revision: int,
    native_busy: bool,
    readers: bool,
) -> None:
    assume(state_domain(state))
    assume(generation != state.generation)
    assert not available(state, generation, revision, readers, native_busy)


@claim
def failure_is_sticky_until_validated_replacement(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(state.failed)
    after = step(state, event)
    assert (
        after[0].failed or (event.kind == 'replace' and event.validated and event.ledger_valid
            and event.generation == state.generation and event.revision == state.revision + 1
            and not state.closed)
    )


@claim
def replacement_requires_validated_current_observation(state: State, event: Event) -> None:
    assume(state_domain(state))
    after = step(state, event)
    assert (
        after[0].generation == state.generation or (event.kind == 'replace' and event.validated
            and event.ledger_valid and event.generation == state.generation
            and event.revision == state.revision + 1 and not state.closed
            and after[0].generation == state.generation + 1)
    )


@claim
def closed_preserves_authority(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(state.closed)
    after = step(state, event)
    assert (
        after[0].closed and after[0].generation == state.generation
        and after[0].serial == state.serial and not after[1].accepted
    )


@claim
def rejected_current_begin_fences_readiness(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.revision == state.revision + 1)
    assume(event.generation == state.generation and not state.closed)
    assume(event.kind == 'begin')
    after = step(state, event)
    assert after[1].accepted or after[0].failed


@claim
def ordered_observation_advances_once(state: State, event: Event) -> None:
    assume(state_domain(state))
    assume(event.revision == state.revision + 1)
    after = step(state, event)
    assert after[0].revision == event.revision and after[1].consumed


@witness
def first_native_lease_is_admitted() -> None:
    after = step(new(), Event('begin', revision=1, lease=1, ledger_valid=True))
    assert after[1].accepted and after[0].serial == 1


@witness
def validated_retirement_can_restore_readiness() -> None:
    begun = step(new(), Event('begin', revision=1, lease=1, ledger_valid=True))
    after = (
        step(begun[0], Event('finish', revision=2, lease=1, known=True, ledger_valid=True,
                validated=True))
    )
    assert after[1].accepted and available(after[0], 1, 2, False, False)


@witness
def validated_replacement_recovers_failed_state() -> None:
    failed = step(new(), Event('fail', revision=1))
    after = step(failed[0], Event('replace', revision=2, ledger_valid=True, validated=True))
    assert after[1].accepted and available(after[0], 2, 2, False, False)


@mutation(available, detects=(pending_ingress_blocks_readiness,))
def admission_ignores_pending_ingress(state: State, revision: int) -> None:
    change(revision == state.revision, to=True)


@mutation(available, detects=(outstanding_lease_blocks_readiness,))
def admission_ignores_active_lease(readers: bool) -> None:
    change(not readers, to=True)


@mutation(available, detects=(native_job_blocks_readiness,))
def admission_ignores_native_job(native_busy: bool) -> None:
    change(not native_busy, to=True)


@mutation(step, detects=(foreign_generation_preserves_authority,))
def foreign_receipt_changes_authority(state: State, event: Event) -> None:
    change(event.generation != state.generation or state.closed, to=state.closed)


@mutation(step, detects=(finish_requires_validated_known_lease,))
def finish_skips_retirement_validation(event: Event) -> None:
    change(event.ledger_valid and event.validated, to=event.ledger_valid)


@mutation(step, detects=(replacement_requires_validated_current_observation,))
def replacement_skips_validation(event: Event) -> None:
    change(event.validated and event.ledger_valid, to=event.ledger_valid)
