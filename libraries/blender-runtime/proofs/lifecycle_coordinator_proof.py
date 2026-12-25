"""lifecycle workflow authority for the current Blender product. Scalar identities name separately
owned payloads. Physical retirement, native replacement, verified readback and restoration are
explicit adapter receipts; logical actions do not establish their truth.
"""

from invariant_spec import machine, invariant, claim, witness, assume, mutation, change
from src.coordinators.lifecycle import State, Event, new, step


machine(State, Event, step, initializers=(new,))


@invariant
def identity(state: State) -> bool:
    return state.generation >= 1 and state.operation >= 0


@invariant
def closed_is_closing(state: State) -> bool:
    return state.phase != 'closed' or state.closing


@claim
def native_replacement_requires_quiescence(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    after = step(state, event)
    assert (
        after[1].action != 'replace' or (event.kind == 'drained' and event.readers == 0
            and event.borrows == 0 and event.debts == 0 and event.validated)
    )


@claim
def activation_requires_inspection(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    after = step(state, event)
    assert (
        after[1].action != 'activate' or (event.kind == 'inspected' and event.validated
            and event.readers == 0 and event.borrows == 0 and event.debts == 0
            and not state.closing)
    )


@claim
def closed_requires_physical_release(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    assume(state.phase != 'closed')
    after = step(state, event)
    assert (
        after[0].phase != 'closed' or (event.kind == 'released' and event.validated
            and state.phase == 'releasing' and state.closing)
    )


@claim
def external_replacement_never_authorizes_replacement(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    assume(event.kind == 'external_replaced')
    after = step(state, event)
    assert (
        after[1].action != 'replace'
        and (not after[1].accepted or (after[0].phase == 'inspecting'
                and after[0].generation == state.generation + 1))
    )


@claim
def disable_release_waits_for_every_worker_and_debt(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    after = step(state, event)
    assert (
        after[1].action != 'release' or (event.workers == 0 and event.readers == 0
            and event.borrows == 0 and event.debts == 0 and event.validated and state.closing)
    )


@claim
def external_post_requires_recorded_pre(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    assume(event.kind == 'external_replaced')
    after = step(state, event)
    assert not after[1].accepted or state.phase in ('draining', 'replacing')


@claim
def manual_inspection_does_not_advance_generation(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    assume(event.kind == 'inspect')
    after = step(state, event)
    assert (
        not after[1].accepted or (after[0].generation == state.generation
            and after[0].phase == 'inspecting' and after[1].action == 'inspect')
    )


@witness
def replacement_can_retire_detached_workers_later(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    after = step(state, event)
    assert event.kind == 'drained' and event.workers > 0 and after[1].action == 'replace'


@witness
def clean_disable_can_release(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    after = step(state, event)
    assert state.closing and after[1].action == 'release'


@witness
def manual_inspection_is_possible(state: State, event: Event) -> None:
    assume(identity(state))
    assume(closed_is_closing(state))
    assume(event.kind == 'inspect')
    after = step(state, event)
    assert after[1].accepted and after[1].action == 'inspect'


@mutation(step, detects=(native_replacement_requires_quiescence,))
def replacement_ignores_repair_debt(state: State, event: Event) -> None:
    change(
        (
            event.kind == 'drained' and state.phase == 'draining' and event.readers == 0
            and event.borrows == 0 and event.debts == 0 and event.validated
        ),
        to=(
            event.kind == 'drained' and state.phase == 'draining' and event.readers == 0
            and event.borrows == 0 and event.validated
        ),
    )
