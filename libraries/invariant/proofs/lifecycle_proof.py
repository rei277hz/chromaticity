from invariant_spec import (
    machine, invariant, contract, ensures, claim, witness, assume, mutation, change,
)
from src.lifecycle import State, Event, Effects, new, step


machine(State, Event, step, initializers=(new,))


@invariant
def positive_generation(state: State) -> bool:
    return state.generation >= 1


@invariant
def execution_lease(state: State) -> bool:
    return state.leases == (1 if state.busy else 0)


@invariant
def idle_has_no_descendants(state: State) -> bool:
    return state.busy or (not state.terminal and not state.cancelling)


@invariant
def closed_is_retired(state: State) -> bool:
    return not state.closed or (state.stopping and not state.busy)


@contract(new)
def new_contract(result: State) -> None:
    ensures(
        result.generation == 1 and not result.busy and result.leases == 0 and not result.closed
    )


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    ensures(not result[1].reclaim or (result[0].leases == 0 and not result[0].busy))
    ensures(not result[1].start or (result[0].busy and result[0].leases == 1))


@claim
def cancellation_retains_occupancy(state: State, event: Event) -> None:
    assume(event.kind == 'cancel')
    after, effects = step(state, event)
    assert after.leases == state.leases
    assert after.busy == state.busy
    assert not effects.reclaim


@claim
def terminal_is_not_quiescence(state: State, event: Event) -> None:
    assume(event.kind == 'terminal')
    after, effects = step(state, event)
    assert after.leases == state.leases
    assert not effects.reclaim


@claim
def reclaim_waits_for_terminal(state: State, event: Event) -> None:
    assume(event.kind == 'quiescent')
    assume(not state.terminal)
    assert not step(state, event)[1].reclaim


@claim
def no_double_start(state: State, event: Event) -> None:
    assume(state.busy)
    assume(event.kind == 'start')
    assert not step(state, event)[1].start


@claim
def stale_event_ignored(state: State, event: Event) -> None:
    assume(event.generation != state.generation)
    after, effects = step(state, event)
    assert after == state
    assert not effects.accepted
    assert not effects.reclaim


@claim
def closed_is_absorbing(state: State, event: Event) -> None:
    assume(state.closed)
    after, effects = step(state, event)
    assert after == state
    assert not effects.start


@witness
def admit_initial_worker() -> None:
    assert step(new(), Event('start', 1))[1].start


@mutation(step, detects=(reclaim_waits_for_terminal,))
def early_reclaim(state: State) -> None:
    change(state.busy and state.terminal, to=state.busy)


@mutation(step, detects=(no_double_start,))
def admit_busy_worker(state: State) -> None:
    change(not state.busy and not state.stopping, to=not state.stopping)


@mutation(step, detects=(stale_event_ignored,))
def drop_generation_fence(state: State, event: Event) -> None:
    change(event.generation != state.generation or state.closed, to=state.closed)
