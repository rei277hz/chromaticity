from typing import Optional

from invariant_spec import assume, change, claim, invariant, machine, mutation, witness
from src.features.grade.policy.reconciliation import State, Event, Effects, new, observed, step


machine(State, Event, step, initializers=(new,))


@invariant
def active_revisions_are_positive(state: State) -> bool:
    return state.revision >= 0 and (state.phase == "idle" or state.revision > 0)


@claim
def edits_schedule_a_fresh_scan(state: State) -> None:
    after, effect = step(state, Event("invalidate"))
    assert after == State(state.revision + 1, "pending")
    assert effect.action == "schedule"


@claim
def refresh_requires_current_complete_inventory(state: State, event: Event) -> None:
    after, effect = step(state, event)
    assert (effect.action == "refresh") == (
        state.phase == "pending"
        and event.kind == "inventory"
        and event.same_generation
        and event.complete
        and state.revision == event.revision
    )


@claim
def newer_edit_survives_old_success(revision: int) -> None:
    applying, _a = step(State(revision, "pending"), Event("inventory", revision, True, True))
    newer, _b = step(applying, Event("invalidate"))
    assert step(newer, Event("refreshed", revision, True, True, True)) == (
        State(revision + 1, "pending"),
        Effects(),
    )
    assert step(newer, Event("inventory", revision, True, True)) == (newer, Effects())


@claim
def acknowledgement_requires_delivery(state: State, event: Event) -> None:
    assume(state.phase != "idle" and event.kind != "reset")
    after, _a = step(state, event)
    assert (after.phase == "idle") == (
        state.phase == "applying"
        and event.kind == "refreshed"
        and state.revision == event.revision
        and event.complete
        and event.same_generation
        and event.delivered
    )


@claim
def unreadable_reader_never_acknowledges(
    demand: Optional[str],
    requested: Optional[str],
    indexed: bool,
    armed: bool,
    failed: bool,
    protected: bool,
) -> None:
    assert observed(demand, requested, indexed, armed, failed, protected) == (
        indexed
        and not armed
        and demand is not None
        and demand == requested
        and (not failed or protected)
    )


@witness
def partial_scan_recovers() -> None:
    pending, _a = step(new(), Event("invalidate"))
    again, _b = step(pending, Event("inventory", 1, True))
    applying, action = step(again, Event("inventory", 1, True, True))
    assert action.action == "refresh"
    assert step(applying, Event("refreshed", 1, True, True, True))[0].phase == "idle"


@mutation(step, detects=(newer_edit_survives_old_success,))
def ignore_revision(state: State, event: Event) -> None:
    change(event.revision != state.revision, to=False)


@mutation(step, detects=(acknowledgement_requires_delivery,))
def lose_retry(event: Event) -> None:
    change(event.complete and event.same_generation and event.delivered, to=event.complete)


@mutation(observed, detects=(unreadable_reader_never_acknowledges,))
def admit_unindexed(armed: bool, indexed: bool) -> None:
    change(armed or not indexed, to=armed)
