from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.policy.resources import (
    Adoption,
    may_adopt,
    State,
    Event,
    Effects,
    new_disposal,
    new_retirement,
    eligible,
    step,
)


machine(State, Event, step, initializers=(new_disposal, new_retirement))


@contract(new_disposal)
def new_disposal_contract(result: State) -> None:
    ensures(result == State("disposal"))


@contract(new_retirement)
def new_retirement_contract(result: State) -> None:
    ensures(result == State("retirement"))


@claim
def undo_retained_resources_are_not_removed(event: Event) -> None:
    assume(not event.failed)
    assume(event.live)
    assume(event.owned)
    assume(event.retain_for_undo)
    transition = step(State("observe"), event)
    assert transition[1].action == "retain" and transition[0].phase == "retain"


@claim
def undo_retention_prevents_deletion(state: State, event: Event) -> None:
    assume(event.retain_for_undo)
    transition = step(state, event)
    assert transition[1].action != "remove"


@claim
def deletion_requires_eviction_and_fresh_eligibility(state: State, event: Event) -> None:
    transition = step(state, event)
    assert transition[1].action != "remove" or (
        state.phase == "recheck"
        and (not event.failed)
        and event.live
        and event.owned
        and (event.users == 0)
        and (not event.protected)
    )


@claim
def only_eviction_receipt_reaches_recheck(state: State, event: Event) -> None:
    transition = step(state, event)
    assert transition[0].phase != "recheck" or (state.phase == "evict" and not event.failed)


@claim
def live_users_prevent_deletion(state: State, event: Event) -> None:
    assume(event.users > 0)
    transition = step(state, event)
    assert transition[1].action != "remove"


@claim
def removed_wrappers_never_delete(state: State, event: Event) -> None:
    assume(not event.live)
    transition = step(state, event)
    assert transition[1].action != "remove"


@claim
def failed_eviction_prevents_deletion() -> None:
    transition = step(State("evict"), Event(failed=True))
    assert transition == (State("terminal"), Effects())


@claim
def disposal_fences_before_detach(state: State, event: Event) -> None:
    transition = step(state, event)
    assert transition[1].action != "detach" or (state.phase == "fence" and (not event.failed))


@claim
def terminal_receipts_are_inert(event: Event) -> None:
    assert step(State("terminal"), event) == (State("terminal"), Effects())


@claim
def adoption_requires_all_observations(observation: Adoption) -> None:
    assert not may_adopt(observation) or (
        observation.owner_matches
        and observation.node_matches
        and observation.space_matches
        and observation.complete
        and observation.image_valid
        and observation.image_agrees
    )


@witness
def shared_survivor_retains_resource() -> None:
    started = step(new_disposal(), Event())
    fenced = step(started[0], Event())
    detached = step(fenced[0], Event())
    observed = step(detached[0], Event(live=True, owned=True, users=1))
    assert (
        fenced[1].action == "detach"
        and detached[1].action == "observe"
        and (observed[0].phase == "terminal")
        and (observed[1] == Effects())
    )


@witness
def unused_resource_retires_after_eviction() -> None:
    started = step(new_retirement(), Event())
    observed = step(started[0], Event(live=True, owned=True))
    evicted = step(observed[0], Event())
    checked = step(evicted[0], Event(live=True, owned=True))
    removed = step(checked[0], Event())
    assert (
        evicted[1].action == "recheck"
        and checked[1].action == "remove"
        and (removed == (State("terminal"), Effects()))
    )


@mutation(step, detects=(deletion_requires_eviction_and_fresh_eligibility,))
def removal_skips_cache_eviction() -> None:
    change((State("evict"), Effects("evict")), to=(State("remove"), Effects("remove")))


@mutation(eligible, detects=(live_users_prevent_deletion,))
def removal_ignores_live_users(event: Event) -> None:
    change(event.users == 0, to=True)
