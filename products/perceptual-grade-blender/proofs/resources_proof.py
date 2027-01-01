from typing import Optional

from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.policy.resources import (
    Adoption,
    may_adopt,
    Kernel,
    kernel_status,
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
    assert transition == (State("terminal"), Effects("retain"))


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
def detach_always_requires_fresh_observation(event: Event) -> None:
    detached = step(State("fence"), Event())
    assert detached == (new_retirement(), Effects("detach"))
    assert step(detached[0], event) == (State("observe"), Effects("observe"))


@claim
def final_resource_actions_terminate(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action not in ("retain", "remove") or after == State("terminal")


@claim
def retirement_phases_are_distinguishable(first: State, second: State) -> None:
    assume(first.phase != second.phase)
    receipt = Event(live=True, owned=True)
    assert step(first, receipt)[1] != step(second, receipt)[1]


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
        and observation.active in (0, 1)
        and observation.generation >= 0
    )


@claim
def readers_agree_on_pair_selector_and_generation(observation: Adoption) -> None:
    assert not may_adopt(observation) or (
        (
            observation.image_agrees is None
            and observation.expected_active is None
            and observation.expected_generation is None
        )
        or (
            observation.image_agrees == True
            and observation.active == observation.expected_active
            and observation.generation == observation.expected_generation
        )
    )


@claim
def adoption_requires_a_valid_owned_kernel(
    kernel: Kernel,
    desired: Optional[str],
    preparation: Optional[str],
    previous: Optional[str],
    restoring: bool,
) -> None:
    status = kernel_status(kernel, desired, preparation, previous, restoring)
    assert status is None or (
        kernel.owned
        and kernel.valid
        and desired is not None
        and kernel.signature is not None
        and kernel.quality in ("preview", "full")
    )


@claim
def rendering_requires_current_full_quality(
    kernel: Kernel,
    desired: Optional[str],
    preparation: Optional[str],
    previous: Optional[str],
    restoring: bool,
) -> None:
    status = kernel_status(kernel, desired, preparation, previous, restoring)
    assert status != "current" or (
        kernel.signature == desired and desired is not None and kernel.quality == "full"
    )


@claim
def direct_grade_requires_matching_receipts(
    kernel: Kernel,
    desired: Optional[str],
    preparation: Optional[str],
    previous: Optional[str],
    restoring: bool,
) -> None:
    assume(not kernel.stack)
    status = kernel_status(kernel, desired, preparation, previous, restoring)
    assert status is None or (
        kernel.parameter is not None
        and kernel.parameter == kernel.active_parameter
        and kernel.quality == "full"
    )
    assert status != "current" or (
        preparation is not None and preparation == kernel.active_parameter
    )


@claim
def mismatched_bank_cannot_return_as_preview(
    kernel: Kernel,
    desired: str,
    preparation: Optional[str],
    previous: Optional[str],
    restoring: bool,
) -> None:
    assume(not kernel.stack)
    assume(kernel.signature == desired)
    assume(kernel.parameter != preparation)
    assert kernel_status(kernel, desired, preparation, previous, restoring) is None


@claim
def older_graph_requires_previous_installation_or_undo(
    kernel: Kernel,
    desired: str,
    preparation: Optional[str],
    previous: Optional[str],
    restoring: bool,
) -> None:
    assume(kernel.signature != desired)
    status = kernel_status(kernel, desired, preparation, previous, restoring)
    assert status is None or (
        status == "preview" and (kernel.signature == previous or (restoring and not kernel.stack))
    )


@witness
def first_and_shared_readers_can_adopt() -> None:
    first = Adoption(True, True, True, True, True, 1, 42)
    second = Adoption(True, True, True, True, True, 1, 42, True, first.active, first.generation)
    assert may_adopt(first) and may_adopt(second)


@witness
def matching_bank_can_render() -> None:
    kernel = Kernel(True, True, False, "graph", "full", "bank", "bank")
    assert kernel_status(kernel, "graph", "bank") == "current"


@witness
def restored_frame_can_preview() -> None:
    kernel = Kernel(True, True, False, "old", "full", "bank", "bank")
    assert kernel_status(kernel, "new", "other", restoring=True) == "preview"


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
    change((State("evict"), Effects("evict")), to=(State("terminal"), Effects("remove")))


@mutation(step, detects=(final_resource_actions_terminate,))
def repeat_native_removal() -> None:
    change((State("terminal"), Effects("remove")), to=(State("recheck"), Effects("remove")))


@mutation(eligible, detects=(live_users_prevent_deletion,))
def removal_ignores_live_users(event: Event) -> None:
    change(event.users == 0, to=True)


@mutation(may_adopt, detects=(readers_agree_on_pair_selector_and_generation,))
def ignore_shared_bank_pair(observation: Adoption) -> None:
    change(
        observation.image_agrees
        and observation.active == observation.expected_active
        and observation.generation == observation.expected_generation,
        to=observation.active == observation.expected_active
        and observation.generation == observation.expected_generation,
    )


@mutation(may_adopt, detects=(readers_agree_on_pair_selector_and_generation,))
def ignore_shared_selector(observation: Adoption) -> None:
    change(observation.active == observation.expected_active, to=True)


@mutation(may_adopt, detects=(readers_agree_on_pair_selector_and_generation,))
def ignore_shared_generation(observation: Adoption) -> None:
    change(observation.generation == observation.expected_generation, to=True)


@mutation(kernel_status, detects=(mismatched_bank_cannot_return_as_preview,))
def trust_internally_consistent_bank(kernel: Kernel, preparation: Optional[str]) -> None:
    change(kernel.parameter != preparation, to=False)


@mutation(kernel_status, detects=(direct_grade_requires_matching_receipts,))
def ignore_active_image(kernel: Kernel) -> None:
    change(kernel.parameter != kernel.active_parameter, to=False)


@mutation(kernel_status, detects=(rendering_requires_current_full_quality,))
def render_preview_quality(kernel: Kernel) -> None:
    change(kernel.quality == "full", to=True)
