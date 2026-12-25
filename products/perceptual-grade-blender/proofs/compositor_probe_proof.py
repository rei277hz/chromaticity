from typing import Optional

from invariant_spec import assume, change, claim, invariant, machine, mutation, witness
from src.policy.compositor_probe import (
    State,
    Event,
    Effects,
    new,
    reconcile_branch,
    restore_action,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def bounded_phases(state: State) -> bool:
    return state.phase_index >= 0 and state.phase_index < 12


@claim
def setup_requires_ordered_receipts(state: State, event: Event) -> None:
    after, effect = step(state, event)
    assert (effect.action == "connect_branch") == (
        state.status == "mode" and event.name == "selected"
    )
    assert (effect.action == "set_range") == (
        state.status == "branch" and event.name == "connected"
    )
    assert (effect.action == "start_playback") == (
        state.status == "range" and event.name == "configured"
    )


@claim
def drain_waits_for_all_evaluations(state: State, count: int) -> None:
    assume(state.status == "draining")
    assume(count != 0)
    assert step(state, Event("drain", pending_evaluations=count)) == (state, Effects())


@claim
def cancelled_probe_cannot_advance(state: State) -> None:
    assume(state.status == "draining" and state.reason is not None)
    after, effect = step(state, Event("drain"))
    assert after.phase_index == state.phase_index and effect.action == "restore"


@claim
def failed_restore_still_owns_cleanup(state: State) -> None:
    assume(state.status == "restoring")
    retry, effect = step(state, Event("restore_failed"))
    assert retry.status == "restoring" and effect.action == "restore"


@claim
def verified_restoration_precedes_finalization(state: State, event: Event) -> None:
    assert (step(state, event)[1].action == "finalize") == (
        (state.status == "restoring" and event.name == "restored")
        or (state.status == "complete" and event.name == "retry_finalize")
    )


@claim
def discard_requires_confirmed_displacement(state: State, event: Event) -> None:
    after, effect = step(state, event)
    assert (effect.action == "discard") == (
        (
            state.status not in ("idle", "complete", "displaced")
            and event.name == "displaced"
            and event.displaced
        )
        or (state.status == "displaced" and event.name == "retry_finalize")
    )
    assert effect.action != "discard" or after.status == "displaced"


@claim
def finalization_retry_never_mutates_graph(state: State) -> None:
    after, effect = step(state, Event("retry_finalize"))
    assert after == state and effect.action in (None, "finalize", "discard")


@claim
def lease_requires_verified_restoration(
    links: bool, mode: bool, frame: bool, stopped: bool
) -> None:
    assert (restore_action(links, mode, frame, stopped) == "release") == (
        links and mode and frame and stopped
    )


@witness
def cancelled_probe_can_recover() -> None:
    setup, _a = step(new(), Event("start"))
    draining, _b = step(setup, Event("cancel"))
    restoring, _c = step(draining, Event("drain"))
    retry, _d = step(restoring, Event("restore_failed"))
    assert step(retry, Event("restored"))[1].action == "finalize"


@mutation(step, detects=(drain_waits_for_all_evaluations,))
def skip_drain(event: Event) -> None:
    change(event.pending_evaluations == 0, to=True)


@mutation(restore_action, detects=(lease_requires_verified_restoration,))
def forget_links(links: bool, mode: bool, frame: bool, stopped: bool) -> None:
    change(links and mode and frame and stopped, to=mode and frame and stopped)


@mutation(step, detects=(discard_requires_confirmed_displacement,))
def discard_live_probe(event: Event) -> None:
    change(event.name == "displaced" and event.displaced, to=event.name == "displaced")


@claim
def probe_links_survive_only_a_verified_same_branch(
    leased: bool, verified: bool, requested: bool, original: Optional[bool]
) -> None:
    action = reconcile_branch(leased, verified, requested, original)
    assert (action is None) == (leased and verified and original == requested)
    assert (action == "synchronize") == (not leased or not verified or original != requested)


@mutation(reconcile_branch, detects=(probe_links_survive_only_a_verified_same_branch,))
def mask_changed_selection(
    leased: bool, verified: bool, original: Optional[bool], requested: bool
) -> None:
    change(leased and verified and original == requested, to=leased and original == requested)
