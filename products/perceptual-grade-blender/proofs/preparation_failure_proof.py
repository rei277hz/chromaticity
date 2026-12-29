from invariant_spec import machine, claim, witness, assume, mutation, change
from src.policy.preparation_failure import State, Event, Effects, new, step, work


machine(State, Event, step, initializers=(new,))


@claim
def failed_coordinator_never_prepares(failed: bool, protected: bool) -> None:
    assert (work(failed, protected).action == "prepare") == (not failed)
    assert (work(failed, protected).action == "demand") == (failed and not protected)


@claim
def only_admitted_turn_protects(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert (effects.action == "protect") == (
        event.current and event.kind == "turn" and state.phase == "pending" and event.admitted
    )
    assert effects.action != "protect" or after.phase == "protecting"


@claim
def incomplete_protection_retries(event: Event) -> None:
    assume(event.kind == "verified" and event.current)
    assume(not event.same_generation or not event.complete or not event.protected)
    assert step(State("protecting"), event) == (new(), Effects())


@claim
def acknowledgement_requires_verified_pass(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert (effects.action == "acknowledge") == (
        state.phase == "protecting"
        and event.kind == "verified"
        and event.current
        and event.same_generation
        and event.complete
        and event.protected
    )
    assert (after.phase == "delivered") == (
        effects.action == "acknowledge"
        or state.phase == "delivered"
        and not (event.current and event.kind == "demand")
    )


@claim
def displaced_receipts_are_inert(state: State, event: Event) -> None:
    assume(not event.current)
    assert step(state, event) == (state, Effects())


@claim
def new_reader_requires_another_pass(state: State) -> None:
    pending, effects = step(state, Event("demand"))
    assert pending == new() and effects == Effects()
    assert step(
        pending, Event("verified", same_generation=True, complete=True, protected=True)
    ) == (new(), Effects())


@witness
def retry_after_blocked_and_partial_pass() -> None:
    blocked, wait = step(new(), Event("turn"))
    first, protect = step(blocked, Event("turn", admitted=True))
    pending, retry = step(first, Event("verified", same_generation=True, protected=True))
    second, repeat = step(pending, Event("turn", admitted=True))
    done, ack = step(second, Event("verified", same_generation=True, complete=True, protected=True))
    assert wait == Effects() and protect.action == "protect" and retry == Effects()
    assert repeat.action == "protect" and done.phase == "delivered" and ack.action == "acknowledge"


@mutation(step, detects=(only_admitted_turn_protects,))
def bypass_admission(event: Event) -> None:
    change(event.admitted, to=True)


@mutation(step, detects=(acknowledgement_requires_verified_pass,))
def ignore_unreadable_owners(event: Event) -> None:
    change(event.complete, to=True)


@mutation(step, detects=(incomplete_protection_retries,))
def ignore_lifecycle_change(event: Event) -> None:
    change(event.same_generation, to=True)


@mutation(step, detects=(incomplete_protection_retries,))
def ignore_unprotected_outputs(event: Event) -> None:
    change(event.protected, to=True)


@mutation(step, detects=(displaced_receipts_are_inert,))
def accept_displaced_receipts(event: Event) -> None:
    change(not event.current, to=False)


@mutation(work, detects=(failed_coordinator_never_prepares,))
def retry_failed_coordinator(failed: bool) -> None:
    change(not failed, to=True)
