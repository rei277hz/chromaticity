from typing import Optional

from invariant_spec import assume, change, claim, machine, mutation, witness
from src.features.grade.policy.delivery import (
    State,
    Event,
    Effects,
    new,
    step,
    reader_status,
    stack_install,
)


machine(State, Event, step, initializers=(new,))


@claim
def only_admitted_changed_owner_writes(owned: bool, admitted: bool, changed: bool) -> None:
    after, effect = step(new(), Event("begin", owned, admitted, changed))
    assert (effect.action == "write") == (owned and admitted and changed)
    assert (effect.action == "retry") == (owned and not admitted and changed)
    assert (after.phase == "checking") == (effect.action == "write")


@claim
def adoption_checks_the_existing_reader(owned: bool, admitted: bool, verified: bool) -> None:
    state, effect = step(new(), Event("adopt", owned, admitted))
    after, delivery = step(state, Event("checked", owned, verified=verified))
    assert effect.action != "write"
    assert (effect.action == "verify") == (owned and admitted)
    assert (delivery.action == "deliver") == (owned and admitted and verified)


@claim
def displaced_transaction_is_inert(state: State, event: Event) -> None:
    assume(not event.owned)
    assert step(state, event)[1] == Effects()


@claim
def delivery_requires_readback(event: Event) -> None:
    after, effects = step(State("checking"), event)
    assert (effects.action == "deliver") == (
        event.kind == "checked" and event.owned and event.verified and not event.failed
    )
    assert (after.phase == "delivering") == (effects.action == "deliver")


@claim
def unverified_write_closes(failed: bool, verified: bool) -> None:
    assume(failed or not verified)
    event = Event("checked", True, verified=verified, failed=failed)
    assert step(State("checking"), event)[1].action == "fail_closed"


@claim
def commit_needs_successful_final_readback(state: State, event: Event) -> None:
    assert (step(state, event)[1].action == "commit") == (
        state.phase == "delivering"
        and event.kind == "delivered"
        and event.owned
        and event.verified
        and not event.failed
    )


@claim
def failed_delivery_restores_owned_binding(failed: bool, verified: bool) -> None:
    assume(failed or not verified)
    written, _a = step(new(), Event("begin", True, True))
    delivering, _b = step(written, Event("checked", True, verified=True))
    event = Event("delivered", True, verified=verified, failed=failed)
    assert step(delivering, event) == (State("terminal"), Effects("rollback_and_close"))


@claim
def terminal_is_inert(event: Event) -> None:
    assert step(State("terminal"), event) == (State("terminal"), Effects())


@claim
def current_requires_matching_full_native_reader(
    signature: Optional[str],
    desired: Optional[str],
    applied: Optional[str],
    quality: Optional[str],
    branch: bool,
    output: bool,
    graph: bool,
) -> None:
    result = reader_status(signature, desired, applied, quality, branch, output, graph)
    assert (result == "current") == (
        signature is not None
        and signature == desired
        and signature == applied
        and quality == "full"
        and branch
        and output
        and graph
    )


@witness
def verified_reader_can_commit() -> None:
    written, _a = step(new(), Event("begin", True, True))
    delivering, _b = step(written, Event("checked", True, verified=True))
    assert step(delivering, Event("delivered", True, verified=True))[1].action == "commit"


@mutation(step, detects=(only_admitted_changed_owner_writes,))
def write_without_admission(event: Event) -> None:
    change(not event.admitted, to=False)


@mutation(step, detects=(delivery_requires_readback,))
def deliver_unchecked(event: Event) -> None:
    change(event.failed or not event.verified, to=event.failed)


@mutation(reader_status, detects=(current_requires_matching_full_native_reader,))
def trust_damaged_graph(output: bool, graph: bool) -> None:
    change(not output or not graph, to=not output)


@claim
def rejected_or_superseded_stack_never_swaps(
    owner: bool,
    current: Optional[str],
    desired: Optional[str],
    signature: str,
    proposed: Optional[str],
    quality: str,
    proposed_quality: Optional[str],
    failed: bool,
) -> None:
    allowed = stack_install(
        owner, current, desired, signature, proposed, quality, proposed_quality, failed
    )
    assert allowed == (
        owner
        and current is not None
        and desired == current
        and proposed == signature
        and proposed_quality == quality
        and not failed
    )


@mutation(stack_install, detects=(rejected_or_superseded_stack_never_swaps,))
def accept_different_stack(signature: str, proposed: Optional[str]) -> None:
    change(signature == proposed, to=True)


@mutation(step, detects=(adoption_checks_the_existing_reader,))
def write_during_adoption(event: Event) -> None:
    change(event.kind == "adopt", to=False)
