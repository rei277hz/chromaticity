from typing import Optional

from invariant_spec import machine, claim, witness, assume, mutation, change
from src.features.grade.policy.compositor import (
    State,
    Event,
    Effects,
    new,
    step,
    accept_completion,
    stage_completion,
    awaiting,
)


machine(State, Event, step, initializers=(new,))


@claim
def incomplete_membership_is_inert(state: State, live: bool) -> None:
    assert step(state, Event("membership", live, complete=False)) == (state, Effects())


@claim
def unchanged_membership_keeps_binding(state: State) -> None:
    observed = Event("membership", live=state.generation is not None)
    assert step(state, observed) == (state, Effects())


@claim
def attachment_requests_fresh_evaluation(serial: int) -> None:
    attached, effects = step(State(serial), Event("membership"))
    assert attached == State(serial + 1, serial + 1)
    assert effects.reevaluate


@claim
def publication_replaces_generation(state: State) -> None:
    assume(state.generation is None or state.generation <= state.serial)
    published, effects = step(state, Event("publish"))
    assert published == State(state.serial + 1, state.serial + 1)
    assert published.generation != state.generation
    assert not effects.reevaluate


@claim
def withdrawal_clears_binding(serial: int, generation: int) -> None:
    bound = State(serial, generation)
    assert step(bound, Event("membership", live=False)) == (State(serial + 1), Effects())
    assert step(bound, Event("publish", live=False)) == (State(serial + 1), Effects())


@claim
def stale_rollback_is_inert(state: State, revision: int, previous: Optional[int]) -> None:
    assume(state.generation is None or revision != state.generation)
    assume(state.generation is not None or revision != state.serial)
    rollback = Event("restore", revision=revision, previous=previous)
    assert step(state, rollback) == (state, Effects())


@claim
def failed_request_retries_with_fresh_generation(serial: int) -> None:
    attached, effects = step(State(serial), Event("membership"))
    withdrawn, ignored = step(attached, Event("restore", revision=attached.serial))
    retried, retry = step(withdrawn, Event("membership"))
    assert effects.reevaluate and ignored == Effects()
    assert withdrawn.generation is None and retry.reevaluate
    assert retried.generation is not None and retried.generation > attached.serial
    assert awaiting(True, False, True, retried.generation, attached.generation)


@claim
def receipt_requires_newer_success(previous: Optional[int], epoch: int, success: bool) -> None:
    assert accept_completion(previous, epoch, success) == (
        success and (previous is None or previous < epoch)
    )


@claim
def staging_preserves_ordered_collection(
    collected: Optional[int], pending: Optional[int], epoch: int, successful: bool
) -> None:
    assume(pending is None or collected is None or pending > collected)
    previous = collected if pending is None else pending
    replace = stage_completion(collected, pending, epoch, successful)
    retained = epoch if replace else pending
    assert replace == accept_completion(previous, epoch, successful)
    assert retained is None or collected is None or retained > collected
    assert not replace or (successful and (pending is None or pending < epoch))


@claim
def incomplete_discovery_stays_pending(
    generation: Optional[int], sampled: Optional[int], pending: bool, visible: bool
) -> None:
    assert awaiting(False, pending, visible, generation, sampled)


@claim
def every_visible_binding_must_match(
    generation: Optional[int], sampled: Optional[int], pending: bool
) -> None:
    after = awaiting(True, pending, True, generation, sampled)
    assert after == (pending or generation is None or sampled != generation)


@claim
def hidden_viewer_can_clear() -> None:
    assert not awaiting(True)


@witness
def visible_publication_can_complete() -> None:
    published, effects = step(new(), Event("publish"))
    assert effects == Effects() and accept_completion(None, 1, True)
    assert not awaiting(True, False, True, published.generation, 1)


@witness
def baked_then_live_needs_fresh_receipt() -> None:
    live = step(new(), Event("publish"))
    baked = step(live[0], Event("publish", live=False))
    restored = step(baked[0], Event("membership"))
    assert restored[1].reevaluate
    assert awaiting(True, False, True, restored[0].generation, live[0].generation)
    assert awaiting(True, False, True, restored[0].generation, baked[0].generation)


@mutation(step, detects=(incomplete_membership_is_inert,))
def detach_on_incomplete_scan(event: Event) -> None:
    change(not event.complete, to=False)


@mutation(step, detects=(stale_rollback_is_inert,))
def restore_over_replacement(event: Event, owner: int) -> None:
    change(event.revision != owner, to=False)


@mutation(accept_completion, detects=(receipt_requires_newer_success,))
def accept_older_completion(previous: Optional[int], epoch: int) -> None:
    change(epoch > previous, to=True)


@mutation(stage_completion, detects=(staging_preserves_ordered_collection,))
def replace_equal_pending_snapshot(pending: Optional[int], epoch: int) -> None:
    change(epoch > pending, to=epoch >= pending)


@mutation(awaiting, detects=(incomplete_discovery_stays_pending,))
def ignore_visibility_uncertainty(complete: bool) -> None:
    change(not complete, to=False)


@mutation(awaiting, detects=(every_visible_binding_must_match,))
def accept_mismatched_generation(generation: Optional[int], sampled: Optional[int]) -> None:
    change(generation != sampled, to=False)
