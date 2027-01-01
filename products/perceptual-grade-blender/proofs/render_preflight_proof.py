from invariant_spec import (
    machine,
    contract,
    ensures,
    claim,
    witness,
    assume,
    mutation,
    change,
    invariant,
)
from src.policy.render_preflight import (
    State,
    Event,
    Effects,
    new,
    _failure,
    step,
    TicketEvent,
    ticket_effect,
)


machine(State, Event, step, initializers=(new,))


@invariant
def only_failed_frames_have_diagnostics(state: State) -> bool:
    return (state.phase == "failed") == (state.error is not None)


@contract(new)
def new_contract(scene_identity: int, frame: int, subframe: str, result: State) -> None:
    ensures(result.phase == "waiting")
    ensures(
        result.scene_identity == scene_identity
        and result.frame == frame
        and result.subframe == subframe
    )


@claim
def only_queued_ticket_can_claim_idle_slot(state: State, event: TicketEvent) -> None:
    assert ticket_effect(state, event).action != "claim" or (
        event.kind == "claim"
        and event.position == "queued"
        and not event.occupied
        and not event.delivered
    )


@claim
def entry_and_publication_require_exclusive_current_ticket(
    state: State,
    event: TicketEvent,
) -> None:
    action = ticket_effect(state, event).action
    assert (action != "enter" and action != "publish") or (
        action == event.kind
        and state.phase == "waiting"
        and event.position == "active"
        and event.lease_epoch is not None
        and event.observed_epoch == event.lease_epoch
        and not event.lease_conflict
        and not event.delivered
        and not event.invalidated
        and not event.blocked
        and event.entered == (action == "publish")
    )


@claim
def only_waiting_workers_can_retry_before_entry(state: State, event: TicketEvent) -> None:
    assert ticket_effect(state, event).action != "requeue" or (
        event.kind == "defer"
        and event.worker
        and not event.entered
        and state.phase == "waiting"
        and event.position == "active"
        and not event.delivered
        and not event.invalidated
        and event.lease_epoch is not None
        and event.observed_epoch == event.lease_epoch
    )


@claim
def cancellation_detaches_exact_lease_only(state: State, event: TicketEvent) -> None:
    assume(event.kind == "cancel")
    assert (ticket_effect(state, event).action == "detach") == (
        not event.delivered
        and (event.position == "active" or event.position == "queued")
        and event.lease_epoch is not None
        and event.observed_epoch == event.lease_epoch
    )


@claim
def revocation_requires_current_failure_authority(state: State, event: TicketEvent) -> None:
    assert ticket_effect(state, event).action != "revoke" or (
        event.kind == "finish"
        and state.phase == "failed"
        and not event.invalidated
        and not event.delivered
        and not event.failure_handled
        and not event.lease_conflict
        and event.lease_epoch is not None
        and event.observed_epoch == event.lease_epoch
        and (event.position == "active" or (event.position == "queued" and not event.occupied))
    )


@claim
def failure_writes_require_exclusive_current_ticket(state: State, event: TicketEvent) -> None:
    assume(event.kind == "protect")
    assert (ticket_effect(state, event).action == "protect") == (
        state.phase == "failed"
        and not event.blocked
        and not event.invalidated
        and not event.delivered
        and not event.lease_conflict
        and event.lease_epoch is not None
        and event.observed_epoch == event.lease_epoch
        and (event.position == "active" or (event.position == "queued" and not event.occupied))
    )


@claim
def live_failure_revokes_before_delivery(state: State, event: TicketEvent) -> None:
    assume(state.phase == "failed")
    assume(event.kind == "finish")
    assume(event.position == "active")
    assume(not event.delivered and not event.invalidated and not event.lease_conflict)
    assume(event.lease_epoch is not None and event.observed_epoch == event.lease_epoch)
    assert ticket_effect(state, event).action == ("deliver" if event.failure_handled else "revoke")


@claim
def delivery_requires_owned_terminal_receipt(state: State, event: TicketEvent) -> None:
    assert ticket_effect(state, event).action != "deliver" or (
        event.kind == "finish"
        and state.phase != "waiting"
        and not event.delivered
        and (event.position == "active" or event.position == "queued")
    )


@claim
def delivered_tickets_are_inert(state: State, event: TicketEvent) -> None:
    assume(event.delivered)
    assert ticket_effect(state, event) == Effects()


@claim
def release_requires_correlated_exact_publication(state: State, event: Event) -> None:
    assume(state.phase == "waiting")
    transition = step(state, event)
    assert transition[1].action != "release" or (
        event.kind == "published"
        and event.inventory_complete
        and event.bindings_verified
        and event.scene_identity == state.scene_identity
        and event.frame == state.frame
        and event.subframe == state.subframe
        and event.signature is not None
        and event.error is None
        and event.published_signature == event.signature
        and transition[0].phase == "released"
    )


@claim
def terminal_receipts_are_inert(state: State, event: Event) -> None:
    assume(state.phase != "waiting")
    assert step(state, event) == (state, Effects())


@claim
def missing_or_changed_scene_time_fails_closed(state: State, event: Event) -> None:
    assume(state.phase == "waiting")
    assume(event.kind == "published")
    assume(
        event.scene_identity != state.scene_identity
        or event.frame != state.frame
        or event.subframe != state.subframe
    )
    transition = step(state, event)
    assert transition[0].phase == "failed" and transition[1].action == "fail"


@claim
def publication_mismatch_fails_closed(state: State, event: Event) -> None:
    assume(state.phase == "waiting")
    assume(event.kind == "published")
    assume(event.scene_identity == state.scene_identity)
    assume(event.frame == state.frame)
    assume(event.subframe == state.subframe)
    assume(
        event.published_signature != event.signature
        or event.error is not None
        or event.signature is None
    )
    transition = step(state, event)
    assert transition[0].phase == "failed" and transition[1].action == "fail"


@claim
def failure_event_fails_closed(state: State, event: Event) -> None:
    assume(state.phase == "waiting")
    assume(event.kind == "failed")
    transition = step(state, event)
    assert (
        transition[0].phase == "failed"
        and transition[1].action == "fail"
        and transition[0].error
        == (event.error if event.error is not None else "Grade render preflight failed")
    )


@claim
def failure_preserves_frame_and_diagnostic(state: State, error: str) -> None:
    failed, effect = _failure(state, error)
    assert failed == State("failed", state.scene_identity, state.frame, state.subframe, error)
    assert effect == Effects("fail")


@claim
def publication_failure_preserves_diagnostic_order(state: State, event: Event) -> None:
    assume(state.phase == "waiting" and event.kind == "published")
    after, effect = step(state, event)
    assert after.error == (
        "Incomplete Grade inventory during render preflight"
        if not event.inventory_complete
        else "Render preflight observation changed"
        if event.scene_identity != state.scene_identity
        or event.frame != state.frame
        or event.subframe != state.subframe
        else event.error
        if event.error is not None
        else "Published Grade does not match this render frame"
        if event.signature is None or event.published_signature != event.signature
        else "Grade bindings were not verified for this render frame"
        if not event.bindings_verified
        else None
    )
    assert (effect.action == "fail") == (after.error is not None)


@claim
def unverified_bindings_block_the_frame(state: State, event: Event) -> None:
    assume(state.phase == "waiting" and event.kind == "published" and not event.bindings_verified)
    assert step(state, event)[0].phase == "failed" and step(state, event)[1].action == "fail"


@claim
def incomplete_render_inventory_fails_closed(state: State, event: Event) -> None:
    assume(state.phase == "waiting" and event.kind == "published" and not event.inventory_complete)
    assert step(state, event)[0].phase == "failed" and step(state, event)[1].action == "fail"


@witness
def current_ticket_can_enter_and_publish() -> None:
    waiting = new(20, 17, "0x0.0p+0")
    claim_result = ticket_effect(waiting, TicketEvent("claim", "queued", 3, 3))
    entry = ticket_effect(waiting, TicketEvent("enter", "active", 3, 3))
    publish = ticket_effect(waiting, TicketEvent("publish", "active", 3, 3, entered=True))
    assert (
        claim_result.action == "claim" and entry.action == "enter" and publish.action == "publish"
    )


@witness
def failed_ticket_cannot_revoke_replacement() -> None:
    failed = step(new(20, 17, "0x0.0p+0"), Event("failed"))[0]
    live = ticket_effect(failed, TicketEvent("finish", "active", 3, 3))
    replacement = ticket_effect(failed, TicketEvent("finish", "active", 3, 4))
    invalidated = ticket_effect(failed, TicketEvent("finish", "active", 3, 3, invalidated=True))
    assert (
        live.action == "revoke"
        and replacement.action == "deliver"
        and invalidated.action == "deliver"
    )


@witness
def matching_frame_releases_after_exact_publication() -> None:
    waiting = new(20, 17, "0x0.0p+0")
    released = step(
        waiting,
        Event(
            "published",
            20,
            17,
            "0x0.0p+0",
            signature="grade-17",
            published_signature="grade-17",
            inventory_complete=True,
            bindings_verified=True,
        ),
    )
    assert released == (State("released", 20, 17, "0x0.0p+0"), Effects("release"))


@witness
def previous_frame_observation_fails_closed() -> None:
    waiting = new(20, 18, "0x0.0p+0")
    stale = step(
        waiting,
        Event(
            "published",
            20,
            17,
            "0x0.0p+0",
            signature="grade-17",
            published_signature="grade-17",
            inventory_complete=True,
            bindings_verified=True,
        ),
    )
    assert stale[0].phase == "failed" and stale[1].action == "fail"


@witness
def equal_partial_inventories_cannot_release() -> None:
    waiting = new(20, 17, "0x0.0p+0")
    partial = step(
        waiting,
        Event(
            "published",
            20,
            17,
            "0x0.0p+0",
            signature="same",
            published_signature="same",
            bindings_verified=True,
        ),
    )
    assert partial[0].phase == "failed" and partial[1].action == "fail"


@mutation(
    ticket_effect,
    detects=(
        revocation_requires_current_failure_authority,
        entry_and_publication_require_exclusive_current_ticket,
    ),
)
def accept_replacement_lease(event: TicketEvent) -> None:
    change(event.observed_epoch == event.lease_epoch, to=True)


@mutation(ticket_effect, detects=(revocation_requires_current_failure_authority,))
def authorize_invalidated_ticket(event: TicketEvent) -> None:
    change(not event.invalidated, to=True)


@mutation(ticket_effect, detects=(only_waiting_workers_can_retry_before_entry,))
def retry_inline_preflight(event: TicketEvent) -> None:
    change(event.worker, to=True)


@mutation(ticket_effect, detects=(live_failure_revokes_before_delivery,))
def signal_before_revocation(event: TicketEvent) -> None:
    change(not event.failure_handled, to=False)


@mutation(
    step,
    detects=(
        release_requires_correlated_exact_publication,
        publication_mismatch_fails_closed,
    ),
)
def release_accepts_unpublished_signature(event: Event) -> None:
    change(event.published_signature != event.signature, to=False)


@mutation(
    step,
    detects=(
        release_requires_correlated_exact_publication,
        missing_or_changed_scene_time_fails_closed,
    ),
)
def release_accepts_changed_scene_time(state: State, event: Event) -> None:
    change(
        (
            event.scene_identity != state.scene_identity
            or event.frame != state.frame
            or event.subframe != state.subframe
        ),
        to=False,
    )


@mutation(step, detects=(incomplete_render_inventory_fails_closed,))
def release_on_incomplete_inventory(event: Event) -> None:
    change(not event.inventory_complete, to=False)


@mutation(_failure, detects=(failure_preserves_frame_and_diagnostic,))
def discard_failure_diagnostic(error: str) -> None:
    change(error, to=None)


@mutation(step, detects=(unverified_bindings_block_the_frame,))
def trust_cached_render_bindings(event: Event) -> None:
    change(not event.bindings_verified, to=False)


@mutation(ticket_effect, detects=(failure_writes_require_exclusive_current_ticket,))
def overwrite_concurrent_reader(event: TicketEvent) -> None:
    change(not event.blocked, to=True)
