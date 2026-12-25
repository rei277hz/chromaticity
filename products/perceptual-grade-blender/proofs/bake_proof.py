from typing import Optional

from invariant_spec import machine, invariant, claim, witness, mutation, change
from src.features.bake.policy.bake import (
    State,
    Event,
    Effects,
    Output,
    binding_policy,
    new,
    can_enqueue,
    _current,
    step,
    publish_image_validity,
    invalidation_scope,
    input_change,
    restored_source_stale,
    bake_toggle_available,
    persist_source_invalidation,
    output_policy,
)


machine(State, Event, step, initializers=(new,))


@invariant
def request_signature_is_nonempty(state: State) -> bool:
    return state.signature is None or state.signature != ""


@invariant
def idle_has_no_request(state: State) -> bool:
    return state.phase != "idle" or state.signature is None


@invariant
def terminal_has_no_request(state: State) -> bool:
    return state.phase != "terminal" or state.signature is None


@claim
def request_requires_valid_signature(signature: Optional[str]) -> None:
    transition = step(new(), Event("request", signature))
    assert transition[1].action != "enqueue" or (signature is not None and signature != "")


@claim
def queue_is_bounded_and_serial_per_node(count: int, busy: bool) -> None:
    assert can_enqueue(count, busy) == (0 <= count < 8 and not busy)


@claim
def start_requires_queued_phase(state: State, event: Event) -> None:
    transition = step(state, event)
    assert transition[1].action != "start" or (state.phase == "queued" and event.kind == "start")


@claim
def completion_requires_current_signature() -> None:
    queued = step(new(), Event("request", "a"))
    running = step(queued[0], Event("start"))
    stale = step(running[0], Event("completed", current_signature="b", successful=True))
    assert stale[0].phase == "terminal" and stale[1].action == "discard"


@claim
def publication_requires_current_signature() -> None:
    ready = State("ready", "a")
    current = step(ready, Event("publish", current_signature="a"))
    stale = step(ready, Event("publish", current_signature="b"))
    assert (
        current == (State("publishing", "a"), Effects("publish"))
        and stale[0].phase == "terminal"
        and stale[1].action == "discard"
    )


@claim
def publication_failure_authorizes_rollback() -> None:
    transition = step(
        State("publishing", "a"),
        Event("published", current_signature="a", successful=False, error="upload failed"),
    )
    assert (
        transition[0].phase == "restoring"
        and transition[1].action == "rollback"
        and transition[1].error == "upload failed"
    )


@claim
def activation_failure_authorizes_rollback() -> None:
    transition = step(
        State("activating", "a"),
        Event("activated", current_signature="a", successful=False, error="activation failed"),
    )
    assert (
        transition[0].phase == "restoring"
        and transition[1].action == "rollback"
        and transition[1].error == "activation failed"
    )


@claim
def changed_or_unobserved_inputs_force_rollback(signature: Optional[str]) -> None:
    published = step(
        State("publishing", "a"), Event("published", current_signature=signature, successful=True)
    )
    activated = step(
        State("activating", "a"), Event("activated", current_signature=signature, successful=True)
    )
    assert signature == "a" or (
        published[0] == State("restoring")
        and published[1].action == "rollback"
        and activated[0] == State("restoring")
        and activated[1].action == "rollback"
    )


@claim
def restoration_requires_explicit_success(success: bool) -> None:
    result = step(State("restoring"), Event("restored", successful=success))
    assert result == (
        (State("terminal"), Effects("retire"))
        if success
        else (State("containing"), Effects("contain"))
    )


@claim
def containment_requires_all_readers_and_invalid_image(
    invalid: bool,
    complete: bool,
    blocked: bool,
) -> None:
    result = step(
        State("containing"),
        Event(
            "contained", image_invalid=invalid, inventory_complete=complete, readers_blocked=blocked
        ),
    )
    assert result == (
        (State("terminal"), Effects("retire"))
        if invalid and complete and blocked
        else (State("containment_pending"), Effects("retry"))
    )


@claim
def recovery_cannot_republish_or_repeat_rollback(state: State, event: Event) -> None:
    result = step(state, event)
    assert state.phase not in ("restoring", "containing", "containment_pending") or (
        result[1].action in (None, "retire", "contain", "retry", "discard")
        and (result[1].action != "discard" or event.kind == "reset")
        and (
            result[1].action != "retire"
            or (state.phase == "restoring" and event.kind == "restored" and event.successful)
            or (
                state.phase == "containing"
                and event.kind == "contained"
                and event.image_invalid
                and event.inventory_complete
                and event.readers_blocked
            )
        )
    )


@claim
def only_lifecycle_reset_discards_pending_containment(event: Event) -> None:
    result = step(State("containment_pending"), event)
    assert result == (
        (State("terminal"), Effects("discard"))
        if event.kind == "reset"
        else (
            (State("containing"), Effects("contain"))
            if event.kind == "retry_containment"
            else (State("containment_pending"), Effects())
        )
    )


@claim
def image_validity_requires_verified_metadata_and_clean_pack(
    packed: bool,
    verified: bool,
) -> None:
    assert publish_image_validity(packed, verified) == (packed and verified)


@claim
def incomplete_batches_cover_all_tracked_sources(complete: bool, matched: bool) -> None:
    scope = invalidation_scope(complete, matched)
    assert (scope == "all") == (not complete)
    assert (scope == "matched") == (complete and matched)
    assert (scope is None) == (complete and not matched)


@claim
def input_receipts_require_unchanged_live_sources(
    same_ids: bool, same_route: bool, revised: bool, dirty: bool
) -> None:
    change_kind = input_change(same_ids, same_route, revised, dirty)
    assert (change_kind is None) == (same_ids and not revised and not dirty)
    assert (change_kind == "source") == (revised or dirty or (same_route and not same_ids))
    assert (change_kind == "route") == (
        not same_ids and not same_route and not revised and not dirty
    )


@claim
def restoration_needs_an_unchanged_source_baseline(
    matches: Optional[bool],
    pending: bool,
) -> None:
    assert restored_source_stale(matches, pending) == (pending or matches is None or not matches)


@claim
def input_change_cancels_running_request() -> None:
    transition = step(State("running", "a"), Event("invalidate", current_signature="b"))
    assert (
        transition[0].phase == "cancelling"
        and transition[0].signature == "a"
        and transition[1].action == "cancel"
    )


@claim
def input_change_discards_queued_result() -> None:
    transition = step(State("queued", "a"), Event("invalidate", current_signature="b"))
    assert transition[0].phase == "terminal" and transition[1].action == "discard"


@claim
def pause_requests_cooperative_cancellation() -> None:
    paused = step(State("running", "a"), Event("pause"))
    duplicate = step(paused[0], Event("pause"))
    assert paused == (State("pausing", "a"), Effects("cancel")) and duplicate == (
        paused[0],
        Effects(),
    )


@claim
def resume_requires_current_retired_request(current: Optional[str]) -> None:
    paused = State("pausing", "a")
    resume = step(paused, Event("cancelled", current_signature=current))
    assert resume == (
        (State("queued", "a"), Effects("requeue"))
        if current == "a"
        else (State("terminal"), Effects("discard"))
    )


@claim
def invalidated_pause_cannot_resume() -> None:
    invalidated = step(State("pausing", "a"), Event("invalidate", current_signature="b"))
    retired = step(invalidated[0], Event("cancelled", current_signature="a"))
    assert invalidated == (State("cancelling", "a"), Effects()) and retired == (
        State("terminal"),
        Effects("retire"),
    )


@claim
def terminal_receipts_are_inert() -> None:
    transition = step(State("terminal"), Event("completed", current_signature="a", successful=True))
    assert transition == (State("terminal"), Effects())


@claim
def valid_artifact_remains_baked() -> None:
    output = output_policy(True, True)
    assert output == Output("baked")


@claim
def source_invalidation_requires_tracked_receipt(
    has_receipt: bool,
    source_changed: bool,
) -> None:
    authorized = persist_source_invalidation(has_receipt, source_changed)
    assert authorized == (has_receipt and source_changed)


@claim
def toggle_requires_valid_artifact_and_live_kernel(
    valid: bool,
    live_error: Optional[str],
) -> None:
    available = bake_toggle_available(valid, live_error)
    assert available == (valid and live_error is None)


@claim
def manual_bypass_selects_live_output() -> None:
    output = output_policy(False, True)
    assert output == Output("live")


@claim
def shared_image_binding_requires_valid_matching_route() -> None:
    valid = binding_policy("route", True, True)
    invalid_image = binding_policy("route", False, True)
    wrong_domain = binding_policy("route", True, False)
    assert (
        valid.receipt_signature == "route"
        and invalid_image.receipt_signature is None
        and wrong_domain.receipt_signature is None
    )


@claim
def invalid_selected_image_fails_closed() -> None:
    output = output_policy(True, False)
    assert output.mode == "error" and output.error is not None


@claim
def live_failure_overrides_baked_output(artifact_valid: bool) -> None:
    output = output_policy(True, artifact_valid, "kernel lost")
    assert output.mode == "error" and output.error == "kernel lost"


@witness
def same_route_replacement_rejects_completed_bake() -> None:
    replaced = input_change(False, True, False, False)
    current = "a" if replaced is None else None
    result = step(State("ready", "a"), Event("publish", current_signature=current))
    assert persist_source_invalidation(True, replaced == "source")
    assert result == (State("terminal"), Effects("discard"))


@witness
def failed_restoration_retries_only_containment() -> None:
    failed = step(State("activating", "a"), Event("activated", successful=False))
    restore = step(failed[0], Event("restored", successful=False))
    incomplete = step(restore[0], Event("contained", image_invalid=True, readers_blocked=True))
    retry = step(incomplete[0], Event("retry_containment"))
    done = step(
        retry[0],
        Event("contained", image_invalid=True, inventory_complete=True, readers_blocked=True),
    )
    assert (
        failed[1].action == "rollback"
        and restore[1].action == "contain"
        and incomplete[1].action == "retry"
        and retry[1].action == "contain"
        and done == (State("terminal"), Effects("retire"))
    )


@witness
def request_runs_and_publishes() -> None:
    queued = step(new(), Event("request", "a"))
    running = step(queued[0], Event("start"))
    ready = step(running[0], Event("completed", current_signature="a", successful=True))
    publishing = step(ready[0], Event("publish", current_signature="a"))
    activating = step(publishing[0], Event("published", current_signature="a", successful=True))
    done = step(activating[0], Event("activated", current_signature="a", successful=True))
    assert (
        queued[1].action == "enqueue"
        and running[1].action == "start"
        and ready[0].phase == "ready"
        and publishing[1].action == "publish"
        and activating[0].phase == "activating"
        and activating[1].action == "activate"
        and done[0].phase == "terminal"
        and done[1].action == "retire"
    )


@witness
def failed_request_retires_without_publishing() -> None:
    failed = step(
        State("running", "a"), Event("completed", successful=False, error="worker failed")
    )
    assert (
        failed[0].phase == "terminal"
        and failed[1].action == "retire"
        and failed[1].error == "worker failed"
    )


@mutation(step, detects=(restoration_requires_explicit_success,))
def retire_failed_restoration(event: Event) -> None:
    change(
        (
            (State("terminal"), Effects("retire"))
            if event.successful
            else (State("containing"), Effects("contain"))
        ),
        to=(State("terminal"), Effects("retire")),
    )


@mutation(step, detects=(containment_requires_all_readers_and_invalid_image,))
def ignore_incomplete_reader_inventory(event: Event) -> None:
    change(
        event.image_invalid and event.inventory_complete and event.readers_blocked,
        to=event.image_invalid and event.readers_blocked,
    )


@mutation(step, detects=(containment_requires_all_readers_and_invalid_image,))
def skip_failed_reader_blocks(event: Event) -> None:
    change(
        event.image_invalid and event.inventory_complete and event.readers_blocked,
        to=event.image_invalid and event.inventory_complete,
    )


@mutation(step, detects=(containment_requires_all_readers_and_invalid_image,))
def allow_valid_image_after_failed_rollback(event: Event) -> None:
    change(
        event.image_invalid and event.inventory_complete and event.readers_blocked,
        to=event.inventory_complete and event.readers_blocked,
    )


@mutation(step, detects=(only_lifecycle_reset_discards_pending_containment,))
def discard_recovery_on_close(event: Event) -> None:
    change(event.kind == "reset", to=event.kind in ("reset", "close"))


@mutation(restored_source_stale, detects=(restoration_needs_an_unchanged_source_baseline,))
def forget_pending_source_edit_on_restoration(
    baseline_matches: Optional[bool],
    pending: bool,
) -> None:
    change(
        pending or baseline_matches is None or not baseline_matches,
        to=baseline_matches is None or not baseline_matches,
    )


@mutation(invalidation_scope, detects=(incomplete_batches_cover_all_tracked_sources,))
def trust_partial_update_batch(complete: bool) -> None:
    change(not complete, to=False)


@mutation(input_change, detects=(input_receipts_require_unchanged_live_sources,))
def forget_replaced_input_identity(same_route: bool, same_ids: bool) -> None:
    change(same_route and not same_ids, to=False)


@mutation(input_change, detects=(input_receipts_require_unchanged_live_sources,))
def persist_reversible_route_change() -> None:
    change("route", to="source")


@mutation(
    publish_image_validity,
    detects=(image_validity_requires_verified_metadata_and_clean_pack,),
)
def skip_metadata_verification(packed_clean: bool, metadata_verified: bool) -> None:
    change(packed_clean and metadata_verified, to=packed_clean)


@mutation(
    _current,
    detects=(
        completion_requires_current_signature,
        publication_requires_current_signature,
    ),
)
def skip_current_signature_check(state: State, event: Event) -> None:
    change(event.current_signature == state.signature, to=True)


@mutation(output_policy, detects=(valid_artifact_remains_baked,))
def select_live_for_valid_bake() -> None:
    change(Output("baked"), to=Output("live"))


@mutation(output_policy, detects=(invalid_selected_image_fails_closed,))
def allow_invalid_artifact(artifact_valid: bool) -> None:
    change(not artifact_valid, to=False)


@mutation(output_policy, detects=(live_failure_overrides_baked_output,))
def drop_live_error_guard(live_error: Optional[str]) -> None:
    change(live_error is not None, to=False)


@mutation(persist_source_invalidation, detects=(source_invalidation_requires_tracked_receipt,))
def drop_source_tracking_requirement(has_receipt: bool, source_changed: bool) -> None:
    change(has_receipt and source_changed, to=source_changed)


@mutation(bake_toggle_available, detects=(toggle_requires_valid_artifact_and_live_kernel,))
def allow_invalid_toggle(artifact_valid: bool, live_error: Optional[str]) -> None:
    change(live_error is None and artifact_valid, to=True)
