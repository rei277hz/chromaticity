from typing import Optional

from invariant_spec import machine, invariant, claim, witness, assume, mutation, change
from src.features.bake.policy.bake import (
    State,
    Event,
    Effects,
    Output,
    binding_policy,
    new,
    can_enqueue,
    can_cancel,
    next_turn,
    can_overtake,
    reader_owned,
    restoration_allowed,
    reader_verified,
    containment_verified,
    reader_retry,
    reader_observation,
    reader_inventory,
    _current,
    step,
    publish_image_validity,
    invalidation_scope,
    source_action,
    source_receipt,
    restore_sources,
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
def cancel_button_tracks_withdrawable_request(state: State, same_request: bool) -> None:
    after, effects = step(state, Event("invalidate"))
    assert can_cancel(state, same_request) == (
        same_request
        and (
            effects.action == "discard"
            or (state.phase != "cancelling" and after.phase == "cancelling")
        )
    )


@claim
def start_requires_current_snapshot(state: State, event: Event) -> None:
    transition = step(state, event)
    assert transition[1].action != "start" or (
        state.phase == "frozen"
        and event.kind == "advance"
        and state.signature is not None
        and state.signature == event.current_signature
    )


@invariant
def snapshot_ownership_requires_request(state: State) -> bool:
    return (
        state.phase
        not in (
            "queued",
            "checking",
            "freezing",
            "frozen",
            "running",
            "pausing",
            "cancelling",
            "ready",
        )
        or state.signature is not None
    )


@claim
def freeze_requires_current_kernels(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action != "freeze" or (
        state.phase == "checking"
        and event.kind == "freeze"
        and event.kernels_verified
        and state.signature is not None
        and state.signature == event.current_signature
        and after.phase == "freezing"
    )
    assert effects.action != "retain" or (
        state.phase == "freezing"
        and event.kind == "frozen"
        and event.kernels_verified
        and state.signature is not None
        and state.signature == event.current_signature
        and after.phase == "frozen"
    )


@claim
def only_verified_freeze_or_retired_pause_can_own_snapshot(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert (
        after.phase != "frozen"
        or state.phase == "frozen"
        or (
            state.signature is not None
            and state.signature == event.current_signature
            and (
                (
                    state.phase == "freezing"
                    and event.kind == "frozen"
                    and event.kernels_verified
                    and effects.action == "retain"
                )
                or (
                    state.phase == "pausing"
                    and event.kind == "cancelled"
                    and effects.action == "requeue"
                )
            )
        )
    )


@claim
def preparation_cannot_authorize_obsolete_capture(
    before: Optional[str],
    after: Optional[str],
    ready: bool,
    verified: bool,
) -> None:
    checking = step(State("queued", "a"), Event("prepared", current_signature="a", successful=True))
    freezing = step(checking[0], Event("freeze", current_signature=before, kernels_verified=ready))
    frozen = step(freezing[0], Event("frozen", current_signature=after, kernels_verified=verified))
    dispatch = step(frozen[0], Event("advance", current_signature="a"))
    assert (dispatch[1].action == "start") == (
        ready and verified and before == "a" and after == "a"
    )


@claim
def withdrawal_matches_changed_inputs_only(state: State, event: Event) -> None:
    assume(event.kind == "invalidate")
    assert step(state, event) == (
        (state, Effects())
        if event.current_signature == state.signature
        else step(state, Event("close"))
    )


@claim
def withdrawal_preserves_physical_ownership(state: State) -> None:
    assume(state.phase in ("running", "pausing", "cancelling"))
    assert step(state, Event("close")) == (
        State("cancelling", state.signature),
        Effects("cancel" if state.phase == "running" else None),
    )


@claim
def withdrawal_during_freeze_cannot_dispatch(receipt: Event) -> None:
    withdrawn = step(State("freezing", "a"), Event("invalidate"))
    result = step(withdrawn[0], receipt)
    assert withdrawn == (State("terminal"), Effects("discard"))
    assert result == (State("terminal"), Effects())


@claim
def withdrawal_during_publication_forces_rollback() -> None:
    publishing = step(State("publishing", "a"), Event("invalidate"))
    activating = step(State("activating", "a"), Event("close"))
    published = step(publishing[0], Event("published", current_signature="a", successful=True))
    activated = step(activating[0], Event("activated", current_signature="a", successful=True))
    assert published[1].action == "rollback" and activated[1].action == "rollback"


@claim
def cancellation_during_submission_reaches_the_new_handle() -> None:
    cancelled = step(State("running", "a"), Event("invalidate"))
    paused = step(State("running", "a"), Event("pause"))
    submitted = step(cancelled[0], Event("submitted"))
    held = step(paused[0], Event("submitted"))
    assert submitted == (State("cancelling", "a"), Effects("cancel"))
    assert held == (State("pausing", "a"), Effects("cancel"))


@claim
def snapshot_receipts_preserve_accepted_signature(signature: str) -> None:
    freeze = step(
        State("checking", signature),
        Event("freeze", current_signature=signature, kernels_verified=True),
    )
    receipt = step(
        freeze[0],
        Event("frozen", current_signature=signature, kernels_verified=True),
    )
    dispatch = step(receipt[0], Event("advance", current_signature=signature))
    assert receipt[0] == State("frozen", signature)
    assert dispatch == (State("running", signature), Effects("start"))


@claim
def only_verified_completion_schedules_publication(signature: Optional[str], success: bool) -> None:
    after, effects = step(
        State("running", "a"),
        Event("completed", current_signature=signature, successful=success),
    )
    assert (effects.action == "queue_publication") == (signature == "a" and success)
    assert (after.phase == "ready") == (signature == "a" and success)


@claim
def reader_retry_retains_only_current_work(
    current: bool,
    requeued: bool,
    delivered: bool,
) -> None:
    assert reader_retry(current, requeued, delivered) == (current and (requeued or not delivered))


@claim
def lifecycle_displaces_native_transactions(state: State) -> None:
    after, effects = step(state, Event("reset"))
    assert (effects.action == "discard") == (
        state.phase
        in ("publishing", "activating", "restoring", "containing", "containment_pending")
    )
    assert effects.action != "discard" or after.phase == "terminal"
    assert state.phase not in ("running", "pausing", "cancelling") or after == state


@claim
def persistent_recovery_shares_service(last_publication: bool) -> None:
    first = next_turn(True, True, last_publication)
    second = next_turn(True, True, first == "publish")
    assert (first == "publish" and second == "work") or (first == "work" and second == "publish")


@claim
def only_independent_requests_may_overtake(
    known: bool,
    same_destination: bool,
    reads_previous: bool,
    previous_reads: bool,
) -> None:
    allowed = can_overtake(known, same_destination, reads_previous, previous_reads)
    assert allowed == (known and not same_destination and not reads_previous and not previous_reads)


@claim
def missing_bake_reader_requires_current_inventory(
    current: bool, complete: bool, present: bool
) -> None:
    action = reader_inventory(current, complete, present)
    assert (action == "forget") == (current and complete and not present)
    assert (action == "reconcile") == (current and complete and present)
    assert (action == "retry") == (current and not complete)
    assert current or action is None


@claim
def replacement_request_survives_nested_bake_observation(
    current: bool, same: bool, requeued: bool, job: bool
) -> None:
    action = reader_observation(current, same, requeued, job)
    assert (action == "check_request") == (current and same and not requeued and job)
    assert (action == "synchronize") == (current and same and not requeued and not job)
    assert (action == "retry") == (current and (not same or requeued))
    assert current or action is None


@mutation(reader_observation, detects=(replacement_request_survives_nested_bake_observation,))
def invalidate_replacement_job(same_request: bool) -> None:
    change(not same_request, to=False)


@claim
def reader_write_requires_ownership(generation: bool, bound: bool, operation: bool) -> None:
    assert reader_owned(generation, bound, operation) == (generation and bound and operation)


@claim
def rollback_requires_unchanged_inventory(
    generation: bool,
    operation: bool,
    complete: bool,
    readers: bool,
) -> None:
    allowed = restoration_allowed(generation, operation, complete, readers)
    assert allowed == (generation and operation and complete and readers)


@claim
def reader_restoration_requires_readback(receipt: bool, selection: bool, binding: bool) -> None:
    assert reader_verified(receipt, selection, binding) == (receipt and selection and binding)


@claim
def containment_requires_fresh_readback(
    blocked: bool,
    same_generation: bool,
    verified: bool,
) -> None:
    settled = containment_verified(blocked, same_generation, verified)
    assert settled == (blocked and same_generation and verified)


@claim
def completion_requires_current_signature() -> None:
    queued = step(new(), Event("request", "a"))
    checking = step(queued[0], Event("prepared", current_signature="a", successful=True))
    freezing = step(checking[0], Event("freeze", current_signature="a", kernels_verified=True))
    frozen = step(freezing[0], Event("frozen", current_signature="a", kernels_verified=True))
    running = step(frozen[0], Event("advance", current_signature="a"))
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
def only_receipt_dependencies_persist(receipt: bool, request: bool) -> None:
    action = source_action(receipt, request)
    assert (action == "persist") == receipt
    assert (action == "recheck") == (request and not receipt)
    assert (action is None) == (not request and not receipt)


@claim
def source_warning_retains_nested_edits(current: bool, requeued: bool, verified: bool) -> None:
    action = source_receipt(current, requeued, verified)
    assert (action == "forget") == (current and not requeued and verified)
    assert (action == "retry") == (current and not requeued and not verified)
    assert (action is None) == (not current or requeued)


@mutation(source_receipt, detects=(source_warning_retains_nested_edits,))
def retire_newer_warning(requeued: bool) -> None:
    change(requeued, to=False)


@claim
def rollback_preserves_each_reader_warning(matches: Optional[bool], prior_pending: bool) -> None:
    owner = restore_sources(True, False)
    sibling = restore_sources(matches, prior_pending)
    assert (sibling.binding == "restore") == (matches is not None)
    assert sibling.invalidate == (prior_pending or matches is None or not matches)
    assert sibling.requeue == prior_pending
    assert owner.binding == "restore" and not owner.invalidate


@claim
def replacement_edit_cancels_without_spoiling_original() -> None:
    after, effect = step(State("queued", "b"), Event("invalidate"))
    assert source_action(False, True) == "recheck"
    assert after.phase == "terminal" and effect.action == "discard"
    assert not restore_sources(True, False).invalidate
    assert restore_sources(False, False).invalidate


@mutation(source_action, detects=(only_receipt_dependencies_persist,))
def conflate_request_and_receipt(receipt: bool, request: bool) -> None:
    change(receipt, to=receipt or request)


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
        (State("frozen", "a"), Effects("requeue"))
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
    valid = binding_policy("route", True, True, True)
    invalid_image = binding_policy("route", False, True, True)
    wrong_domain = binding_policy("route", True, False, True)
    assert (
        valid.receipt_signature == "route"
        and invalid_image.receipt_signature is None
        and wrong_domain.receipt_signature is None
    )


@claim
def explicit_image_binding_preserves_successor(
    generation: bool, same_image: bool, same_baseline: bool, signature: Optional[str]
) -> None:
    current = reader_owned(generation, same_image, same_baseline)
    effect = binding_policy(signature, True, True, current)
    assert (effect.receipt_signature is not None) == (
        generation and same_image and same_baseline and signature is not None
    )


@mutation(binding_policy, detects=(explicit_image_binding_preserves_successor,))
def accept_displaced_image(current: bool) -> None:
    change(current, to=True)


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
    checking = step(queued[0], Event("prepared", current_signature="a", successful=True))
    freezing = step(checking[0], Event("freeze", current_signature="a", kernels_verified=True))
    frozen = step(freezing[0], Event("frozen", current_signature="a", kernels_verified=True))
    running = step(frozen[0], Event("advance", current_signature="a"))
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
    change(state.signature is not None and event.current_signature == state.signature, to=True)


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


@witness
def changed_kernel_restarts_preparation() -> None:
    queued = step(State("checking", "a"), Event("freeze", current_signature="a"))
    retry = step(queued[0], Event("advance", current_signature="a"))
    assert queued[1].action == "requeue" and retry[1].action == "prepare"


@mutation(
    step, detects=(freeze_requires_current_kernels, preparation_cannot_authorize_obsolete_capture)
)
def trust_earlier_preparation(event: Event) -> None:
    change(not event.kernels_verified, to=False)


@mutation(step, detects=(start_requires_current_snapshot,))
def dispatch_before_freeze() -> None:
    change(Effects("inspect"), to=Effects("start"))


@mutation(step, detects=(cancellation_during_submission_reaches_the_new_handle,))
def lose_cancellation_during_submission(event: Event) -> None:
    change(event.kind == "submitted", to=False)


@mutation(next_turn, detects=(persistent_recovery_shares_service,))
def retry_publication_forever(served_publication: bool) -> None:
    change(not served_publication, to=True)


@mutation(reader_retry, detects=(reader_retry_retains_only_current_work,))
def forget_nested_reader_edits(requeued: bool, delivered: bool) -> None:
    change(requeued or not delivered, to=not delivered)


@mutation(can_overtake, detects=(only_independent_requests_may_overtake,))
def skip_destination_overlap(same_destination: bool) -> None:
    change(not same_destination, to=True)


@mutation(reader_owned, detects=(reader_write_requires_ownership,))
def touch_rebound_reader(
    same_generation: bool, expected_binding: bool, same_operation: bool
) -> None:
    change(
        same_generation and expected_binding and same_operation,
        to=same_generation and same_operation,
    )


@mutation(restoration_allowed, detects=(rollback_requires_unchanged_inventory,))
def restore_over_changed_readers(
    same_generation: bool,
    same_operation: bool,
    complete: bool,
    same_readers: bool,
) -> None:
    change(
        same_generation and same_operation and complete and same_readers,
        to=same_generation and same_operation and complete,
    )


@mutation(reader_verified, detects=(reader_restoration_requires_readback,))
def skip_reader_receipt(receipt: bool, selection: bool, binding: bool) -> None:
    change(receipt and selection and binding, to=selection and binding)


@mutation(containment_verified, detects=(containment_requires_fresh_readback,))
def rely_on_initial_reader_scan(blocked: bool, same_generation: bool, verified: bool) -> None:
    change(blocked and same_generation and verified, to=blocked and same_generation)


@mutation(step, detects=(withdrawal_matches_changed_inputs_only,))
def withdraw_matching_demand(event: Event, state: State) -> None:
    change(event.current_signature != state.signature, to=True)
