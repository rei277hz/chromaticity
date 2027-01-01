from typing import Literal, Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    requires,
    claim,
    witness,
    assume,
    mutation,
    change,
)
from src.features.interaction.policy.gesture import (
    State,
    Effects,
    Event,
    new,
    allocate,
    input_allowed,
    press_handoff,
    observer_status,
    handoff_allowed,
    step,
    after_install,
    activation_allowed,
    crossed_threshold,
    deferred_phase,
    observation_allowed,
    pending_callback,
    window_event,
    consume_handoff,
    frame_matches,
    author_candidate,
    author_channels,
    insert_channel,
    keyframe_receipt,
    finish_allowed,
    Resolution,
    resolve,
    edit_conflict,
    reset_action,
    keyframe_allowed,
    keyframe_effect,
    keyframe_result,
    participant_begin,
    active_participant,
    armed_participant,
    participant_finish,
    manual_undo,
)


machine(State, Event, step, initializers=(new,))


@invariant
def serial_is_nonnegative(state: State) -> bool:
    return state.serial >= 0


@invariant
def current_token_is_allocated(state: State) -> bool:
    return state.current_token is None or (
        0 < state.current_token and state.current_token <= state.serial
    )


@invariant
def pending_token_is_allocated(state: State) -> bool:
    return state.pending_token is None or (
        0 < state.pending_token and state.pending_token <= state.serial
    )


@invariant
def pending_observer_is_distinct(state: State) -> bool:
    return (
        state.current_token is None
        or state.pending_token is None
        or state.current_token != state.pending_token
    )


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(serial_is_nonnegative(state))
    requires(current_token_is_allocated(state))
    requires(pending_token_is_allocated(state))
    requires(pending_observer_is_distinct(state))


@claim
def reset_keeps_identity_fence(state: State) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    reset = step(state, Event("reset"))
    assert (
        reset[0] == State(state.serial)
        and reset[1] == Effects(clear_registry=True)
        and allocate(reset[0].serial) > state.serial
    )


@claim
def observer_handoff_commits_only_after_ack(state: State, gesture: int) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    assume(state.current_token is not None)
    assume(state.pending_token is None)
    requested = step(
        state,
        Event(
            "handoff",
            token=state.current_token,
            gesture_token=gesture,
            current_gesture_token=gesture,
            phase="active",
        ),
    )
    assert (
        requested[0].current_token == state.current_token
        and requested[0].pending_token == state.serial + 1
        and requested[1] == Effects(invoke_token=state.serial + 1)
    )


@claim
def matching_install_commits_candidate(state: State) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    assume(state.pending_token is not None)
    installed = step(state, Event("installed", token=state.pending_token, success=True))
    assert (
        state.pending_token is not None
        and installed[0] == State(state.serial, state.pending_token)
        and installed[1] == Effects(installed=True)
        and observer_status(state.current_token, state.pending_token, state.pending_token)
        == "pending"
        and not input_allowed(state.current_token, state.pending_token)
        and observer_status(
            installed[0].current_token, installed[0].pending_token, state.pending_token
        )
        == "current"
    )


@claim
def failed_handoff_preserves_current_observer(state: State) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    assume(state.pending_token is not None)
    failed = step(state, Event("installed", token=state.pending_token, success=False))
    assert failed[0] == State(state.serial, state.current_token) and failed[1] == Effects(
        report_failure=True
    )


@claim
def stale_install_receipt_has_no_effect(
    state: State,
    token: Optional[int],
    success: bool,
) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    assume(token is None or token != state.pending_token)
    ignored = step(state, Event("installed", token=token, success=success))
    assert ignored == (state, Effects())


@claim
def pending_install_is_not_requested_twice(state: State, gesture: int) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    assume(state.pending_token is not None)
    observed = step(state, Event("window_seen"))
    handoff = step(
        state,
        Event(
            "handoff",
            token=state.current_token,
            gesture_token=gesture,
            current_gesture_token=gesture,
            phase="armed",
        ),
    )
    assert observed == (state, Effects()) and handoff == (state, Effects())


@claim
def observer_loss_does_not_reinstall_during_teardown(
    state: State,
    token: Optional[int],
) -> None:
    assume(serial_is_nonnegative(state))
    assume(current_token_is_allocated(state))
    assume(pending_token_is_allocated(state))
    assume(pending_observer_is_distinct(state))
    lost = step(state, Event("lost", token=token))
    assert lost[1] == Effects()


@claim
def stale_observer_input_has_no_effect(current: Optional[int], token: int) -> None:
    assume(token != current)
    assert not input_allowed(current, token)


@claim
def explicit_adapter_input_remains_available(current: Optional[int]) -> None:
    assert input_allowed(current, None) and not press_handoff(None)


@claim
def handoff_requires_the_current_gesture(
    current: Optional[int],
    captured: Optional[int],
    phase: Optional[str],
) -> None:
    assume(captured is None or current != captured or phase not in ("armed", "active"))
    assert not handoff_allowed(current, captured, phase)


@claim
def new_press_during_install_keeps_its_own_handoff(
    current: int,
    captured: Optional[int],
    phase: str,
    latest: Literal["none", "move", "finish"],
) -> None:
    assume(captured != current)
    assume(phase in ("armed", "active"))
    assert after_install(current, captured, phase, latest) == "handoff"


@claim
def matching_install_replays_latest_observation(token: int) -> None:
    assert (
        after_install(token, token, "armed", "move") == "move"
        and after_install(token, token, "armed", "finish") == "finish"
        and after_install(token, token, "armed", "none") is None
    )


@claim
def movement_below_threshold_does_not_activate(x: int, y: int, dx: int, dy: int) -> None:
    assume(-3 < dx and dx < 3)
    assume(-3 < dy and dy < 3)
    assert not crossed_threshold(x, y, x + dx, y + dy)


@claim
def stale_gesture_cannot_activate_or_finish(
    current: int,
    token: Optional[int],
    phase: str,
) -> None:
    assume(token != current)
    assert (
        not activation_allowed(current, token, phase)
        and not finish_allowed(current, token)
        and deferred_phase(current, token, phase) is None
    )


@claim
def finish_observation_is_deferred_once(token: int) -> None:
    assert (
        deferred_phase(token, token, "armed") == "finishing_armed"
        and deferred_phase(token, token, "active") == "finishing_active"
        and deferred_phase(token, token, "finishing_armed") is None
        and deferred_phase(token, token, "finishing_active") is None
        and not observation_allowed("armed")
        and not observation_allowed("active")
        and observation_allowed("finishing_armed")
        and observation_allowed("finishing_active")
    )


@claim
def missing_window_requires_a_complete_current_observation(
    captured: Optional[int], current: Optional[int], visible: bool, complete: bool
) -> None:
    event = window_event(captured, current, visible, complete)
    assert (event == "window_gone") == (current == captured and not visible and complete)
    assert (event == "window_seen") == (current == captured and visible)


@claim
def handoff_requires_current_queued_observer(
    current: int,
    captured: Optional[int],
    queued: Optional[int],
    observer: Optional[int],
    phase: str,
    cancellation: Optional[str],
) -> None:
    assume(queued is None or queued != observer or current != captured)
    assert not consume_handoff(current, captured, phase, cancellation, queued, observer)


@claim
def deferred_finish_supersedes_handoff(token: int, observer: int) -> None:
    phase = deferred_phase(token, token, "active")
    assert phase is not None
    assert pending_callback(phase, None, observer) == "finish"
    assert pending_callback("finishing_armed", "deferred", observer) == "finish"
    assert not consume_handoff(token, token, "finishing_active", None, observer, observer)
    assert pending_callback("finishing_active", "restoring", observer) is None
    assert pending_callback("finishing_active", "retry", observer) is None


@claim
def displaced_color_edit_cannot_key_or_restore(
    token: int, epoch: int, current: int, same_position: bool
) -> None:
    assume(epoch != current)
    same = frame_matches(epoch, current, same_position, False)
    finish = resolve(token, token, None, "finish", same_frame=same, color_pair=True)
    cancel = resolve(token, token, None, "cancel", same_frame=same, color_pair=True)
    retry = resolve(token, token, "retry", "retry", same_frame=same, color_pair=True)
    assert finish == Resolution(action="release")
    assert cancel == finish and retry == finish
    assert not keyframe_allowed(finish.action == "confirm", True, True, True)


@claim
def authoring_requires_window_or_explicit_gizmo_token(current: int, token: int) -> None:
    assert not author_candidate(current, None, False, "native", False)
    assert not author_candidate(current, None, True, "adapter", True)
    assert author_candidate(current, token, True, "adapter", False) == (current == token)


@claim
def only_current_author_can_capture_values(
    current: int,
    token: Optional[int],
    armed: bool,
    cancellation: Optional[str],
    same_frame: bool,
    evaluating: bool,
    ambiguous: bool,
) -> None:
    capture = author_channels(
        current, token, armed, cancellation, same_frame, evaluating, ambiguous
    )
    assert (capture == "record") == (
        current == token
        and armed
        and cancellation is None
        and same_frame
        and not evaluating
        and not ambiguous
    )


@claim
def ambiguous_author_cannot_insert_keys(
    token: int, confirmed: bool, live: bool, changed: bool
) -> None:
    capture = author_channels(token, token, True, None, True, False, True)
    effect = keyframe_effect(confirmed, live, True, changed, capture == "reject")
    assert effect != "keyframe"
    assert (effect == "report_keyframe_error") == (confirmed and live)


@claim
def keyframe_error_requires_an_owned_outcome(failed: bool, visible: bool) -> None:
    assert keyframe_result(False, failed, visible) is None
    assert keyframe_result(True, True, visible) == "report_keyframe_error"
    assert keyframe_result(True, False, True) == "clear_keyframe_error"


@claim
def evaluated_values_cannot_replace_authored_keys(
    binding: bool,
    matches: bool,
    count: int,
    locked: bool,
    driven: bool,
    has_nla: bool,
    tweaking: bool,
) -> None:
    action = insert_channel(binding, matches, count, locked, driven, has_nla, tweaking)
    assert not (locked or driven) or action == "error"
    assert action != "native" or (binding and matches and count in (0, 1))
    assert action != "recorded" or (binding and not matches and count == 1)
    assert action != "recorded" or not (locked or driven or has_nla or tweaking)


@claim
def keyframe_sequence_requires_verified_binding(
    tree: bool, binding: bool, created: bool, native: bool, verified: bool
) -> None:
    action = keyframe_receipt(tree, binding, created, native, verified)
    assert (action == "adopt") == (tree and not binding and created and native and verified)
    assert (action == "continue") == (tree and binding and verified)
    assert (action is not None) == (tree and verified and (binding or (native and created)))


@mutation(keyframe_receipt, detects=(keyframe_sequence_requires_verified_binding,))
def trust_unverified_channel(verified: bool) -> None:
    change(not verified, to=False)


@witness
def press_frame_keys_survive_evaluation() -> None:
    capture = author_channels(1, 1, True, None, True, False, False)
    evaluated = author_channels(1, 1, True, None, False, True, False)
    finish = resolve(1, 1, None, "finish", same_frame=False)
    assert capture == "record" and evaluated is None
    assert keyframe_allowed(finish.action == "confirm", True, capture == "record", True)
    assert insert_channel(True, False, 1) == "recorded"
    assert frame_matches(1, 1, False, True)


@claim
def shared_participation_blocks_release(changed: bool, phase: str) -> None:
    assume(phase in ("active", "finishing_active"))
    assert (
        participant_begin(True) == "refresh"
        and participant_finish(phase, True, changed, True) is None
        and active_participant("finishing_active")
    )


@claim
def last_participant_authorizes_release(changed: bool, phase: str) -> None:
    assume(phase in ("active", "finishing_active"))
    assert (
        participant_begin(False) == "node_begin"
        and participant_finish(phase, True, changed, False) == "node_release"
    )


@claim
def unactivated_refresh_requires_change(phase: str, shared: bool) -> None:
    assume(phase in ("armed", "finishing_armed"))
    assert (
        participant_finish(phase, True, True, shared) == "refresh"
        and participant_finish(phase, True, False, shared) is None
        and armed_participant(phase)
    )


@claim
def missing_target_has_no_output_permission(phase: str, changed: bool, shared: bool) -> None:
    assert participant_finish(phase, False, changed, shared) is None


@claim
def native_finish_never_pushes_undo(changed: bool) -> None:
    assert not manual_undo("native", changed)


@claim
def adapter_checkpoint_requires_change(changed: bool) -> None:
    assert manual_undo("adapter", changed) == changed


@claim
def reset_needs_final_readback(
    current: bool, same_frame: bool, phase: Literal["begin", "written", "notified"], verified: bool
) -> None:
    action = reset_action(current, same_frame, phase, verified)
    assert (action is None) == (not current)
    assert (action == "discard") == (current and not same_frame)
    assert (action == "cancel") == (current and same_frame and not verified)
    assert (action == "confirm") == (current and same_frame and verified and phase == "notified")
    assert (action == "write") == (current and same_frame and verified and phase == "begin")
    assert (action == "notify") == (current and same_frame and verified and phase == "written")


@claim
def failed_reset_owns_retry(token: int, exclusive: bool, verified: bool) -> None:
    restore = resolve(token, token, None, "cancel")
    retry = resolve(token, token, restore.cancellation, "restored", False)
    second = resolve(token, token, retry.cancellation, "retry")
    receipt = resolve(token, token, second.cancellation, "restored", verified)
    assert reset_action(True, True, "begin", True) == "write"
    assert reset_action(True, True, "written", True) == "notify"
    assert reset_action(True, True, "notified", False) == "cancel"
    assert retry == Resolution("retry")
    assert edit_conflict(True, False, exclusive, retry.cancellation is not None)
    assert resolve(token, token, retry.cancellation, "finish") == retry
    assert second == Resolution("restoring", "restore")
    assert (receipt.action == "release") == verified
    assert receipt.action != "confirm"


@mutation(reset_action, detects=(reset_needs_final_readback,))
def accept_partial_reset(verified: bool) -> None:
    change(not verified, to=False)


@claim
def cancellation_dominates_replacement_press(token: int) -> None:
    deferred = resolve(token, token, None, "defer_cancel")
    assert deferred == Resolution("deferred")
    assert resolve(token, token, deferred.cancellation, "finish") == Resolution(
        "restoring", "restore"
    )


@claim
def stale_cancellation_receipts_are_inert(
    current: int,
    token: Optional[int],
    cancellation: Optional[str],
    kind: Literal["defer_cancel", "finish", "cancel", "discard", "retry", "restored"],
    verified: bool,
    owner_gone: bool,
    same_frame: bool,
) -> None:
    assume(current != token)
    assert resolve(
        current, token, cancellation, kind, verified, owner_gone, same_frame
    ) == Resolution(cancellation)


@claim
def only_verified_restore_or_deleted_owner_releases(
    token: int, verified: bool, owner_gone: bool
) -> None:
    result = resolve(token, token, "restoring", "restored", verified, owner_gone)
    assert (result == Resolution(action="release")) == (verified or owner_gone)
    assert (result == Resolution("retry")) == (not verified and not owner_gone)


@claim
def pending_restoration_blocks_late_finish(token: int) -> None:
    assert resolve(token, token, "restoring", "finish") == Resolution("restoring")
    assert resolve(token, token, "retry", "finish") == Resolution("retry")
    assert resolve(token, token, "retry", "restored", True) == Resolution("retry")
    assert resolve(token, token, "retry", "retry") == Resolution("restoring", "restore")


@claim
def discarded_drag_cannot_restore_over_new_frame(token: int) -> None:
    assert resolve(token, token, "deferred", "finish", same_frame=False) == Resolution(
        action="release"
    )
    assert resolve(token, token, None, "cancel", same_frame=False) == Resolution(action="release")
    assert resolve(token, token, None, "discard") == Resolution(action="release")
    assert resolve(token, token, "retry", "discard") == Resolution(action="release")
    assert resolve(token, token, "retry", "retry", same_frame=False) == Resolution(action="release")


@claim
def cancelled_edit_never_keys_or_pushes_undo(
    owner: Literal["native", "adapter"], changed: bool, live: bool, auto_key: bool
) -> None:
    assert not keyframe_allowed(False, live, changed, auto_key)
    assert not manual_undo(owner, changed, False)


@claim
def auto_key_requires_a_changed_live_target(live: bool, changed: bool, auto_key: bool) -> None:
    assert keyframe_allowed(True, live, changed, auto_key) == (live and changed and auto_key)


@witness
def failed_cancellation_can_recover() -> None:
    start = resolve(1, 1, None, "cancel")
    failed = resolve(1, 1, start.cancellation, "restored")
    retry = resolve(1, 1, failed.cancellation, "retry")
    done = resolve(1, 1, retry.cancellation, "restored", True)
    assert start == Resolution("restoring", "restore")
    assert failed == Resolution("retry")
    assert retry == start
    assert done == Resolution(action="release")


@witness
def observer_can_be_installed() -> None:
    requested = step(new(), Event("window_seen"))
    installed = step(
        requested[0], Event("installed", token=requested[1].invoke_token, success=True)
    )
    assert (
        installed[0].current_token == 1
        and installed[0].pending_token is None
        and installed[1].installed
    )


@witness
def native_gesture_permissions_are_reachable() -> None:
    requested = step(new(), Event("window_seen"))
    installed = step(requested[0], Event("installed", token=1, success=True))
    gesture = allocate(installed[0].serial)
    handoff = step(
        State(gesture, installed[0].current_token),
        Event(
            "handoff", token=1, gesture_token=gesture, current_gesture_token=gesture, phase="armed"
        ),
    )
    committed = step(handoff[0], Event("installed", token=handoff[1].invoke_token, success=True))
    assert (
        committed[1].installed
        and after_install(gesture, gesture, "armed", "move") == "move"
        and activation_allowed(gesture, gesture, "armed")
        and crossed_threshold(0, 0, 3, 0)
        and deferred_phase(gesture, gesture, "active") == "finishing_active"
        and observation_allowed("finishing_active")
        and finish_allowed(gesture, gesture)
        and participant_finish("finishing_active", True, True, False) == "node_release"
        and not manual_undo("native", True)
    )


@mutation(step, detects=(observer_handoff_commits_only_after_ack,))
def handoff_switches_current_before_ack(state: State, token: int) -> None:
    change(State(token, state.current_token, token), to=State(token, token, token))


@mutation(manual_undo, detects=(native_finish_never_pushes_undo,))
def native_finish_pushes_manual_undo(
    owner: Literal["native", "adapter"],
    changed: bool,
    confirmed: bool,
) -> None:
    change(owner == "adapter" and changed and confirmed, to=changed and confirmed)


@mutation(resolve, detects=(cancellation_dominates_replacement_press,))
def replacement_ignores_cancel(
    kind: Literal["defer_cancel", "finish", "cancel", "discard", "retry", "restored"],
    cancellation: Optional[str],
) -> None:
    change(kind == "finish" and cancellation == "deferred", to=False)


@mutation(resolve, detects=(only_verified_restore_or_deleted_owner_releases,))
def accept_unverified_restore(verified: bool, owner_gone: bool) -> None:
    change(verified or owner_gone, to=True)


@mutation(keyframe_allowed, detects=(cancelled_edit_never_keys_or_pushes_undo,))
def key_cancelled_drag(confirmed: bool, live: bool, changed: bool, auto_key: bool) -> None:
    change(confirmed and live and changed and auto_key, to=live and changed and auto_key)


@mutation(input_allowed, detects=(stale_observer_input_has_no_effect,))
def stale_observer_is_admitted(current_token: Optional[int], token: Optional[int]) -> None:
    change(token is None or token == current_token, to=True)


@mutation(consume_handoff, detects=(handoff_requires_current_queued_observer,))
def consume_unrelated_observer(queued: Optional[int], observer: Optional[int]) -> None:
    change(queued == observer, to=True)


@mutation(author_channels, detects=(only_current_author_can_capture_values,))
def key_frame_evaluation(evaluating: bool) -> None:
    change(evaluating, to=False)


@mutation(insert_channel, detects=(evaluated_values_cannot_replace_authored_keys,))
def key_destination_value(live_value_matches: bool) -> None:
    change(live_value_matches, to=True)


@mutation(frame_matches, detects=(displaced_color_edit_cannot_key_or_restore,))
def ignore_frame_epoch(epoch: int, current_epoch: int) -> None:
    change(epoch == current_epoch, to=True)


@mutation(keyframe_effect, detects=(ambiguous_author_cannot_insert_keys,))
def accept_ambiguous_authorship() -> None:
    change("report_keyframe_error", to="keyframe")


@mutation(window_event, detects=(missing_window_requires_a_complete_current_observation,))
def ignore_partial_window_scan(complete: bool) -> None:
    change(complete, to=True)
