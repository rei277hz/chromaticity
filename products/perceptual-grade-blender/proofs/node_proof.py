from typing import Literal, Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    requires,
    ensures,
    claim,
    assume,
    witness,
    mutation,
    change,
)
from src.features.grade.policy.node import (
    State,
    Event,
    Effects,
    new,
    output_allowed,
    output_mode,
    inspection_action,
    inspection_receipt,
    effective_bake,
    branch_verified,
    selection_verified,
    _transition,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def optional_signatures_are_nonempty(state: State) -> bool:
    return (state.desired_signature is None or state.desired_signature != "") and (
        state.applied_signature is None or state.applied_signature != ""
    )


@invariant
def applied_quality_matches_applied_signature(state: State) -> bool:
    return (state.applied_signature is None) == (state.applied_quality is None) and (
        state.applied_quality is None or state.applied_quality in ("preview", "full")
    )


@invariant
def error_discards_applied_kernel(state: State) -> bool:
    return state.error is None or state.applied_signature is None


@invariant
def applied_kernel_has_demand(state: State) -> bool:
    return state.desired_signature is not None or state.applied_signature is None


@invariant
def optional_preparation_signature_is_nonempty(state: State) -> bool:
    return state.desired_preparation_signature is None or state.desired_preparation_signature != ""


@invariant
def preparation_signature_has_demand(state: State) -> bool:
    return state.desired_signature is not None or state.desired_preparation_signature is None


@contract(new)
def new_contract(
    desired_signature: Optional[str],
    applied_signature: Optional[str],
    applied_quality: Optional[str],
    gesture_active: bool,
    error: Optional[str],
    desired_preparation_signature: Optional[str],
    affected_only: bool,
    result: State,
) -> None:
    requires(desired_signature is None or desired_signature != "")
    requires(applied_signature is None or applied_signature != "")
    requires(applied_quality is None or applied_quality in ("preview", "full"))
    requires(applied_signature is not None or applied_quality is None)
    requires(error is None or applied_signature is None)
    requires(desired_signature is not None or applied_signature is None)
    requires(desired_preparation_signature is None or desired_preparation_signature != "")
    requires(desired_signature is not None or desired_preparation_signature is None)
    ensures(result.desired_signature == desired_signature)
    ensures(result.applied_signature == applied_signature)
    ensures(
        result.applied_quality
        == (
            None
            if applied_signature is None
            else ("full" if applied_quality is None else applied_quality)
        )
    )
    ensures(result.gesture_active == gesture_active and result.error == error)
    ensures(result.desired_preparation_signature == desired_preparation_signature)
    ensures(result.affected_only == affected_only)


@contract(output_allowed)
def output_allowed_contract(state: State, result: bool) -> None:
    ensures(
        result
        == (
            state.desired_signature is not None
            and state.desired_signature == state.applied_signature
            and state.applied_quality == "full"
            and state.error is None
        )
    )


@contract(output_mode)
def output_mode_contract(
    state: State,
    result: Literal["current", "preview", "pending", "error"],
) -> None:
    ensures(
        result
        == (
            "current"
            if output_allowed(state)
            else (
                "error"
                if state.error is not None
                else ("pending" if state.applied_signature is None else "preview")
            )
        )
    )


@contract(_transition)
def _transition_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(state.desired_signature is None or state.desired_signature != "")
    requires(state.applied_signature is None or state.applied_signature != "")
    requires((state.applied_signature is None) == (state.applied_quality is None))
    requires(error_discards_applied_kernel(state))
    requires(applied_kernel_has_demand(state))
    requires(optional_preparation_signature_is_nonempty(state))
    requires(preparation_signature_has_demand(state))
    requires(event.signature is None or event.signature != "")
    requires(event.preparation_signature is None or event.preparation_signature != "")
    requires(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    requires(event.quality in ("preview", "full"))
    requires(state.applied_quality is None or state.applied_quality in ("preview", "full"))
    ensures(result[0].desired_signature is None or result[0].desired_signature != "")
    ensures(result[0].applied_signature is None or result[0].applied_signature != "")
    ensures((result[0].applied_signature is None) == (result[0].applied_quality is None))
    ensures(result[0].error is None or result[0].applied_signature is None)
    ensures(result[0].desired_signature is not None or result[0].applied_signature is None)
    ensures(
        result[0].desired_preparation_signature is None
        or result[0].desired_preparation_signature != ""
    )
    ensures(
        result[0].desired_signature is not None or result[0].desired_preparation_signature is None
    )
    ensures(result[1].output_mode is None)
    ensures(result[1].error == result[0].error)
    ensures(result[1].affected_only is None or result[1].affected_only == result[0].affected_only)
    ensures(
        event.kind != "inspection"
        or (
            result[1].affected_only == (event.affected_only and state.applied_signature is not None)
            and result[0].applied_signature == state.applied_signature
        )
    )
    ensures(result[1].dispose == (event.kind == "dispose"))
    ensures(
        event.kind != "dispose"
        or (result[0] == new() and result[1] == Effects(dispose=True, affected_only=False))
    )
    ensures(
        result[1].prepare_signature is None
        or result[1].prepare_signature == result[0].desired_preparation_signature
    )
    ensures((result[1].build_signature is None) == (result[1].build_quality is None))
    ensures(
        result[0].desired_preparation_signature
        == (
            None
            if event.kind == "dispose"
            else (
                (
                    event.preparation_signature
                    if event.preparation_signature is not None
                    else event.signature
                )
                if event.kind == "request"
                else state.desired_preparation_signature
            )
        )
    )
    ensures(
        result[1].rebuild
        == (
            event.stack_changed
            if event.kind == "stack_replace"
            else (event.grade_referenced if event.kind == "grade_changed" else False)
        )
    )


@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(state.desired_signature is None or state.desired_signature != "")
    requires(state.applied_signature is None or state.applied_signature != "")
    requires((state.applied_signature is None) == (state.applied_quality is None))
    requires(error_discards_applied_kernel(state))
    requires(applied_kernel_has_demand(state))
    requires(optional_preparation_signature_is_nonempty(state))
    requires(preparation_signature_has_demand(state))
    requires(event.signature is None or event.signature != "")
    requires(event.preparation_signature is None or event.preparation_signature != "")
    requires(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    requires(event.quality in ("preview", "full"))
    ensures(result[0].desired_signature is None or result[0].desired_signature != "")
    ensures(result[0].applied_signature is None or result[0].applied_signature != "")
    ensures((result[0].applied_signature is None) == (result[0].applied_quality is None))
    ensures(result[0].error is None or result[0].applied_signature is None)
    ensures(result[0].desired_signature is not None or result[0].applied_signature is None)
    ensures(
        result[0].desired_preparation_signature is None
        or result[0].desired_preparation_signature != ""
    )
    ensures(
        result[0].desired_signature is not None or result[0].desired_preparation_signature is None
    )
    ensures(result[1].output_mode == (None if event.kind == "dispose" else output_mode(result[0])))
    ensures(result[1].error == result[0].error)
    ensures(result[1].affected_only is None or result[1].affected_only == result[0].affected_only)
    ensures(
        event.kind != "inspection"
        or (
            result[1].affected_only == (event.affected_only and state.applied_signature is not None)
            and result[0].applied_signature == state.applied_signature
        )
    )
    ensures(result[1].dispose == (event.kind == "dispose"))
    ensures(
        event.kind != "dispose"
        or (result[0] == new() and result[1] == Effects(dispose=True, affected_only=False))
    )
    ensures(
        result[1].prepare_signature is None
        or result[1].prepare_signature == result[0].desired_preparation_signature
    )
    ensures((result[1].build_signature is None) == (result[1].build_quality is None))
    ensures(
        result[0].desired_preparation_signature
        == (
            None
            if event.kind == "dispose"
            else (
                (
                    event.preparation_signature
                    if event.preparation_signature is not None
                    else event.signature
                )
                if event.kind == "request"
                else state.desired_preparation_signature
            )
        )
    )
    ensures(
        result[1].rebuild
        == (
            event.stack_changed
            if event.kind == "stack_replace"
            else (event.grade_referenced if event.kind == "grade_changed" else False)
        )
    )


@claim
def only_current_admitted_inspection_can_write(
    current: bool, admitted: bool, requested: bool, live: bool, matches: bool, previous: bool
) -> None:
    action = inspection_action(current, admitted, requested, live, matches, previous)
    eligible = requested and live and matches
    assert (action is None) == (not current)
    assert (action == "defer") == (current and (not admitted or (eligible and previous)))
    assert (action == "inspect") == (current and admitted and eligible and not previous)
    assert (action == "restore") == (current and admitted and not eligible)


@claim
def inspection_handoff_waits_for_verified_release(
    current: bool, matches: bool, verified: bool
) -> None:
    restore = inspection_receipt(current, False, matches, verified)
    inspect = inspection_receipt(current, True, matches, verified)
    assert (restore == "release") == (current and verified)
    assert (restore == "retry") == (current and not verified)
    assert (inspect == "restore") == (current and not matches)
    assert (inspect == "retry") == (current and matches and not verified)
    assert current or (inspect is None and restore is None)


@claim
def displaced_editor_retries_cannot_enable_inspection() -> None:
    assert inspection_action(True, False, True, True, True, False) == "defer"
    assert inspection_action(True, True, True, True, False, False) == "restore"
    assert inspection_receipt(True, False, False, False) == "retry"
    assert inspection_action(True, True, True, True, True, True) == "defer"
    assert inspection_receipt(True, False, False, True) == "release"
    assert inspection_action(True, True, True, True, True, False) == "inspect"


@claim
def inspection_and_failure_override_bake(requested: bool, inspecting: bool, failed: bool) -> None:
    assert effective_bake(requested, inspecting, failed) == (
        requested and not (inspecting or failed)
    )


@claim
def ordinary_output_requires_cleared_inspection(
    baked: bool,
    inspecting: bool,
    observed: Optional[bool],
    wrapped: bool,
    image: bool,
    color: Optional[bool],
    alpha: Optional[bool],
    shader: bool,
) -> None:
    assume(
        selection_verified(baked, inspecting, observed, True, wrapped, image, color, alpha, shader)
    )
    assert not inspecting and observed == False
    assert not baked or wrapped


@claim
def wrapper_requires_image_and_matching_channels(
    requested: bool,
    inspecting: bool,
    observed: Optional[bool],
    image: bool,
    color: Optional[bool],
    alpha: Optional[bool],
    shader: bool,
) -> None:
    baked = effective_bake(requested, inspecting, False)
    verified = selection_verified(
        baked, inspecting, observed, False, True, image, color, alpha, shader
    )
    assert verified == (
        observed == inspecting and image and color == baked and (not shader or alpha == baked)
    )


@witness
def baked_inspection_restores_both_channels() -> None:
    live = effective_bake(True, True, False)
    restored = effective_bake(True, False, False)
    assert inspection_action(True, False, True, True, True, False) == "defer"
    assert inspection_action(True, True, True, True, True, False) == "inspect"
    assert selection_verified(live, True, True, False, True, True, False, False, True)
    assert inspection_action(True, True, False, True, False, False) == "restore"
    assert selection_verified(restored, False, False, True, True, True, True, True, True)


@claim
def inspection_reconciles_and_clears_on_lost_demand() -> None:
    enabled = step(new("a", "a"), Event("inspection", affected_only=True))
    repeated = step(enabled[0], Event("inspection", affected_only=True))
    cleared = step(repeated[0], Event("request"))
    assert (
        enabled[0].affected_only
        and repeated[1].affected_only == True
        and cleared[1].affected_only == False
        and not cleared[0].affected_only
    )


@claim
def full_quality_is_required_for_current_output(state: State, event: Event) -> None:
    assume(state.desired_signature is None or state.desired_signature != "")
    assume(state.applied_signature is None or state.applied_signature != "")
    assume((state.applied_signature is None) == (state.applied_quality is None))
    assume(state.applied_quality is None or state.applied_quality in ("preview", "full"))
    assume(error_discards_applied_kernel(state))
    assume(applied_kernel_has_demand(state))
    assume(optional_preparation_signature_is_nonempty(state))
    assume(preparation_signature_has_demand(state))
    assume(event.signature is None or event.signature != "")
    assume(event.preparation_signature is None or event.preparation_signature != "")
    assume(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    assume(event.quality in ("preview", "full"))
    transition = step(state, event)
    assert transition[1].output_mode != "current" or output_allowed(transition[0])


@claim
def request_without_gesture_retains_last_good_output() -> None:
    changed = step(new("a", "a"), Event("request", "b"))
    assert (
        changed[0].desired_signature == "b"
        and changed[0].applied_signature == "a"
        and changed[1].output_mode == "preview"
        and changed[1].prepare_signature == "b"
        and not output_allowed(changed[0])
    )


@claim
def gesture_release_retains_last_good_output() -> None:
    released = step(State("b", "a", "full", True), Event("gesture_release"))
    assert (
        released[0].applied_signature == "a"
        and not released[0].gesture_active
        and released[1].output_mode == "preview"
        and not output_allowed(released[0])
    )


@claim
def matching_preview_survives_release() -> None:
    released = step(State("a", "a", "preview", True), Event("gesture_release"))
    assert (
        released[0].applied_signature == "a"
        and released[0].applied_quality == "preview"
        and released[1].output_mode == "preview"
        and not output_allowed(released[0])
    )


@claim
def stale_partial_completion_requires_gesture() -> None:
    late = step(
        new("b"), Event("installation_result", "a", quality="preview", playback_preview=True)
    )
    assert (
        late[0] == new("b") and late[1].build_signature is None and late[1].output_mode == "pending"
    )


@claim
def stale_full_result_updates_drag_preview() -> None:
    installed = step(new("b", gesture_active=True), Event("installation_result", "a"))
    assert (
        installed[0].applied_signature == "a"
        and installed[0].applied_quality == "full"
        and installed[1].output_mode == "preview"
        and not output_allowed(installed[0])
    )


@claim
def lagging_full_playback_receipt_requires_authorization_at_delivery(authorized: bool) -> None:
    prepared = step(new("b"), Event("preparation_result", "a", playback_preview=authorized))
    installed = step(new("b"), Event("installation_result", "a", playback_preview=authorized))
    assert (
        prepared[1].build_signature == ("a" if authorized else None)
        and installed[0].applied_signature == ("a" if authorized else None)
        and installed[1].output_mode == ("preview" if authorized else "pending")
        and not output_allowed(installed[0])
    )


@claim
def late_lower_quality_never_replaces_full_quality() -> None:
    prepared = step(
        new("a", "a", "full", True), Event("preparation_result", "a", quality="preview")
    )
    assert (
        prepared[0].applied_quality == "full"
        and prepared[1].build_signature is None
        and prepared[1].output_mode == "current"
    )


@claim
def current_failure_clears_applied_output() -> None:
    failed = step(new("a", "a"), Event("installation_result", "a", "failed"))
    assert (
        failed[0].applied_signature is None
        and failed[0].error == "failed"
        and failed[1].output_mode == "error"
    )


@claim
def recovery_requires_current_full_installation(state: State, event: Event) -> None:
    assume(state.desired_signature is None or state.desired_signature != "")
    assume(state.applied_signature is None or state.applied_signature != "")
    assume((state.applied_signature is None) == (state.applied_quality is None))
    assume(state.applied_quality is None or state.applied_quality in ("preview", "full"))
    assume(error_discards_applied_kernel(state))
    assume(applied_kernel_has_demand(state))
    assume(optional_preparation_signature_is_nonempty(state))
    assume(preparation_signature_has_demand(state))
    assume(event.signature is None or event.signature != "")
    assume(event.preparation_signature is None or event.preparation_signature != "")
    assume(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    assume(event.quality in ("preview", "full"))
    transition = step(state, event)
    assert (
        transition[1].output_mode != "current"
        or output_allowed(state)
        or (
            event.kind == "request"
            and state.error is None
            and event.signature == state.applied_signature
            and state.applied_quality == "full"
        )
        or (
            event.kind == "installation_result"
            and state.error is None
            and event.signature == state.desired_signature
            and event.quality == "full"
            and transition[0].applied_signature == event.signature
        )
        or (
            state.error is not None
            and event.kind == "recovery_result"
            and event.signature == state.desired_signature
            and event.quality == "full"
            and transition[0].applied_signature == event.signature
        )
    ) and (
        event.kind != "recovery_result"
        or transition[0] == state
        or (
            event.error is not None
            and (event.signature is None or event.signature == state.desired_signature)
            and transition[0].error == event.error
            and transition[0].applied_signature is None
        )
        or (
            state.error is not None
            and event.signature == state.desired_signature
            and event.quality == "full"
            and transition[0].applied_signature == event.signature
        )
        or (state.error is None and transition[0] == state)
    )


@claim
def return_to_applied_settings_updates_preparation_demand() -> None:
    returned = step(State("b", "a", "full", True), Event("request", "a"))
    assert (
        returned[1].output_mode == "current"
        and returned[1].prepare_signature == "a"
        and returned[1].build_signature is None
    )


@claim
def stack_replacement_uses_runtime_observation(state: State, event: Event) -> None:
    assume(state.desired_signature is None or state.desired_signature != "")
    assume(state.applied_signature is None or state.applied_signature != "")
    assume((state.applied_signature is None) == (state.applied_quality is None))
    assume(state.applied_quality is None or state.applied_quality in ("preview", "full"))
    assume(error_discards_applied_kernel(state))
    assume(applied_kernel_has_demand(state))
    assume(optional_preparation_signature_is_nonempty(state))
    assume(preparation_signature_has_demand(state))
    assume(event.signature is None or event.signature != "")
    assume(event.preparation_signature is None or event.preparation_signature != "")
    assume(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    assume(event.quality in ("preview", "full"))
    assume(event.kind == "stack_replace")
    transition = step(state, event)
    assert transition[0] == state and transition[1].rebuild == event.stack_changed


@claim
def grade_edit_uses_runtime_observation(state: State, event: Event) -> None:
    assume(state.desired_signature is None or state.desired_signature != "")
    assume(state.applied_signature is None or state.applied_signature != "")
    assume((state.applied_signature is None) == (state.applied_quality is None))
    assume(state.applied_quality is None or state.applied_quality in ("preview", "full"))
    assume(error_discards_applied_kernel(state))
    assume(applied_kernel_has_demand(state))
    assume(optional_preparation_signature_is_nonempty(state))
    assume(preparation_signature_has_demand(state))
    assume(event.signature is None or event.signature != "")
    assume(event.preparation_signature is None or event.preparation_signature != "")
    assume(
        event.kind != "request"
        or event.signature is not None
        or event.preparation_signature is None
    )
    assume(event.quality in ("preview", "full"))
    assume(event.kind == "grade_changed")
    transition = step(state, event)
    assert transition[0] == state and transition[1].rebuild == event.grade_referenced


@claim
def kernel_match_does_not_override_preparation_correlation() -> None:
    mismatched = step(
        State("kernel-a", None, None, False, None, "prep-a"),
        Event("preparation_result", "kernel-a", preparation_signature="prep-old"),
    )
    assert (
        mismatched[0].desired_signature == "kernel-a"
        and mismatched[0].applied_signature is None
        and mismatched[1].build_signature is None
    )


@claim
def preparation_failure_requires_current_preparation_signature() -> None:
    late = step(
        State("kernel-a", None, None, False, None, "prep-a"),
        Event("preparation_result", error="late", preparation_signature="prep-old"),
    )
    assert (
        late[0].error is None
        and late[0].desired_preparation_signature == "prep-a"
        and late[1].output_mode == "pending"
    )


@claim
def disposal_clears_node_lifecycle() -> None:
    disposed = step(
        new("b", "a", "preview", True, desired_preparation_signature="prep-b"), Event("dispose")
    )
    assert disposed[0] == new() and not output_allowed(disposed[0])


@claim
def disposal_authorizes_cleanup_without_presentation() -> None:
    disposed = step(
        new("a", error="failed", desired_preparation_signature="prep-a"), Event("dispose")
    )
    assert disposed[1] == Effects(dispose=True, affected_only=False)


@claim
def disposal_is_idempotent() -> None:
    disposed = step(new("a", "a"), Event("dispose"))
    assert disposed[0] == new() and disposed[1].dispose


@claim
def disposed_demand_rejects_correlated_late_receipts() -> None:
    late = step(new(), Event("installation_result", "a"))
    assert (
        late[0] == new()
        and not output_allowed(late[0])
        and late[1].build_signature is None
        and late[1].output_mode == "pending"
    )


@mutation(inspection_action, detects=(only_current_admitted_inspection_can_write,))
def trust_departed_editor(editor_matches: bool) -> None:
    change(editor_matches, to=True)


@mutation(inspection_action, detects=(only_current_admitted_inspection_can_write,))
def inspect_while_blocked(admitted: bool) -> None:
    change(not admitted, to=False)


@mutation(effective_bake, detects=(inspection_and_failure_override_bake,))
def inspect_baked_output(inspecting: bool) -> None:
    change(not inspecting, to=True)


@mutation(branch_verified, detects=(wrapper_requires_image_and_matching_channels,))
def ignore_alpha_selection(alpha_baked: Optional[bool], baked: bool) -> None:
    change(alpha_baked == baked, to=True)


@mutation(selection_verified, detects=(ordinary_output_requires_cleared_inspection,))
def render_inspection(require_normal: bool, inspecting: bool) -> None:
    change(require_normal and inspecting, to=False)


@mutation(_transition, detects=(lagging_full_playback_receipt_requires_authorization_at_delivery,))
def lagging_playback_ignores_authorization(event: Event) -> None:
    change(event.playback_preview, to=True)


@mutation(_transition, detects=(stale_partial_completion_requires_gesture,))
def lagging_playback_accepts_partial_quality(event: Event) -> None:
    change(event.playback_preview and event.quality == "full", to=event.playback_preview)


@mutation(_transition, detects=(recovery_requires_current_full_installation,))
def recovery_ignores_current_signature(recovery_signature_current: bool) -> None:
    change(not recovery_signature_current, to=False)


@mutation(_transition, detects=(stack_replacement_uses_runtime_observation,))
def stack_replacement_ignores_runtime_observation(event: Event) -> None:
    change(event.stack_changed, to=False)
