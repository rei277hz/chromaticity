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
    finish_allowed,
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
) -> None:
    change(owner == "adapter" and changed, to=changed)


@mutation(input_allowed, detects=(stale_observer_input_has_no_effect,))
def stale_observer_is_admitted(current_token: Optional[int], token: Optional[int]) -> None:
    change(token is None or token == current_token, to=True)
