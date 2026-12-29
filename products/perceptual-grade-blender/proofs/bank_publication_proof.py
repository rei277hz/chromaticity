from typing import Optional

from invariant_spec import (
    machine,
    invariant,
    contract,
    ensures,
    claim,
    witness,
    assume,
    mutation,
    change,
)
from src.features.grade.policy.bank_publication import (
    State,
    Event,
    Effects,
    _inactive_bank,
    acknowledged,
    protect_native,
    reader_allowed,
    request_save_packing,
    finish_save_packing,
    new,
    step,
)


machine(State, Event, step, initializers=(new,))


@invariant
def publication_phases_have_valid_active_bank(state: State) -> bool:
    return state.phase not in (
        "repair_gate",
        "stage",
        "select",
        "deliver",
        "restore_selector",
    ) or state.active_bank in (0, 1)


@invariant
def retry_belongs_to_current_closure(state: State) -> bool:
    return not state.close_retried or state.phase in ("repair_gate", "fail")


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State("idle"))


@claim
def staging_uses_a_valid_inactive_bank(event: Event) -> None:
    transition = step(new(), event)
    assert transition[1].action != "stage" or (
        event.kind == "begin"
        and event.active_valid
        and not event.failed
        and event.active_bank in (0, 1)
        and transition[1].bank == 1 - event.active_bank
    )


@claim
def staging_requires_authorized_admission(event: Event) -> None:
    transition = step(new(), event)
    assert transition[1].action != "stage" or (
        event.kind == "begin" and event.admitted and not event.failed
    )


@claim
def staging_requires_valid_active_receipt(event: Event) -> None:
    transition = step(new(), event)
    assert transition[1].action != "stage" or (
        event.kind == "begin" and event.active_valid and not event.failed
    )


@claim
def repair_requires_successful_closed_receipt(state: State, event: Event) -> None:
    assume(state.phase != "repair_gate" or state.active_bank in (0, 1))
    transition = step(state, event)
    assert transition[1].action != "repair" or (
        state.phase == "repair_gate"
        and event.kind == "closed"
        and not event.failed
        and event.complete
        and event.verified
        and transition[1].bank == 1 - state.active_bank
    )


@claim
def reader_writes_require_current_ownership(
    admitted: bool, same_record: bool, same_source: bool
) -> None:
    assert reader_allowed(admitted, same_record, same_source) == (
        admitted and same_record and same_source
    )


@claim
def native_protection_requires_a_current_affected_reader(
    admitted: bool, unchanged: bool, shares_bank: bool, registered: bool, same_source: bool
) -> None:
    assert protect_native(admitted, unchanged, shares_bank, registered, same_source) == (
        admitted and unchanged and (shares_bank or (not registered and same_source))
    )


@claim
def acknowledged_readers_require_complete_readback(event: Event) -> None:
    assert acknowledged(event) == (not event.failed and event.complete and event.verified)


@claim
def unchecked_delivery_restores_selector(event: Event) -> None:
    assume(event.kind == "delivered" and (not event.complete or not event.verified))
    assert step(State("deliver", 0), event) == (
        State("restore_selector", 0),
        Effects("restore_selector", 0),
    )


@claim
def superseded_work_cannot_rollback_or_repair(state: State) -> None:
    assume(state.phase != "terminal")
    assert step(state, Event("superseded")) == (
        State("terminal"),
        Effects(outcome="indeterminate"),
    )


@claim
def selector_change_requires_clean_staging_receipt(state: State, event: Event) -> None:
    assume(state.phase != "stage" or state.active_bank in (0, 1))
    transition = step(state, event)
    assert transition[1].action != "select" or (
        state.phase == "stage"
        and event.kind == "staged"
        and not event.failed
        and event.clean
        and transition[1].bank == 1 - state.active_bank
    )


@claim
def delivery_requires_selector_readback(state: State, event: Event) -> None:
    assume(state.phase != "select" or state.active_bank in (0, 1))
    transition = step(state, event)
    assert transition[1].action != "deliver" or (
        state.phase == "select"
        and event.kind == "selected"
        and not event.failed
        and event.selected_bank == 1 - state.active_bank
        and transition[1].bank == event.selected_bank
    )


@claim
def failed_staging_fails_closed_without_changing_selector(state: State) -> None:
    assume(state.phase == "stage")
    assume(state.active_bank in (0, 1))
    assert step(state, Event("staged", clean=False)) == (
        State("fail", state.active_bank),
        Effects("fail_closed", state.active_bank),
    )


@claim
def selector_failure_restores_original_bank_before_fail_closed(state: State) -> None:
    assume(state.phase == "select")
    assume(state.active_bank in (0, 1))
    assert step(state, Event("selected", selected_bank=state.active_bank)) == (
        State("restore_selector", state.active_bank),
        Effects("restore_selector", state.active_bank),
    )


@claim
def failed_selector_receipt_restores_original_bank(state: State) -> None:
    assume(state.phase == "select")
    assume(state.active_bank in (0, 1))
    assert step(state, Event("selected", selected_bank=1 - state.active_bank, failed=True)) == (
        State("restore_selector", state.active_bank),
        Effects("restore_selector", state.active_bank),
    )


@claim
def selector_restore_always_fails_closed(state: State) -> None:
    assume(state.phase == "restore_selector")
    assume(state.active_bank in (0, 1))
    assert step(state, Event("restored")) == (
        State("fail", state.active_bank),
        Effects("fail_closed", state.active_bank),
    )


@claim
def failed_closed_gate_retains_its_retry_effect(state: State) -> None:
    assume(state.phase in ("repair_gate", "fail"))
    assume(not state.close_retried)
    assert step(state, Event("closed", failed=True)) == (
        State(state.phase, state.active_bank, close_retried=True),
        Effects("fail_closed", state.active_bank),
    )


@claim
def closure_retry_exhaustion_is_indeterminate(state: State) -> None:
    assume(state.phase in ("repair_gate", "fail"))
    assume(state.close_retried)
    assert step(state, Event("closed", failed=True)) == (
        State("terminal"),
        Effects(outcome="indeterminate"),
    )


@claim
def failed_staging_never_selects_or_delivers(event: Event) -> None:
    transition = step(State("stage", 0), Event("staged", clean=event.clean, failed=True))
    assert transition[1].action == "fail_closed" and transition[0].phase == "fail"


@claim
def failed_delivery_restores_original_selector(bank: int) -> None:
    assume(bank in (0, 1))
    assert step(State("deliver", bank), Event("delivered", failed=True)) == (
        State("restore_selector", bank),
        Effects("restore_selector", bank),
    )


@claim
def terminal_outcome_requires_its_receipt(state: State, event: Event) -> None:
    transition = step(state, event)
    outcome = transition[1].outcome
    confirmed = not event.failed and event.complete and event.verified
    assert outcome == (
        "committed"
        if state.phase == "deliver" and event.kind == "delivered" and confirmed
        else "failed_closed"
        if state.phase == "fail" and event.kind == "closed" and confirmed
        else "indeterminate"
        if event.kind == "superseded" and state.phase != "terminal"
        else "indeterminate"
        if state.phase in ("repair_gate", "fail")
        and state.close_retried
        and event.kind == "closed"
        and not confirmed
        else None
    ) and (outcome is None or transition == (State("terminal"), Effects(outcome=outcome)))


@claim
def terminal_receipts_are_inert(event: Event) -> None:
    assert step(State("terminal"), event) == (State("terminal"), Effects())


@claim
def save_packing_only_repairs_dirty_generated_images(generated: bool, dirty: bool) -> None:
    assert request_save_packing(generated, dirty) == (generated and dirty)


@claim
def save_packing_requires_clean_receipt(clean: bool, error: Optional[str]) -> None:
    assert finish_save_packing(clean, error) == (
        error
        if error is not None
        else None
        if clean
        else "Grade parameter image could not be packed"
    )


@witness
def inactive_bank_is_staged_then_selected() -> None:
    started = step(new(), Event("begin", active_bank=0, admitted=True, active_valid=True))
    staged = step(started[0], Event("staged", clean=True))
    selected = step(staged[0], Event("selected", selected_bank=1))
    delivered = step(selected[0], Event("delivered", complete=True, verified=True))
    assert (
        started[1] == Effects("stage", 1)
        and staged[1] == Effects("select", 1)
        and selected[1] == Effects("deliver", 1)
        and delivered == (State("terminal"), Effects(outcome="committed"))
    )


@witness
def dirty_stage_fails_without_selector_change() -> None:
    started = step(new(), Event("begin", active_bank=0, admitted=True, active_valid=True))
    failed = step(started[0], Event("staged", clean=False))
    closed = step(failed[0], Event("closed", complete=True, verified=True))
    assert failed == (State("fail", 0), Effects("fail_closed", 0)) and closed == (
        State("terminal"),
        Effects(outcome="failed_closed"),
    )


@witness
def unauthorized_begin_fails_without_staging() -> None:
    transition = step(new(), Event("begin", active_bank=0, admitted=False))
    assert transition == (State("fail"), Effects("fail_closed"))


@witness
def damaged_active_bank_is_closed_before_repair() -> None:
    started = step(new(), Event("begin", active_bank=0, admitted=True, active_valid=False))
    repaired = step(started[0], Event("closed", complete=True, verified=True))
    staged = step(repaired[0], Event("staged", clean=True))
    selected = step(staged[0], Event("selected", selected_bank=1))
    delivered = step(selected[0], Event("delivered", complete=True, verified=True))
    assert (
        started == (State("repair_gate", 0), Effects("fail_closed", 0))
        and repaired == (State("stage", 0), Effects("repair", 1))
        and staged[1] == Effects("select", 1)
        and selected[1] == Effects("deliver", 1)
        and delivered == (State("terminal"), Effects(outcome="committed"))
    )


@witness
def repair_and_final_closure_have_separate_retries() -> None:
    started = step(new(), Event("begin", active_bank=1, admitted=True, active_valid=False))
    repair_retry = step(started[0], Event("closed", failed=True))
    repair = step(repair_retry[0], Event("closed", complete=True, verified=True))
    failed = step(repair[0], Event("staged", clean=False))
    final_retry = step(failed[0], Event("closed", failed=True))
    closed = step(final_retry[0], Event("closed", complete=True, verified=True))
    assert (
        repair_retry[1] == Effects("fail_closed", 1)
        and repair[1] == Effects("repair", 0)
        and failed[1] == Effects("fail_closed", 1)
        and final_retry[1] == Effects("fail_closed", 1)
        and closed == (State("terminal"), Effects(outcome="failed_closed"))
    )


@mutation(step, detects=(staging_uses_a_valid_inactive_bank,))
def active_bank_can_be_staged(event: Event) -> None:
    change(_inactive_bank(event.active_bank), to=event.active_bank)


@mutation(step, detects=(staging_requires_authorized_admission,))
def unauthorized_bank_can_be_staged(event: Event) -> None:
    change(not event.admitted, to=False)


@mutation(step, detects=(staging_requires_valid_active_receipt,))
def damaged_active_bank_can_be_staged(event: Event) -> None:
    change(not event.active_valid, to=False)


@mutation(step, detects=(repair_requires_successful_closed_receipt,))
def repair_can_start_before_close_receipt(event: Event) -> None:
    change(event.kind != "closed", to=False)


@mutation(step, detects=(selector_change_requires_clean_staging_receipt,))
def dirty_candidate_can_be_selected(event: Event) -> None:
    change(event.failed or not event.clean, to=event.failed)


@mutation(step, detects=(delivery_requires_selector_readback,))
def selector_readback_is_ignored(event: Event, candidate_bank: Optional[int]) -> None:
    change(event.failed or event.selected_bank != candidate_bank, to=event.failed)


@mutation(step, detects=(failed_delivery_restores_original_selector,))
def failed_delivery_is_accepted(event: Event) -> None:
    change(event.kind == "delivered" and not acknowledged(event), to=False)


@mutation(reader_allowed, detects=(reader_writes_require_current_ownership,))
def displaced_reader_is_updated(same_record: bool) -> None:
    change(same_record, to=True)


@mutation(protect_native, detects=(native_protection_requires_a_current_affected_reader,))
def ignore_foreign_bank_reader(shares_bank: bool) -> None:
    change(shares_bank, to=False)


@mutation(acknowledged, detects=(repair_requires_successful_closed_receipt,))
def incomplete_closure_permits_repair(event: Event) -> None:
    change(event.complete, to=True)


@mutation(acknowledged, detects=(unchecked_delivery_restores_selector,))
def delivery_ignores_native_output(event: Event) -> None:
    change(event.verified, to=True)


@mutation(step, detects=(superseded_work_cannot_rollback_or_repair,))
def continue_after_lifecycle_replacement(event: Event) -> None:
    change(event.kind == "superseded", to=False)


@mutation(step, detects=(closure_retry_exhaustion_is_indeterminate,))
def exhausted_closure_can_retry(state: State) -> None:
    change(state.close_retried, to=False)


@mutation(request_save_packing, detects=(save_packing_only_repairs_dirty_generated_images,))
def save_packing_includes_user_images(generated: bool, dirty: bool) -> None:
    change(generated and dirty, to=dirty)
