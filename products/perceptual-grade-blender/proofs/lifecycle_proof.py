from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.policy.lifecycle import (
    State,
    Event,
    Effects,
    new,
    recovering,
    admits,
    containment,
    fallback,
    fallback_receipt,
    failure_notice,
    startup,
    inventory_effect,
    next_delay_ms,
    step,
)


machine(State, Event, step, initializers=(new,))


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State(0, "ready"))


@claim
def fallback_requires_current_admitted_demand(current: bool, admitted: bool) -> None:
    effect = fallback(current, admitted)
    assert (effect.action == "apply") == (current and admitted)
    assert (effect.retry_ms == 20) == (current and not admitted)
    assert current or effect == Effects()


@claim
def failure_is_visible_until_verified(failed: bool, marked: bool, verified: bool) -> None:
    message = failure_notice(failed, marked, verified)
    assert (message is None) == (not failed and not marked)
    assert (message == "magenta") == (verified and (failed or marked))
    assert (message == "unprotected") == ((failed or marked) and not verified)


@claim
def rejected_fallback_retains_demand(
    current: bool, deferred: bool, error: bool, installed: bool, asynchronous: bool
) -> None:
    receipt = fallback_receipt(current, deferred, error, installed, asynchronous)
    assert current or receipt == Effects()
    assert (receipt.action == "confirmed") == (current and not deferred and installed)
    assert (
        not (current and not deferred and not error and not installed)
        or receipt.action == "unconfirmed"
    )
    assert (receipt.retry_ms == 20) == (
        current and asynchronous and (deferred or (error and not installed))
    )


@claim
def error_retry_cannot_replace_a_successor() -> None:
    assert fallback(True, False).retry_ms == 20
    assert failure_notice(True, False, False) == "unprotected"
    assert fallback(True, True).action == "apply"
    assert fallback_receipt(True, False, True, False, True).action == "retry"
    assert failure_notice(True, True, False) == "unprotected"
    assert fallback(False, True) == Effects()
    assert fallback_receipt(False, False, True, False, True) == Effects()
    assert failure_notice(False, False, False) is None


@claim
def startup_requires_both_verified_passes(
    current: bool, frame: bool, grades: bool, orphan: bool, checked: bool, pending: bool
) -> None:
    effect = startup(current, frame, grades, orphan, checked, pending)
    assert (effect.scheduler_phase == "ready") == (
        current and not frame and grades and checked and not pending
    )
    assert (effect.action == "reconcile_bake") == (current and not frame and grades and not checked)
    assert current or effect == Effects()
    assert not current or effect.action is not None or effect.retry_ms is not None


@claim
def startup_repairs_missing_work_before_retry(checked: bool, pending: bool) -> None:
    assert startup(True, False, False, True, checked, pending) == Effects("repair", retry_ms=200)
    assert startup(True, False, False, False, checked, pending) == Effects(retry_ms=20)
    assert startup(True, False, True, False, False, pending).action == "reconcile_bake"
    assert startup(True, False, True, False, True, False).action == "finish"


@mutation(startup, detects=(startup_repairs_missing_work_before_retry,))
def abandon_orphaned_reader(orphaned: bool) -> None:
    change(orphaned, to=False)


@mutation(failure_notice, detects=(failure_is_visible_until_verified,))
def claim_unverified_magenta(verified: bool) -> None:
    change(verified, to=True)


@claim
def only_verified_readers_confirm_containment(
    current: bool, complete: bool, protected: bool, retried: bool
) -> None:
    effect = containment(current, complete, protected, retried)
    assert (effect.action == "confirmed") == (current and complete and protected)
    assert current or effect == Effects()


@claim
def incomplete_protection_gets_one_immediate_retry(complete: bool, protected: bool) -> None:
    assume(not complete or not protected)
    assert containment(True, complete, protected, False) == Effects("repeat")
    assert containment(True, complete, protected, True) == Effects("unconfirmed")


@mutation(containment, detects=(only_verified_readers_confirm_containment,))
def ignore_unverified_fallback(protected: bool) -> None:
    change(protected, to=True)


@mutation(fallback, detects=(fallback_requires_current_admitted_demand,))
def apply_without_admission(admitted: bool) -> None:
    change(not admitted, to=False)


@claim
def superseded_timer_preserves_new_recovery(state: State, event: Event) -> None:
    assume(state.phase != "ready" and event.generation != state.generation)
    assert next_delay_ms(state, event.generation, None) == 20


@claim
def stale_events_are_inert(state: State, event: Event) -> None:
    assume(event.generation != state.generation)
    assert step(state, event) == (state, Effects())


@claim
def begin_fences_and_supersedes(state: State) -> None:
    assert step(state, Event("begin", state.generation)) == (
        State(state.generation + 1, "changing"),
        Effects("cleanup", "changing"),
    )


@claim
def ordinary_work_requires_ready(state: State, match: bool, inside: bool) -> None:
    assert admits(state, True, match, inside) == (state.phase == "ready")


@claim
def recovery_requires_current_permit_and_scope(state: State, match: bool, inside: bool) -> None:
    assert admits(state, False, match, inside) == (
        (state.phase == "inventory" or state.phase == "repairing") and match and inside
    )


@claim
def no_concurrent_recovery_permits(state: State, event: Event) -> None:
    assume(event.scope is not None)
    assert step(state, event)[1].action != "permit" and step(state, event)[1].action != "release"


@claim
def scoped_render_cannot_advance_recovery(state: State, event: Event) -> None:
    assume(
        recovering(state)
        and event.scope == "render"
        and event.kind != "begin"
        and event.kind != "reset"
    )
    assert step(state, event)[0] == state and step(state, event)[1].scheduler_phase is None


@claim
def invalidation_failure_stays_fenced_and_retries(state: State) -> None:
    assume(state.phase == "invalidating")
    assert (
        step(state, Event("invalidation_failed", state.generation))
        == (state, Effects(scheduler_phase="recovering", retry_ms=200))
        and step(state, Event("tick", state.generation))[1].action == "invalidate"
    )


@claim
def inventory_requires_current_global_release(state: State, event: Event) -> None:
    assert step(state, event)[1].action != "inventory" or (
        state.phase == "inventory"
        and event.generation == state.generation
        and event.scope == "global"
        and event.kind == "released"
    )


@claim
def publication_requires_clean_observation(state: State, event: Event) -> None:
    assert step(state, event)[1].action != "publish" or (
        event.generation == state.generation
        and state.phase == "repairing"
        and event.scope == "global"
        and event.inventory_complete
        and event.kind == "inspected"
        and not event.drift
    )


@claim
def bake_requires_settled_publications(state: State, event: Event) -> None:
    assert step(state, event)[1].action != "bake" or (
        event.generation == state.generation
        and state.phase == "repairing"
        and event.scope == "global"
        and event.kind == "published"
        and not event.pending
        and not event.drift
    )


@claim
def drift_requires_refresh(state: State, event: Event) -> None:
    assume(
        state.phase == "repairing"
        and event.generation == state.generation
        and event.scope == "global"
        and (event.kind == "inspected" or event.kind == "verified")
        and event.drift
    )
    assume(event.inventory_complete)
    assert step(state, event) == (state, Effects("refresh", retry_ms=20))


@claim
def only_current_global_verification_reopens(state: State, event: Event) -> None:
    assume(state.phase != "ready" and event.kind != "reset")
    assert (
        step(state, event)[0].phase != "ready" and step(state, event)[1].scheduler_phase != "ready"
    ) or (
        event.generation == state.generation
        and state.phase == "repairing"
        and event.scope == "global"
        and event.inventory_complete
        and event.kind == "verified"
        and not event.drift
        and not event.pending
        and event.current
        and step(state, event)[1].scheduler_phase == "ready"
    )


@claim
def failed_repair_requires_error_output(state: State) -> None:
    assume(recovering(state))
    assert step(state, Event("failed", state.generation, "global")) == (
        State(state.generation, "inventory"),
        Effects("fail_closed", retry_ms=200),
    ) and step(state, Event("deferred", state.generation, "global")) == (
        state,
        Effects(retry_ms=20),
    )


@claim
def invalid_output_fails_closed(state: State) -> None:
    assume(state.phase == "repairing")
    assert step(state, Event("verified", state.generation, "global", inventory_complete=True)) == (
        State(state.generation, "inventory"),
        Effects("fail_closed", retry_ms=200),
    )


@claim
def release_and_render_permit_require_validated_generation(state: State, event: Event) -> None:
    action = step(state, event)[1].action
    assert (action != "release" and action != "permit") or (
        event.generation == state.generation
        and event.scope is None
        and (state.phase == "inventory" or state.phase == "repairing")
        and (
            (event.kind == "tick" and action == "release")
            or (event.kind == "render" and action == "permit")
        )
    )


@claim
def inventory_progress_requires_matched_completion(state: State, event: Event) -> None:
    assert (
        state.phase == "repairing"
        or step(state, event)[0].phase != "repairing"
        or (
            event.generation == state.generation
            and state.phase == "inventory"
            and event.kind == "inventoried"
            and event.scope == "global"
            and event.inventory_complete
        )
    )


@claim
def inventory_acceptance_requires_complete_current_scan(
    complete: bool,
    same_generation: bool,
) -> None:
    assert inventory_effect(complete, same_generation) == (
        Effects("accept_inventory") if complete and same_generation else Effects(retry_ms=20)
    )


@claim
def incomplete_inventory_cannot_retire_owners_or_reopen(state: State, event: Event) -> None:
    assume(recovering(state) and event.scope == "global" and event.generation == state.generation)
    assume(event.kind in ("inventoried", "inspected", "verified") and not event.inventory_complete)
    assert step(state, event) == (state, Effects(retry_ms=20))


@witness
def full_recovery_can_reopen() -> None:
    fenced = step(new(), Event("begin", 0))
    invalidating = step(fenced[0], Event("finish", 1))
    invalidated = step(invalidating[0], Event("invalidated", 1))
    turn = step(invalidated[0], Event("tick", 1))
    released = step(turn[0], Event("released", 1, "global"))
    inventoried = step(released[0], Event("inventoried", 1, "global", inventory_complete=True))
    inspected = step(inventoried[0], Event("inspected", 1, "global", inventory_complete=True))
    published = step(inspected[0], Event("published", 1, "global"))
    verified = step(
        published[0], Event("verified", 1, "global", current=True, inventory_complete=True)
    )
    assert (
        invalidating[1].action == "invalidate"
        and invalidated[1].scheduler_phase == "recovering"
        and turn[1].action == "release"
        and released[1].action == "inventory"
        and inventoried[1].action == "inspect"
        and inspected[1].action == "publish"
        and published[1].action == "bake"
        and verified == (State(1, "ready"), Effects(scheduler_phase="ready"))
    )


@witness
def scoped_render_during_deferred_recovery() -> None:
    fenced = step(new(), Event("begin", 0))
    invalidating = step(fenced[0], Event("finish", 1))
    invalidated = step(invalidating[0], Event("invalidated", 1))
    turn = step(invalidated[0], Event("tick", 1))
    released = step(turn[0], Event("released", 1, "global"))
    inventoried = step(released[0], Event("inventoried", 1, "global", inventory_complete=True))
    deferred = step(inventoried[0], Event("deferred", 1, "global"))
    permitted = step(deferred[0], Event("render", 1))
    scoped = step(
        permitted[0], Event("verified", 1, "render", current=True, inventory_complete=True)
    )
    assert (
        deferred[1].retry_ms == 20
        and permitted[1].action == "permit"
        and scoped == (State(1, "repairing"), Effects())
    )


@witness
def nested_undo_rejects_previous_inventory() -> None:
    fenced = step(new(), Event("begin", 0))
    invalidating = step(fenced[0], Event("finish", 1))
    invalidated = step(invalidating[0], Event("invalidated", 1))
    turn = step(invalidated[0], Event("tick", 1))
    released = step(turn[0], Event("released", 1, "global"))
    nested = step(released[0], Event("begin", 1))
    stale = step(nested[0], Event("inventoried", 1, "global", inventory_complete=True))
    assert stale == (State(2, "changing"), Effects())


@witness
def partial_verification_retries_before_reopening() -> None:
    fenced = step(new(), Event("begin", 0))
    invalidating = step(fenced[0], Event("finish", 1))
    invalidated = step(invalidating[0], Event("invalidated", 1))
    turn = step(invalidated[0], Event("tick", 1))
    released = step(turn[0], Event("released", 1, "global"))
    inventoried = step(released[0], Event("inventoried", 1, "global", inventory_complete=True))
    inspected = step(inventoried[0], Event("inspected", 1, "global", inventory_complete=True))
    published = step(inspected[0], Event("published", 1, "global"))
    partial = step(published[0], Event("verified", 1, "global", current=True, drift=True))
    retry = step(partial[0], Event("verified", 1, "global", current=True, inventory_complete=True))
    assert (
        partial == (State(1, "repairing"), Effects(retry_ms=20))
        and retry[1].scheduler_phase == "ready"
    )


@mutation(step, detects=(stale_events_are_inert,))
def accept_superseded_generation(state: State, event: Event) -> None:
    change(event.generation != state.generation, to=False)


@mutation(step, detects=(scoped_render_cannot_advance_recovery,))
def accept_scoped_repair(event: Event) -> None:
    change(event.scope != "global", to=False)


@mutation(step, detects=(only_current_global_verification_reopens, invalid_output_fails_closed))
def reopen_with_invalid_output(event: Event) -> None:
    change(not event.current, to=False)


@mutation(admits, detects=(recovery_requires_current_permit_and_scope,))
def ignore_permit_scope(state: State, matching_permit: bool, in_scope: bool) -> None:
    change(
        recovering(state) and matching_permit and in_scope,
        to=recovering(state) and matching_permit,
    )


@mutation(step, detects=(incomplete_inventory_cannot_retire_owners_or_reopen,))
def allow_incomplete_inventory(event: Event) -> None:
    change(not event.inventory_complete, to=False)


@mutation(inventory_effect, detects=(inventory_acceptance_requires_complete_current_scan,))
def accept_displaced_inventory(complete: bool, same_generation: bool) -> None:
    change(complete and same_generation, to=complete)
