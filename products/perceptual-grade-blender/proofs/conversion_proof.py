from invariant_spec import machine, contract, ensures, claim, witness, assume, mutation, change
from src.features.grade.policy.conversion import State, Event, Effects, new, step


machine(State, Event, step, initializers=(new,))


@contract(new)
def new_contract(result: State) -> None:
    ensures(result == State("idle"))


@claim
def migration_and_deletion_require_verified_replacement(state: State, event: Event) -> None:
    action = step(state, event)[1].action
    assert action not in ("migrate", "remove") or (
        event.kind == state.phase
        and (
            (state.phase == "stage" and action == "migrate")
            or (state.phase == "migrate" and action == "remove")
        )
        and (event.source_present is not None and event.source_present)
        and not event.failed
        and event.settings_match
        and event.kernel_current
        and event.output_bound
        and event.connections_match
        and event.animation_matches
    )


@claim
def commit_requires_confirmed_deletion(state: State, event: Event) -> None:
    assert (step(state, event)[1].action == "commit") == (
        state.phase == "remove"
        and event.kind == "remove"
        and (event.source_present is not None and not event.source_present)
    )


@claim
def restore_requires_surviving_source(state: State, event: Event) -> None:
    assert step(state, event)[1].action != "restore" or (
        state.phase in ("stage", "migrate", "remove")
        and event.kind == state.phase
        and (event.source_present is not None and event.source_present)
    )


@claim
def failed_operation_with_source_restores(state: State, event: Event) -> None:
    assume(state.phase in ("stage", "migrate", "remove"))
    assume(event.kind == state.phase)
    assume((event.source_present is not None and event.source_present))
    assume(event.failed or state.phase == "remove")
    assert step(state, event) == (State("restore"), Effects("restore"))


@claim
def release_requires_verified_restoration(state: State, event: Event) -> None:
    assert (step(state, event)[1].action == "release") == (
        state.phase == "restore"
        and event.kind == "restore"
        and (event.source_present is not None and event.source_present)
        and not event.failed
        and event.restored
    )


@claim
def uncertainty_preserves_recovery_data(state: State, event: Event) -> None:
    assume(state.phase == event.kind)
    assume(
        event.source_present is None
        or (
            state.phase != "remove"
            and (event.source_present is not None and not event.source_present)
        )
        or (state.phase == "restore" and (event.failed or not event.restored))
    )
    assert step(state, event) == (State("terminal"), Effects("block"))


@claim
def terminal_and_unmatched_receipts_are_inert(state: State, event: Event) -> None:
    assume(
        state.phase == "terminal"
        or (event.kind != state.phase and not (state.phase == "idle" and event.kind == "begin"))
    )
    assert step(state, event) == (state, Effects())


@witness
def deletion_can_commit_after_native_exception() -> None:
    start = step(new(), Event("begin"))
    staged = step(start[0], Event("stage", True, False, True, True, True, True, True))
    migrated = step(staged[0], Event("migrate", True, False, True, True, True, True, True))
    removed = step(migrated[0], Event("remove", False, failed=True))
    assert (
        start[1] == Effects("stage")
        and staged[1] == Effects("migrate")
        and migrated[1] == Effects("remove")
        and removed == (State("terminal"), Effects("commit"))
    )


@witness
def failed_candidate_can_restore_and_release() -> None:
    start = step(new(), Event("begin"))
    failed = step(start[0], Event("stage", True, failed=True))
    restored = step(failed[0], Event("restore", True, restored=True))
    assert failed[1] == Effects("restore") and restored == (State("terminal"), Effects("release"))


@mutation(step, detects=(migration_and_deletion_require_verified_replacement,))
def missing_kernel_accepted(event: Event) -> None:
    change(not event.kernel_current, to=False)


@mutation(step, detects=(migration_and_deletion_require_verified_replacement,))
def unverified_animation_accepted(event: Event) -> None:
    change(not event.animation_matches, to=False)


@mutation(step, detects=(commit_requires_confirmed_deletion,))
def unknown_deletion_commits(event: Event) -> None:
    change(
        (event.source_present is not None and not event.source_present),
        to=event.source_present is None or not event.source_present,
    )


@mutation(step, detects=(release_requires_verified_restoration,))
def incomplete_restoration_discards_backup(event: Event) -> None:
    change(event.restored and not event.failed, to=not event.failed)
