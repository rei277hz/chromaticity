from invariant_spec import assume, change, claim, machine, mutation, witness
from src.policy.application import State, Event, Effects, new, starting, closing, service, step


machine(State, Event, step, initializers=(new,))


@claim
def failed_startup_enters_rollback(state: State) -> None:
    assume(starting(state))
    assert step(state, Event("receipt", state.phase, True)) == (
        State("grade_admission"),
        Effects("grade_admission"),
    )


@claim
def shutdown_failure_retains_exact_owner(state: State) -> None:
    assume(closing(state))
    retry, effect = step(state, Event("receipt", state.phase, True))
    assert retry == state and effect.action == "schedule_retry"
    assert step(retry, Event("retry")) == (state, Effects(state.phase))


@claim
def stale_receipt_cannot_advance(state: State, event: Event) -> None:
    assume(event.kind == "receipt" and event.operation != state.phase)
    assert step(state, event) == (state, Effects())


@claim
def retirement_only_after_both_withdrawals(state: State, event: Event) -> None:
    assume(state.phase != "capture_retirement")
    after, effect = step(state, event)
    assert (after.phase == "capture_retirement") == (
        state.phase == "vectorscope_begin"
        and event.kind == "receipt"
        and event.operation == state.phase
        and not event.failed
    )
    assert (effect.action == "capture_retirement") == (after.phase == "capture_retirement")


@claim
def bake_finish_requires_physical_retirement(state: State, event: Event) -> None:
    assume(state.phase != "bake_finish")
    after, effect = step(state, event)
    assert (after.phase == "bake_finish") == (
        state.phase == "capture_retirement"
        and event.kind == "receipt"
        and event.operation == state.phase
        and not event.failed
    )
    assert (effect.action == "bake_finish") == (after.phase == "bake_finish")


@claim
def release_requires_teardown_receipt(state: State, event: Event) -> None:
    assert (step(state, event)[1].action == "release") == (
        state.phase == "feature_teardown"
        and event.kind == "receipt"
        and event.operation == state.phase
        and not event.failed
    )


@claim
def stale_retry_cannot_stop_reopened_runtime() -> None:
    assert step(new(), Event("retry")) == (new(), Effects())


@claim
def incomplete_observation_only_services_critical_work(phase: str, critical: bool) -> None:
    assert service(phase, True, critical) == (phase != "closed" and critical)


@witness
def startup_failure_can_release_after_retry() -> None:
    grade, _a = step(new(), Event("register"))
    bake, _b = step(grade, Event("receipt", "grade"))
    rollback, _c = step(bake, Event("receipt", "bake", True))
    withdraw, _d = step(rollback, Event("receipt", "grade_admission"))
    scope, _e = step(withdraw, Event("receipt", "bake_begin"))
    capture, _f = step(scope, Event("receipt", "vectorscope_begin"))
    failed, _g = step(capture, Event("receipt", "capture_retirement", True))
    retry, _h = step(failed, Event("retry"))
    finish, _i = step(retry, Event("receipt", "capture_retirement"))
    stopped, _j = step(finish, Event("receipt", "bake_finish"))
    teardown, _k = step(stopped, Event("receipt", "vectorscope_finish"))
    assert step(teardown, Event("receipt", "feature_teardown")) == (new(), Effects("release"))


@mutation(step, detects=(shutdown_failure_retains_exact_owner,))
def lose_failed_owner(event: Event) -> None:
    change(event.failed, to=False)


@mutation(step, detects=(stale_receipt_cannot_advance,))
def advance_wrong_phase(event: Event, state: State) -> None:
    change(event.operation != state.phase, to=False)


@mutation(service, detects=(incomplete_observation_only_services_critical_work,))
def dispatch_unobserved_work(critical: bool, observation_failed: bool) -> None:
    change(critical or not observation_failed, to=True)
