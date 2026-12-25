from invariant_spec import machine, claim, witness, assume, mutation, change
from src.policy.publication import State, Event, Effects, new, step, exclusion


machine(State, Event, step, initializers=(new,))


@claim
def callbacks_and_evaluations_advance_epoch(state: State) -> None:
    assume(state.callbacks >= 0)
    entered = step(state, Event("callback"))[0]
    returned = step(entered, Event("returned"))[0]
    evaluation = step(state, Event("evaluation"))[0]
    assert entered == State(state.epoch + 1, state.callbacks + 1, state.writer)
    assert returned == State(state.epoch + 1, state.callbacks, state.writer)
    assert evaluation == returned


@claim
def native_access_requires_a_fresh_clear_observation(state: State, event: Event) -> None:
    assume(event.kind != "release")
    _, effects = step(state, event)
    assert effects == Effects() or (event.native_clear and event.observed_epoch == state.epoch)


@claim
def active_callbacks_prevent_admission(state: State, event: Event) -> None:
    assume(state.callbacks > 0)
    assert step(state, event)[1] == Effects()


@claim
def ordinary_writers_exclude_readers_and_reentry(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action != "reserve" or (
        event.kind in ("commit", "graph")
        and not event.evaluating
        and event.render_authority is None
        and state.writer == "idle"
        and after.writer == "reserved"
    )
    assert effects.action != "enter" or (
        event.kind == "confirm"
        and not event.evaluating
        and event.render_authority is None
        and state.writer == "reserved"
        and after.writer == "active"
    )
    assert event.kind != "commit" or state.writer == "idle" or effects == Effects()


@claim
def graph_join_requires_admitted_writer(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action != "join" or (
        after == state
        and event.kind == "graph"
        and (
            (state.writer == "active" and not event.evaluating and event.render_authority is None)
            or (state.writer == "idle" and event.evaluating and event.render_authority == True)
        )
    )


@claim
def render_exception_requires_live_authority(state: State, event: Event) -> None:
    assume(event.evaluating or event.render_authority is not None or event.kind == "render")
    after, effects = step(state, event)
    assert effects == Effects() or (
        after == state
        and effects.action in ("join", "retire", "render")
        and state.writer == "idle"
        and event.evaluating
        and event.render_authority == True
    )


@claim
def reset_requires_exclusive_access(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action != "reset" or (
        event.kind == "reset"
        and not event.evaluating
        and state.writer == "idle"
        and after.epoch == state.epoch + 1
    )


@claim
def release_requires_unchanged_quiescence(state: State, event: Event) -> None:
    after, effects = step(state, event)
    assert effects.action != "release" or (
        after == state
        and event.kind == "release"
        and state.epoch == event.observed_epoch
        and state.writer == "idle"
        and not event.evaluating
        and not event.tickets
    )


@witness
def ordinary_graph_can_compose() -> None:
    reserved, reserve = step(new(), Event("commit", 0, native_clear=True))
    active, enter = step(reserved, Event("confirm", 0, native_clear=True))
    joined, join = step(active, Event("graph", 0, native_clear=True))
    assert reserve.action == "reserve" and enter.action == "enter" and join.action == "join"
    assert step(joined, Event("leave"))[0] == new()


@witness
def parked_render_can_compose_and_retire() -> None:
    active = step(new(), Event("evaluation"))[0]
    graph = Event("graph", 1, native_clear=True, evaluating=True, render_authority=True)
    retire = Event("retire", 1, native_clear=True, evaluating=True, render_authority=True)
    assert step(active, graph)[1].action == "join" and step(active, retire)[1].action == "retire"


@witness
def reset_can_release() -> None:
    reset, effects = step(new(), Event("reset", 0, native_clear=True))
    assert effects.action == "reset" and step(reset, Event("release", 1))[1].action == "release"


@mutation(step, detects=(native_access_requires_a_fresh_clear_observation,))
def ignore_native_reader(event: Event) -> None:
    change(not event.native_clear, to=False)


@mutation(exclusion, detects=(native_access_requires_a_fresh_clear_observation,))
def reuse_stale_inspection(state: State, event: Event) -> None:
    change(event.observed_epoch != state.epoch, to=False)


@mutation(exclusion, detects=(graph_join_requires_admitted_writer,))
def join_during_evaluation() -> None:
    change("Blender render or compositor evaluation is active", to=None)


@mutation(exclusion, detects=(ordinary_writers_exclude_readers_and_reentry,))
def join_unconfirmed_writer(state: State, event: Event) -> None:
    change(state.writer == "reserved", to=state.writer == "reserved" and event.kind != "graph")


@mutation(exclusion, detects=(render_exception_requires_live_authority,))
def trust_detached_preflight(event: Event) -> None:
    change(not event.render_authority, to=False)


@mutation(step, detects=(release_requires_unchanged_quiescence,))
def release_with_pending_ticket(event: Event) -> None:
    change(event.tickets, to=False)
