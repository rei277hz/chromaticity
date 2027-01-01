from invariant_spec import machine, invariant, claim, witness, assume, mutation, change
from src.features.vectorscope.policy.scope import (
    AppearanceState,
    AppearanceEvent,
    AppearanceEffects,
    PreviewObservation,
    ScopeState,
    new_appearance,
    appearance_step,
    appearance_status,
    publication,
    display_current,
    preview_allowed,
    project,
)


machine(AppearanceState, AppearanceEvent, appearance_step, initializers=(new_appearance,))


@invariant
def current_appearance_has_a_matching_analysis(state: AppearanceState) -> bool:
    return state.display != "current" or (
        state.source_generation is not None
        and state.desired_analysis_generation is not None
        and state.published_analysis_generation == state.desired_analysis_generation
        and state.revision is not None
    )


@claim
def unmatched_or_different_source_receipt_is_inert(
    success: bool, active: bool, same_source: bool, exact: bool, newer: bool
) -> None:
    assume(not active or not same_source)
    assert publication(success, active, same_source, exact, newer) is None


@claim
def current_requires_exact_success(
    success: bool, active: bool, same_source: bool, exact: bool, newer: bool
) -> None:
    result = publication(success, active, same_source, exact, newer)
    assert (result == "current") == (active and same_source and exact and success)
    assert (result == "retained") == (
        active and same_source and success and not exact and not newer
    )


@claim
def superseded_success_cannot_overwrite_newer_display(active: bool, same_source: bool) -> None:
    assert publication(True, active, same_source, False, True) is None


@claim
def only_exact_failure_is_visible(
    active: bool, same_source: bool, exact: bool, newer: bool
) -> None:
    result = publication(False, active, same_source, exact, newer)
    assert result == ("failure" if active and same_source and exact else None)
    assert publication(True, active, same_source, exact, newer) != "failure"


@claim
def display_current_requires_publication_and_live_source(
    published: bool,
    revision_matches: bool,
    source_valid: bool,
) -> None:
    assert display_current(published, revision_matches, source_valid) == (
        published and revision_matches and source_valid
    )


@witness
def current_display_is_reachable() -> None:
    assert display_current(True, True, True)


@claim
def drag_preview_requires_live_cached_worker(
    scope: ScopeState, appearance: AppearanceState, draw: PreviewObservation
) -> None:
    assume(preview_allowed(scope, appearance, draw))
    assert draw.admitted and draw.dragging and draw.cached and not draw.playback
    assert draw.complete and draw.context_matches and draw.settings_match and draw.exact_ticket
    assert draw.epoch == draw.live_epoch and draw.revision == scope.revision
    assert scope.active_generation == draw.generation and scope.generation == draw.generation
    assert scope.source_generation is not None and scope.source_generation <= draw.generation
    assert (
        scope.capture_signature is not None
        and scope.active_capture_signature == scope.capture_signature
    )
    assert not scope.waiting and scope.failure_error is None and not scope.published_for_demand
    assert (
        scope.published_capture_generation is None
        or scope.published_capture_generation < draw.generation
    )


@claim
def tone_preview_requires_one_ordered_pair(
    scope: ScopeState, appearance: AppearanceState, draw: PreviewObservation
) -> None:
    assume(draw.tone and preview_allowed(scope, appearance, draw))
    assert appearance.capture_signature == scope.capture_signature
    assert appearance.source_generation == scope.source_generation
    assert appearance.analysis_signature == scope.analysis_signature
    assert appearance.desired_analysis_generation == scope.active_generation
    assert appearance.revision == draw.appearance_revision and appearance.failure_error is None
    assert (
        appearance.published_analysis_generation is None
        or appearance.published_analysis_generation < scope.generation
    )


@witness
def held_tone_can_preview_while_appearance_waits() -> None:
    scope = ScopeState(
        generation=3,
        capture_signature="pixels",
        source_signature="source",
        analysis_signature="grade",
        source_generation=1,
        revision=5,
        active_generation=3,
        active_capture_signature="pixels",
        published_capture_generation=2,
    )
    appearance = AppearanceState(
        generation=8,
        capture_signature="pixels",
        analysis_signature="grade",
        source_generation=1,
        desired_analysis_generation=3,
        published_analysis_generation=2,
        revision=6,
        waiting=True,
        display="retained",
    )
    draw = PreviewObservation(
        generation=3,
        epoch=4,
        live_epoch=4,
        revision=5,
        appearance_revision=6,
        exact_ticket=True,
        context_matches=True,
        settings_match=True,
        dragging=True,
        cached=True,
        admitted=True,
        playback=False,
        complete=True,
        tone=True,
    )
    assert preview_allowed(scope, appearance, draw)


@mutation(preview_allowed, detects=(drag_preview_requires_live_cached_worker,))
def preview_ignores_new_settings(draw: PreviewObservation) -> None:
    change(draw.settings_match, to=True)


@mutation(preview_allowed, detects=(drag_preview_requires_live_cached_worker,))
def preview_reuses_replaced_pixels(draw: PreviewObservation) -> None:
    change(draw.epoch == draw.live_epoch, to=True)


@mutation(preview_allowed, detects=(tone_preview_requires_one_ordered_pair,))
def preview_pairs_different_tone_edits(
    appearance: AppearanceState, draw: PreviewObservation
) -> None:
    change(appearance.desired_analysis_generation == draw.generation, to=True)


@mutation(publication, detects=(unmatched_or_different_source_receipt_is_inert,))
def unmatched_receipt_is_admitted(active: bool, same_source: bool) -> None:
    change(not active or not same_source, to=False)


@mutation(publication, detects=(superseded_success_cannot_overwrite_newer_display,))
def superseded_capture_overwrites_newer_display(display_newer: bool) -> None:
    change(display_newer, to=False)


@mutation(display_current, detects=(display_current_requires_publication_and_live_source,))
def display_ignores_live_context(
    published: bool,
    revision_matches: bool,
    source_valid: bool,
) -> None:
    change(published and revision_matches and source_valid, to=published and revision_matches)


@claim
def derived_request_does_not_enqueue_capture(state: AppearanceState) -> None:
    assume(
        state.capture_signature != "input"
        or state.analysis_signature != "grade"
        or state.source_generation != 1
        or state.desired_analysis_generation != 2
        or state.revision != 1
    )
    after, effects = appearance_step(
        state,
        AppearanceEvent("request", "input", "grade", 1, 2, revision=1),
    )
    assert effects == AppearanceEffects("evaluate") and after.generation == state.generation + 1


@claim
def stale_derived_result_is_inert(state: AppearanceState, event: AppearanceEvent) -> None:
    assume(event.kind == "result")
    assume(state.source_generation is None or state.generation != event.ticket_generation)
    assert appearance_step(state, event) == (state, AppearanceEffects())


@claim
def appearance_requires_both_current_tone_receipts(
    source: ScopeState,
    appearance: AppearanceState,
    revision: int,
    derived_revision: int,
) -> None:
    readout = project(source, appearance, True, True, True, True, revision, derived_revision)
    assert readout.appearance_status != "current" or (
        readout.input_status == "current"
        and source.source_generation == appearance.source_generation
        and source.capture_signature == appearance.capture_signature
        and source.generation == appearance.desired_analysis_generation
        and source.analysis_signature == appearance.analysis_signature
        and appearance.revision == derived_revision
        and source.revision == revision
        and appearance.display == "current"
    )


@claim
def playback_end_retains_only_the_plot(state: AppearanceState) -> None:
    stopped, effects = appearance_step(state, AppearanceEvent("playback_end"))
    assert effects == AppearanceEffects()
    assert stopped == AppearanceState(
        generation=state.generation, display="retained" if state.display is not None else None
    )


@mutation(project, detects=(appearance_requires_both_current_tone_receipts,))
def ignore_replaced_tone_analysis(
    input_state: ScopeState, appearance_state: AppearanceState
) -> None:
    change(appearance_state.desired_analysis_generation == input_state.generation, to=True)


@claim
def matching_derived_result_publishes_current(revision: int) -> None:
    requested = appearance_step(
        new_appearance(),
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="grade",
            source_generation=1,
            analysis_generation=1,
            ready=True,
            revision=revision,
        ),
    )
    generation = requested[0].generation
    result = appearance_step(
        requested[0],
        AppearanceEvent(
            "result",
            ticket_generation=generation,
            capture_signature="input",
            analysis_signature="grade",
            source_generation=1,
            analysis_generation=1,
            revision=revision,
            success=True,
        ),
    )
    assert (
        result[1].action == "publish" and appearance_status(result[0], revision).status == "current"
    )


@claim
def older_analysis_result_publishes_retained(revision: int) -> None:
    first = appearance_step(
        new_appearance(),
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            ready=True,
            revision=revision,
        ),
    )
    latest = appearance_step(
        first[0],
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="latest",
            source_generation=7,
            analysis_generation=2,
            ready=True,
            revision=revision + 1,
        ),
    )
    result = appearance_step(
        latest[0],
        AppearanceEvent(
            "result",
            ticket_generation=latest[0].generation,
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            success=True,
            revision=revision + 1,
        ),
    )
    assert (
        result[1].action == "publish"
        and result[0].published_analysis_generation == 1
        and result[0].display == "retained"
        and appearance_status(result[0], revision + 1).status != "current"
    )


@claim
def different_source_generation_result_is_inert(revision: int) -> None:
    first = appearance_step(
        new_appearance(),
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            ready=True,
            revision=revision,
        ),
    )
    latest = appearance_step(
        first[0],
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="latest",
            source_generation=8,
            analysis_generation=2,
            ready=True,
            revision=revision + 1,
        ),
    )
    result = appearance_step(
        latest[0],
        AppearanceEvent(
            "result",
            ticket_generation=latest[0].generation,
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            success=True,
            revision=revision + 1,
        ),
    )
    assert result == (latest[0], AppearanceEffects())


@claim
def older_than_displayed_analysis_result_is_inert(revision: int) -> None:
    first = appearance_step(
        new_appearance(),
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            ready=True,
            revision=revision,
        ),
    )
    latest = appearance_step(
        first[0],
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="latest",
            source_generation=7,
            analysis_generation=2,
            ready=True,
            revision=revision + 1,
        ),
    )
    displayed = appearance_step(
        latest[0],
        AppearanceEvent(
            "result",
            ticket_generation=latest[0].generation,
            capture_signature="input",
            analysis_signature="latest",
            source_generation=7,
            analysis_generation=2,
            success=True,
            revision=revision + 1,
        ),
    )
    result = appearance_step(
        displayed[0],
        AppearanceEvent(
            "result",
            ticket_generation=latest[0].generation,
            capture_signature="input",
            analysis_signature="older",
            source_generation=7,
            analysis_generation=1,
            success=True,
            revision=revision + 1,
        ),
    )
    assert result == (displayed[0], AppearanceEffects())


@claim
def failed_derived_result_is_visible_and_not_published(revision: int) -> None:
    requested = appearance_step(
        new_appearance(),
        AppearanceEvent(
            "request",
            capture_signature="input",
            analysis_signature="grade",
            source_generation=1,
            analysis_generation=1,
            ready=True,
            revision=revision,
        ),
    )
    generation = requested[0].generation
    result = appearance_step(
        requested[0],
        AppearanceEvent(
            "result",
            ticket_generation=generation,
            capture_signature="input",
            analysis_signature="grade",
            source_generation=1,
            analysis_generation=1,
            revision=revision,
            error="GPU unavailable",
            success=False,
        ),
    )
    readout = appearance_status(result[0], revision)
    assert (
        result[1].action is None
        and readout.status == "error"
        and readout.error == "GPU unavailable"
        and not readout.show_plot
    )


@mutation(appearance_step, detects=(older_than_displayed_analysis_result_is_inert,))
def overwrite_newer_analysis(state: AppearanceState, event: AppearanceEvent) -> None:
    change(state.published_analysis_generation > event.analysis_generation, to=False)
