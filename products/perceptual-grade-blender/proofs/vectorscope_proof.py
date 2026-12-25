from invariant_spec import machine, claim, witness, assume, mutation, change
from src.features.vectorscope.policy.scope import (
    PublicationState,
    PublicationEvent,
    PublicationDecision,
    PublicationTransition,
    publication_step,
    display_current,
    new_publication,
)


machine(PublicationState, PublicationEvent, publication_step, initializers=(new_publication,))


@claim
def unmatched_or_different_source_receipt_is_inert(
    state: PublicationState,
    event: PublicationEvent,
) -> None:
    assume(not state.active or not state.same_source)
    assert publication_step(state, event) == PublicationTransition(
        state, PublicationDecision(False, False, False)
    )


@claim
def current_requires_exact_success(state: PublicationState, event: PublicationEvent) -> None:
    effects = publication_step(state, event).effects
    assert effects.current == (
        state.active and state.same_source and state.exact and event.success
    ) and (not effects.current or effects.publish)


@claim
def superseded_success_cannot_overwrite_newer_display(state: PublicationState) -> None:
    assume(not state.exact)
    assume(state.display_newer)
    assert publication_step(state, PublicationEvent(True)) == PublicationTransition(
        state, PublicationDecision(False, False, False)
    )


@claim
def only_exact_failure_is_visible(state: PublicationState, event: PublicationEvent) -> None:
    effects = publication_step(state, event).effects
    assert effects.fail == (
        state.active and state.same_source and state.exact and not event.success
    ) and (event.success or not effects.publish)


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


@mutation(publication_step, detects=(unmatched_or_different_source_receipt_is_inert,))
def unmatched_receipt_is_admitted(state: PublicationState) -> None:
    change(not state.active or not state.same_source, to=False)


@mutation(publication_step, detects=(superseded_success_cannot_overwrite_newer_display,))
def superseded_capture_overwrites_newer_display(state: PublicationState) -> None:
    change(state.exact or not state.display_newer, to=True)


@mutation(display_current, detects=(display_current_requires_publication_and_live_source,))
def display_ignores_live_context(
    published: bool,
    revision_matches: bool,
    source_valid: bool,
) -> None:
    change(published and revision_matches and source_valid, to=published and revision_matches)
