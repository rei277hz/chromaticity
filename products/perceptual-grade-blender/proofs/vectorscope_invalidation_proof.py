from typing import Optional

from invariant_spec import machine, claim, witness, assume, mutation, change
from src.features.vectorscope.policy.invalidation import (
    State,
    Event,
    Effects,
    new,
    step,
    _impact,
    replace_inputs,
    output_only,
    object_update,
    reusable,
)


machine(State, Event, step, initializers=(new,))


@claim
def live_input_replacement_retires_previous_capture(matches: Optional[bool]) -> None:
    assert replace_inputs(matches) == (matches == False)


@claim
def sampled_outputs_are_never_suppressed(pointer: Optional[int], sampled: bool) -> None:
    ignored = output_only(pointer, sampled)
    assert ignored is None or (ignored == pointer and not sampled)
    assert (ignored is None) == (sampled or pointer is None)


@claim
def evaluated_geometry_requires_fresh_pixels(transform: Optional[bool]) -> None:
    assert object_update(transform, True, False) == "geometry"
    assert object_update(transform, None, True) == "geometry"
    assert object_update(transform, None, False) == "geometry"


@claim
def plain_mesh_tags_preserve_reuse(transform: Optional[bool], simple: bool) -> None:
    expected = "semantic" if transform is None or transform else None
    assert object_update(transform, True, True) == expected
    assert object_update(transform, False, simple) == expected


@claim
def incomplete_updates_force_recapture(state: State) -> None:
    assert step(state, Event("incomplete")) == (State("pixels"), Effects())


@claim
def tracked_images_invalidate_in_every_domain(state: State) -> None:
    assert step(state, Event("image")) == (State("pixels"), Effects())


@claim
def output_only_updates_are_inert(event: Event, state: State) -> None:
    assume(event.kind in ("image", "geometry", "mesh", "semantic"))
    assume(event.output_only)
    assert step(state, event) == (state, Effects())


@claim
def mesh_reuse_requires_a_matching_witness(shader: bool, layers: bool, matches: bool) -> None:
    mesh = Event("mesh", shader=shader, render_layers=layers, mesh_matches=matches)
    after = step(new(), mesh)[0]
    assert (after.impact == "pixels") == ((shader or layers) and not matches)
    assert after.impact != "route"


@claim
def geometry_invalidates_only_surface_readers(shader: bool, layers: bool) -> None:
    after = step(new(), Event("geometry", shader=shader, render_layers=layers))[0]
    assert (after.impact == "pixels") == (shader or layers)
    assert after.impact != "route"


@claim
def semantic_recheck_requires_uncovered_dependency(event: Event) -> None:
    assume(event.kind == "semantic" and not event.output_only)
    after = step(new(), event)[0]
    assert after.impact != "pixels"
    assert not event.shader or (after.impact == "clean") == (
        event.coverage_invariant and (event.owner or event.input_tree)
    )
    assert event.shader or (after.impact == "route") == (
        event.render_layers and not (event.input_graph_covered and event.input_tree)
    )


@claim
def batch_cannot_weaken_an_earlier_invalidation(state: State, event: Event) -> None:
    assume(event.kind != "apply")
    after, effects = step(state, event)
    assert effects == Effects()
    assert state.impact != "pixels" or after.impact == "pixels"
    assert state.impact == "clean" or after.impact != "clean"


@claim
def batch_applies_once_to_both_tone_plots(state: State, tone: bool) -> None:
    cleared, effects = step(state, Event("apply", tone=tone))
    assert cleared == new()
    assert effects.appearance == (tone and state.impact != "clean")
    assert (effects.invalidate is None) == (state.impact == "clean")
    assert (effects.invalidate == "pixels") == (state.impact == "pixels")
    assert (effects.invalidate == "route") == (state.impact == "route")
    assert step(cleared, Event("apply", tone=tone))[1] == Effects()


@claim
def only_playback_freezes_frame_updates() -> None:
    assert step(new(), Event("frame", playing=True))[0] == new()
    assert step(new(), Event("frame"))[0] == State("pixels")
    assert step(new(), Event("playback_end"))[0] == State("pixels")
    assert step(new(), Event("settings"))[0] == State("route")


@claim
def cached_analysis_requires_the_entire_receipt(
    capture: bool, source: bool, generation: bool, analysis: bool
) -> None:
    assert reusable(capture, source, generation, analysis) == (
        capture and source and generation and analysis
    )


@witness
def shared_output_can_invalidate_the_input_route() -> None:
    ignored = output_only(31, True)
    shared = Event("semantic", output_only=ignored == 31, shader=True)
    assert step(new(), shared) == (State("route"), Effects())


@witness
def geometry_wins_over_a_later_route_edit() -> None:
    geometry = step(new(), Event("geometry", shader=True))[0]
    mixed = step(geometry, Event("semantic", shader=True))[0]
    assert step(mixed, Event("apply", tone=True))[1] == Effects("pixels", True)


@witness
def unchanged_route_can_reuse_a_complete_analysis() -> None:
    edit = step(new(), Event("settings"))[0]
    assert step(edit, Event("apply"))[1] == Effects("route")
    assert reusable(True, True, True, True)


@mutation(object_update, detects=(evaluated_geometry_requires_fresh_pixels,))
def discard_deformation_flag(simple_mesh: bool) -> None:
    change(not simple_mesh, to=False)


@mutation(replace_inputs, detects=(live_input_replacement_retires_previous_capture,))
def trust_unchanged_semantic_route(same_ids: Optional[bool]) -> None:
    change(same_ids is not None and not same_ids, to=False)


@mutation(output_only, detects=(sampled_outputs_are_never_suppressed,))
def suppress_shared_output(used_as_input: bool) -> None:
    change(used_as_input, to=False)


@mutation(_impact, detects=(incomplete_updates_force_recapture,))
def ignore_incomplete_scan(event: Event) -> None:
    change(event.kind in ("incomplete", "playback_end"), to=event.kind == "playback_end")


@mutation(_impact, detects=(mesh_reuse_requires_a_matching_witness,))
def trust_unknown_mesh(event: Event) -> None:
    change(event.mesh_matches, to=True)


@mutation(_impact, detects=(output_only_updates_are_inert,))
def recapture_for_output_noise(event: Event) -> None:
    change(event.output_only, to=False)


@mutation(step, detects=(batch_cannot_weaken_an_earlier_invalidation,))
def demote_pixel_changes(state: State) -> None:
    change(state.impact == "pixels", to=False)


@mutation(step, detects=(batch_applies_once_to_both_tone_plots,))
def leave_distribution_current(event: Event) -> None:
    change(event.tone, to=False)


@mutation(reusable, detects=(cached_analysis_requires_the_entire_receipt,))
def reuse_previous_source_incarnation(same_generation: bool) -> None:
    change(same_generation, to=True)
