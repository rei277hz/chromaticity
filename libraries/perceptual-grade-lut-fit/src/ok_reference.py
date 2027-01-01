"""Physical-slider evaluation for the LUT-fit study, including mixed-direction stacks."""
from collections.abc import Mapping
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, linear, ok_model as model, pg01_reference as ref, pg01_spec as spec


@partial(jax.jit, static_argnames=("design", "inverse"))
def _grade(theta, scene, *, design, inverse):
    return model.grade(theta, scene, design=design, inverse=inverse)


@partial(jax.jit, static_argnames=("gamut", "space"))
def _compress(theta, scene, *, gamut, space):
    points = model.enter(scene, space)
    mapped = model.compress(points, theta[model.KNEE], theta[model.DENSITY], theta[model.STRENGTH], gamut, space)
    changed = jnp.any(points != mapped, axis=-1, keepdims=True)
    return jnp.where(changed, model.leave(mapped, space), scene)


def _output(d, scene, controls, gamut, clip_negative):
    theta = model.parameters(d, controls)
    if d.space == "cam":
        return ref._output(scene, theta, gamut, clip_negative)
    if theta[model.STRENGTH]:
        scene = ref._checked(_compress(theta, scene, gamut=gamut, space=d.space))
    if clip_negative:
        matrix = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        scene = np.maximum(scene @ matrix.T, 0.) @ np.linalg.inv(matrix).T
    return scene


def evaluate_stack(d, values, grades, directions=None, *, inverse=False, space=ref.XYZ,
                   gamut=None, output=None, clip_negative=False):
    """Evaluate open Grades in order and apply the optional forward Output only once."""
    ref._mode(inverse, gamut, clip_negative)
    if not isinstance(grades, (list, tuple)):
        raise ValueError("Expected a list of grades")
    if directions is None:
        directions = ["forward"] * len(grades)
    if len(grades) != len(directions) or any(item not in ("forward", "inverse") for item in directions):
        raise ValueError("Expected one forward or inverse direction per grade")
    if output is not None and (gamut is None or not isinstance(output, Mapping)
                               or set(output) - set(spec.OUTPUT_NAMES)):
        raise ValueError("Stack Output requires a gamut and only Output settings")
    if space != ref.XYZ and space not in ref._RGB:
        raise ValueError(f"Unknown color space {space!r}")
    pixels = ref._triples(values)
    steps = [(model.parameters(d, controls), (direction == "inverse") != inverse)
             for controls, direction in zip(grades, directions, strict=True)]
    if inverse:
        steps.reverse()
    if not steps and gamut is None:
        return pixels.copy()
    matrix = linear.AP1_TO_XYZ_D65
    if space != ref.XYZ:
        matrix = ap1_guard.gamut_matrix(ref._RGB[space]) @ matrix
    scene = pixels if space == "ACEScg" else pixels @ np.linalg.inv(matrix).T
    for theta, undo in steps:
        if undo:
            ref._linear(theta, True)  # All models use PG's Linear axes and singularity rule.
        scene = ref._checked(_grade(theta, scene, design=d, inverse=undo))
    if gamut is not None:
        scene = _output(d, scene, output, gamut, clip_negative)
    return ref._checked(scene if space == "ACEScg" else scene @ matrix.T)


def evaluate(d, values, controls=None, *, space=ref.XYZ, inverse=False, gamut=None, clip_negative=False):
    """Evaluate one Grade. Accept XYZ D65 or any PG linear RGB input space."""
    output = None
    if gamut is not None and controls is not None:
        output = {name: controls[name] for name in spec.OUTPUT_NAMES if name in controls}
    return evaluate_stack(d, values, [controls], space=space, inverse=inverse, gamut=gamut,
                          output=output, clip_negative=clip_negative)
