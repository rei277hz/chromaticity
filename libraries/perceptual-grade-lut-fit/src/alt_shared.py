"""Place continuous shared Tone or Black Level constants on training rows only."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_model as model, control_curvature as curvature, control_landmark_select as placement
from . import control_model, control_toning_search as search


def _domain(design):
    if not design.constants or len(design.ids) != len(design.constants):
        raise ValueError("Expected a design containing only shared constants")
    low, high = np.array([model.SHARED[key][1:3] for key, _ in design.constants]).T
    return low, high - low


@jax.jit
def _warped(theta, scene):
    return model.apply("warp", model.BASELINE, theta, control_model.enter(theta, scene))


def _coordinates(z, values, warped, mode, design):
    theta = model.decode(z, design.mask(mode), design, locations=values)
    return model.from_warp(theta, warped, mode, design)[1]


@partial(jax.jit, static_argnames=("mode", "design"))
def _gradient(unit, locations, blocks, mode, design):
    def loss(z, knots, rows):
        warped, target, mass = rows
        coords = _coordinates(z, knots[0], warped, mode, design)
        return jnp.sum(mass * jnp.sum((coords - target)**2, axis=1))

    evaluate = jax.value_and_grad(loss, (0, 1))
    result = jax.lax.map(lambda rows: evaluate(unit, locations, rows), blocks)
    return jax.tree.map(lambda block: jnp.sum(block, axis=0) / jnp.sum(blocks[-1]), result)


@partial(jax.jit, static_argnames=("mode", "design"))
def _diagonal(z, values, pixels, mass, mode, design):
    def one(unit, knots, pixel):
        return _coordinates(unit, knots, pixel[None], mode, design)[0]
    jac = jax.vmap(jax.jacrev(one, (0, 1)), in_axes=(None, None, 0))(z, values, pixels)
    return tuple(jnp.sum(2. * mass[:, None, None] * part**2, axis=(0, 1)) for part in jac)


def fit(design, rows, *, steps=model.FULL_FIT["max_iterations"]):
    """Mean of per-grade weighted training MSEs divided by the reference winners' MSEs.

    Hold each winner's Linear and Warp outputs fixed during placement. Refit all
    downstream controls independently subject to a single set of shared values.
    The returned design contains only those constants, ready for a full search.
    """
    low, span = _domain(design)
    initial = np.array([float(value) for _, value in design.constants])
    # Static JAX arguments describe the family. Pass every actual location
    # dynamically so all eight seeds reuse the same compiled gradients.
    keys = tuple(key for key, _ in design.constants)
    template = model.Design.make(dict(design.edits), dict(zip(keys, low.tolist(), strict=True)))
    joint, diagonals = [], []
    shared = np.zeros_like(initial)
    for mode, winner, data, reference_loss in rows:
        if not np.isfinite(reference_loss) or reference_loss <= 0.:
            raise ValueError("Expected a positive reference training loss")
        scene, target, mass = data
        unit = design._remap(np.array(winner, dtype=float), False)
        theta = model.decode(unit, design.mask(mode), design)
        warped = np.asarray(_warped(theta, scene))
        indices, weights = curvature.sample(mass)
        dz, dk = _diagonal(unit, initial, warped[indices], weights, mode, template)
        shared += np.asarray(dk) * span**2 / reference_loss
        active = placement._downstream(mode, design)
        diagonals.append(np.asarray(dz)[active] / reference_loss)
        blocks = search._blocks((warped, target, mass), min(1024, len(scene)))
        joint.append((mode, unit, blocks, reference_loss, template))
    if not joint:
        raise ValueError("No training grades for shared placement")

    def knots(u, _):
        return (low + span * u,)

    def jacobian(u, _):
        return (np.diag(span),)

    # The settled slope transition is fixed at 65 J_A across all grades.
    solve, settings = placement.joint_solver(joint, None, len(initial), knots, jacobian,
                                              shared_transition=True, grade_grad=_gradient)
    scale = np.sqrt(curvature._regularized(np.concatenate([shared, *diagonals]) / len(joint)))
    optimum = solve(np.r_[(initial - low) / span, settings], steps, scale=scale)
    values = knots(optimum.x[:len(initial)], None)[0].tolist()
    fitted = model.Design.make(dict(design.edits), dict(zip(keys, values, strict=True)))
    if not np.isfinite(optimum.ratios).all() or min(optimum.ratios) < 0.:
        raise FloatingPointError("Invalid training ratio for shared constants")
    return {"initial": design.fields(), "design": fitted.fields(),
            "ratio": float(np.mean(optimum.ratios)), "grades": optimum.ratios,
            "iterations": int(optimum.nit), "evaluations": int(optimum.nfev),
            "stop": str(optimum.message), "converged": bool(optimum.success)}
