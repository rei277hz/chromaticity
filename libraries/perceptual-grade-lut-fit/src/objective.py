"""Batched differentiable forward model and full-lattice squared UCS loss."""
import jax
import jax.numpy as jnp
import numpy as np

from . import aces, full, joint, linear, metric, tone

# A Python caller can import JAX before this package sets its environment.
jax.config.update("jax_enable_x64", True)

VARIANTS = {"linear": linear, "linear-tone": joint, "full": full}
_OUTPUT_OPTIONS = ("limit_to_gamut", "gamut")


def controls(theta, variant=None):
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"Unknown fit variant {variant}")
    for name, model in VARIANTS.items():
        if variant in (None, name) and np.shape(theta) == (len(model.NAMES),):
            return model
    raise ValueError(f"Expected {len(linear.NAMES)}, {len(joint.NAMES)} or {len(full.NAMES)} Grade controls "
                     "matching the selected fit")


def scene(theta, input_ap1, *, black_j=None, limit_to_gamut=True, gamut="ap1"):
    """Grade scene-linear ACEScg. Admit full settings before tracing."""
    model = controls(theta)
    if model is full and not isinstance(theta, jax.core.Tracer):
        full.to_unit(theta)
    matrix = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    graded = jnp.asarray(input_ap1, dtype=jnp.float64) @ matrix.T
    if model is joint:
        graded = joint.guarded_ap1(graded, theta[9:], black_j)
    elif model is full:
        graded = full.guarded_ap1(graded, theta, black_j, limit_to_gamut=limit_to_gamut, gamut=gamut)
    return graded


def shape(theta, input_ap1, *, black_j=None, limit_to_gamut=True, gamut="ap1"):
    """Map ACEScg to display-linear Rec.709."""
    return aces.display_linear(scene(theta, input_ap1, black_j=black_j,
                                     limit_to_gamut=limit_to_gamut, gamut=gamut))


def loss(theta, input_ap1, target_ucs, weights=None, *, black_j=None,
         limit_to_gamut=True, gamut="ap1"):
    displayed = shape(theta, input_ap1, black_j=black_j, limit_to_gamut=limit_to_gamut, gamut=gamut)
    residual = metric.ucs(displayed) - target_ucs
    return jnp.average(jnp.sum(residual * residual, axis=-1), weights=weights)


# The RGB space and limiting switch stay fixed throughout a fit.
compiled_shape = jax.jit(shape, static_argnames=_OUTPUT_OPTIONS)
value_and_gradient = jax.jit(jax.value_and_grad(loss), static_argnames=_OUTPUT_OPTIONS)


def slider_gradients(theta, input_ap1, target_ucs, weights=None, *, variant=None,
                     limit_to_gamut=True, gamut="ap1"):
    """Return derivatives in native slider units. Black nits at zero is singular."""
    model = controls(theta, variant)
    if model is full:
        full.to_unit(theta)
    value, gradient = value_and_gradient(theta, input_ap1, target_ucs, weights,
                                         limit_to_gamut=limit_to_gamut, gamut=gamut)
    named = dict(zip(model.NAMES, map(float, np.asarray(gradient)), strict=True))
    if model is not linear and theta[model.BLACK_INDEX] == 0:
        named[model.NAMES[model.BLACK_INDEX]] = None
    return float(value), named


def unit_loss(z, input_ap1, target_ucs, weights=None, *, limit_to_gamut=True, gamut="ap1"):
    model = controls(z)
    theta = model.from_unit(z)
    # Optimize the smooth black compression threshold even at zero nits.
    black_j = tone.black_from_unit(z[model.BLACK_INDEX]) if model is not linear else None
    return loss(theta, input_ap1, target_ucs, weights, black_j=black_j,
                limit_to_gamut=limit_to_gamut, gamut=gamut)


unit_value_gradient = jax.jit(jax.value_and_grad(unit_loss), static_argnames=_OUTPUT_OPTIONS)


def compile_unit_gradient(z, input_ap1, target_ucs, weights, *, variant=None,
                          limit_to_gamut=True, gamut="ap1"):
    """Bind one worker's lattice weights and fixed Output options to its solver."""
    controls(z, variant)
    options = dict(limit_to_gamut=limit_to_gamut, gamut=gamut)
    if weights is None:
        return unit_value_gradient.lower(z, input_ap1, target_ucs, **options).compile()
    weights = jnp.asarray(weights)
    compiled = unit_value_gradient.lower(z, input_ap1, target_ucs, weights, **options).compile()
    return lambda point, ap1, targets: compiled(point, ap1, targets, weights)
