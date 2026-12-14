"""Batched, differentiable forward model and full-lattice squared UCS loss."""
import jax
import jax.numpy as jnp
import numpy as np

from . import (
    aces, full, full_density_after, full_density_after_exponential,
    full_density_after_gradual, full_density_after_gradual_exponential,
    joint, linear, metric, tone,
)

# A Python caller can import JAX before this package sets its environment.
jax.config.update("jax_enable_x64", True)

FULL_VARIANTS = {
    "full": full,
    "full-density-after-rational": full_density_after,
    "full-density-after-exponential": full_density_after_exponential,
    "full-density-after-gradual-rational": full_density_after_gradual,
    "full-density-after-gradual-exponential": full_density_after_gradual_exponential,
}


def controls(theta, variant="full"):
    if np.shape(theta) == (len(linear.NAMES),):
        return linear
    if np.shape(theta) == (len(joint.NAMES),):
        return joint
    if np.shape(theta) == (len(full.NAMES),):
        try:
            return FULL_VARIANTS[variant]
        except KeyError as error:
            raise ValueError(f"Unknown full-fit variant {variant}") from error
    raise ValueError(f"Expected {len(linear.NAMES)}, {len(joint.NAMES)} or {len(full.NAMES)} Grade controls")


def _shape(theta, input_ap1, *, black_j=None, variant="full"):
    """Map ACEScg to display-linear Rec.709. Admit full settings before tracing."""
    model = controls(theta, variant)
    full_models = (full, full_density_after, full_density_after_exponential,
                   full_density_after_gradual, full_density_after_gradual_exponential)
    if model in full_models and not isinstance(theta, jax.core.Tracer):
        model.to_unit(theta)
    matrix = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    graded = jnp.asarray(input_ap1, dtype=jnp.float64) @ matrix.T
    if model is joint:
        graded = joint.guarded_ap1(graded, theta[9:], black_j)
    elif model in full_models:
        graded = model.guarded_ap1(graded, theta, black_j)
    return aces.display_linear(graded)


def shape(theta, input_ap1, *, black_j=None):
    return _shape(theta, input_ap1, black_j=black_j)


def shape_for(variant):
    """Return the differentiable map for a named fit variant."""
    return lambda theta, input_ap1, *, black_j=None: _shape(
        theta, input_ap1, black_j=black_j, variant=variant)


def loss(theta, input_ap1, target_ucs, weights=None, *, black_j=None):
    residual = metric.ucs(shape(theta, input_ap1, black_j=black_j)) - target_ucs
    return jnp.average(jnp.sum(residual * residual, axis=-1), weights=weights)


def loss_for(variant):
    shape_fn = shape_for(variant)

    def variant_loss(theta, input_ap1, target_ucs, weights=None, *, black_j=None):
        residual = metric.ucs(shape_fn(theta, input_ap1, black_j=black_j)) - target_ucs
        return jnp.average(jnp.sum(residual * residual, axis=-1), weights=weights)

    return variant_loss


value_and_gradient = jax.jit(jax.value_and_grad(loss))
_VALUE_GRADIENTS = {
    variant: jax.jit(jax.value_and_grad(loss_for(variant)))
    for variant in FULL_VARIANTS if variant != "full"
}


def slider_gradients(theta, input_ap1, target_ucs, weights=None, *, variant="full"):
    """Return derivatives in native slider units; black nits at zero is singular."""
    model = controls(theta, variant)
    if model in (full, full_density_after, full_density_after_exponential,
                 full_density_after_gradual, full_density_after_gradual_exponential):
        model.to_unit(theta)
    gradient_fn = _VALUE_GRADIENTS.get(variant, value_and_gradient)
    value, gradient = gradient_fn(theta, input_ap1, target_ucs, weights)
    named = dict(zip(model.NAMES, map(float, np.asarray(gradient)), strict=True))
    if model is not linear and theta[model.BLACK_INDEX] == 0:
        named[model.NAMES[model.BLACK_INDEX]] = None
    return float(value), named


def unit_loss(z, input_ap1, target_ucs, weights=None):
    variant = controls(z)
    theta = variant.from_unit(z)
    # Optimize the smooth black compression threshold even at zero nits.
    black_j = tone.black_from_unit(z[variant.BLACK_INDEX]) if variant is not linear else None
    return loss(theta, input_ap1, target_ucs, weights, black_j=black_j)


unit_value_gradient = jax.jit(jax.value_and_grad(unit_loss))


def _unit_loss_for(variant):
    model = FULL_VARIANTS[variant]
    loss_fn = loss_for(variant)

    def variant_unit_loss(z, input_ap1, target_ucs, weights=None):
        theta = model.from_unit(z)
        black_j = tone.black_from_unit(z[model.BLACK_INDEX])
        return loss_fn(theta, input_ap1, target_ucs, weights, black_j=black_j)

    return jax.jit(jax.value_and_grad(variant_unit_loss))


_UNIT_VALUE_GRADIENTS = {
    variant: _unit_loss_for(variant)
    for variant in FULL_VARIANTS if variant != "full"
}


def compile_unit_gradient(z, input_ap1, target_ucs, weights, *, variant="full"):
    """Bind one worker's lattice weights to its compiled solver objective."""
    gradient_fn = _UNIT_VALUE_GRADIENTS.get(variant, unit_value_gradient)
    if weights is None:
        return gradient_fn.lower(z, input_ap1, target_ucs).compile()
    weights = jnp.asarray(weights)
    compiled = gradient_fn.lower(z, input_ap1, target_ucs, weights).compile()
    return lambda point, ap1, targets: compiled(point, ap1, targets, weights)
