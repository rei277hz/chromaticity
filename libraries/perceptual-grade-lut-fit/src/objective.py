"""Batched, differentiable forward model and full-lattice squared UCS loss."""
import jax
import jax.numpy as jnp
import numpy as np

from . import aces, full, joint, linear, metric, tone

# A Python caller can import JAX before this package sets its environment.
jax.config.update("jax_enable_x64", True)


def controls(theta):
    if np.shape(theta) == (len(linear.NAMES),):
        return linear
    if np.shape(theta) == (len(joint.NAMES),):
        return joint
    if np.shape(theta) == (len(full.NAMES),):
        return full
    raise ValueError(f"Expected {len(linear.NAMES)}, {len(joint.NAMES)} or {len(full.NAMES)} Grade controls")


def shape(theta, input_ap1, *, black_j=None):
    """Map ACEScg to display-linear Rec.709. Admit full settings before tracing."""
    variant = controls(theta)
    if variant is full and not isinstance(theta, jax.core.Tracer):
        full.to_unit(theta)
    matrix = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    graded = jnp.asarray(input_ap1, dtype=jnp.float64) @ matrix.T
    if variant is joint:
        graded = joint.guarded_ap1(graded, theta[9:], black_j)
    elif variant is full:
        graded = full.guarded_ap1(graded, theta, black_j)
    return aces.display_linear(graded)


def loss(theta, input_ap1, target_ucs, weights=None, *, black_j=None):
    residual = metric.ucs(shape(theta, input_ap1, black_j=black_j)) - target_ucs
    return jnp.average(jnp.sum(residual * residual, axis=-1), weights=weights)


value_and_gradient = jax.jit(jax.value_and_grad(loss))


def slider_gradients(theta, input_ap1, target_ucs, weights=None):
    """Return derivatives in native slider units; black nits at zero is singular."""
    variant = controls(theta)
    if variant is full:
        full.to_unit(theta)
    value, gradient = value_and_gradient(theta, input_ap1, target_ucs, weights)
    named = dict(zip(variant.NAMES, map(float, np.asarray(gradient)), strict=True))
    if variant is not linear and theta[variant.BLACK_INDEX] == 0:
        named[variant.NAMES[variant.BLACK_INDEX]] = None
    return float(value), named


def unit_loss(z, input_ap1, target_ucs, weights=None):
    variant = controls(z)
    theta = variant.from_unit(z)
    # Optimize the smooth black compression threshold even at zero nits.
    black_j = tone.black_from_unit(z[variant.BLACK_INDEX]) if variant is not linear else None
    return loss(theta, input_ap1, target_ucs, weights, black_j=black_j)


unit_value_gradient = jax.jit(jax.value_and_grad(unit_loss))


def compile_unit_gradient(z, input_ap1, target_ucs, weights):
    """Bind one worker's lattice weights to its compiled solver objective."""
    if weights is None:
        return unit_value_gradient.lower(z, input_ap1, target_ucs).compile()
    weights = jnp.asarray(weights)
    compiled = unit_value_gradient.lower(z, input_ap1, target_ucs, weights).compile()
    return lambda point, ap1, targets: compiled(point, ap1, targets, weights)
