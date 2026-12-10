"""Batched, differentiable forward model and full-lattice squared UCS loss."""
import jax
import jax.numpy as jnp
import numpy as np

from . import aces, linear, metric

# A Python caller can import JAX before this package sets its environment.
jax.config.update("jax_enable_x64", True)


def shape(theta, input_ap1):
    """Map scene-linear ACEScg samples to displayed linear Rec.709."""
    matrix = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta) @ linear.AP1_TO_XYZ_D65
    return aces.display_linear(jnp.asarray(input_ap1, dtype=jnp.float64) @ matrix.T)


def loss(theta, input_ap1, target_ucs):
    residual = metric.ucs(shape(theta, input_ap1)) - target_ucs
    return jnp.mean(jnp.sum(residual * residual, axis=-1))


value_and_gradient = jax.jit(jax.value_and_grad(loss))


def slider_gradients(theta, input_ap1, target_ucs):
    """Return the loss and derivatives per stop, xy unit, percent or degree."""
    value, gradient = value_and_gradient(theta, input_ap1, target_ucs)
    return float(value), dict(zip(linear.NAMES, map(float, np.asarray(gradient)), strict=True))


def unit_loss(z, input_ap1, target_ucs):
    return loss(linear.from_unit(z), input_ap1, target_ucs)


unit_value_gradient = jax.jit(jax.value_and_grad(unit_loss))
