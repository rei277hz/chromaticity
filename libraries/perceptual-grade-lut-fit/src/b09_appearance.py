"""B09 regional saturation on two independently shaped, disjoint supports."""
import jax.numpy as jnp

from . import b02_color as color


def midpoint(design, theta):
    """Signed displacement at half saturation, independent of skew."""
    return .25 * jnp.asarray(theta)[jnp.array(design.regional_indices)]


def regional_response(design, h, prepared):
    """Fade the displacement d u(1-u)/(1 + κ d (2u-1)), keeping its skew fixed."""
    if not any(design.kappa):
        return color.amount(h, prepared), None
    target, levels, bands = prepared
    v = color.position(jnp.clip(h, 0., target[-1]), target[-1])
    lower = v < levels[2]
    d = jnp.where(lower, bands[0], bands[-1])
    k = d * jnp.where(lower, *design.kappa)
    weight = jnp.where(lower, 1. - color._smooth_ramp(*levels[:3], v), color._smooth_ramp(*levels[-3:], v))
    # Normalize by the smaller denominator at either rim for the existing
    # conjugate quadratic inverse. The same coefficients drive the guides.
    scale = 1. - jnp.abs(k)
    return weight * d / scale, 2. * k / scale
