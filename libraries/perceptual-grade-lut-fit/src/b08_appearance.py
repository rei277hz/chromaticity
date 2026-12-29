"""B08 independent regional saturation responses and proportional crossover."""
import jax.numpy as jnp

from . import b02_color as color, b06_appearance


ODDS_LIMIT = b06_appearance.REGIONAL_LIMITS["odds-match"]


def crossover_span(levels):
    """Symmetric travel about the neutral point, keeping every half at least 5% tall."""
    a, b, c, d, e = levels
    lower = (c - a) * (1. - .05 / jnp.minimum(b - a, c - b))
    upper = (e - c) * (1. - .05 / jnp.minimum(d - c, e - d))
    return jnp.clip(jnp.minimum(lower, upper), 0., .15)


def effective_levels(design, theta, levels=None):
    """Move both bends with the crossover, leaving the two outer endpoints fixed."""
    levels = jnp.asarray(design.saturation if levels is None else levels)
    if not design.crossover:
        return levels
    a, b, c, d, e = levels
    delta = theta[-1] * crossover_span(levels)
    return jnp.array([a, b + delta * (b - a) / (c - a), c + delta,
                      d + delta * (e - d) / (e - c), e])


def midpoint(design, theta):
    """Signed saturation displacement at u=1/2 at the two regional plateaus."""
    values = jnp.asarray(theta)[jnp.array(design.regional_indices[:2])]
    gain = jnp.exp2(values)
    return jnp.where(jnp.asarray(design.odds), .5 * (gain - 1.) / (gain + 1.), .25 * values)


def regional_response(design, h, prepared):
    """Fade each plateau map's displacement, preserving the algebraic inverse."""
    if not any(design.odds):
        return color.amount(h, prepared), None
    target, levels, bands = prepared
    v = color.position(jnp.clip(h, 0., target[-1]), target[-1])
    weight = (1. - color._smooth_ramp(*levels[:3], v)) + color._smooth_ramp(*levels[-3:], v)
    lower = v < levels[2]
    value = jnp.where(lower, bands[0], bands[-1])
    odds = jnp.where(lower, design.odds[0], design.odds[1])
    # Odds map u ↦ g u / (1 + (g-1)u). Normalize by min(1,g) for
    # the shared inverse. At zero the derivative of g-1 is still log(2).
    g = jnp.exp2(value)
    skew = (g - 1.) / jnp.minimum(1., g)
    return weight * jnp.where(odds, skew, value), jnp.where(odds, skew, 0.)
