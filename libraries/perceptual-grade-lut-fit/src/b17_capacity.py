"""B17 bounded gamut shoulders, evaluated without solving for a crossing."""
import jax.numpy as jnp
import numpy as np

from . import b16_capacity, stages


MODELS = ("A", "B", "C", "D")
PATHS = ("original", "shared")
EDGE_MIN, EDGE_MAX = .125, .99
KNEE_MAX = .99999


def _span_bounds(headroom, xp):
    # At the incoming gamut boundary, 1 - output = (1 - knee) * (1 - edge).
    return xp.maximum(1.e-5, headroom / .875), xp.minimum(1., headroom / .01)


def from_b(protection, edge, *, xp=np):
    """Decode B's fixed edge target and independent protection to A controls.

    The two linear segments on each slider make the DCTL reset identical
    across all four models. Interpolate the small headrooms from the high
    end to preserve accuracy at the narrowest knees.
    """
    headroom = xp.where(edge <= .25, .2625 + (.25 - edge) * (.875 - .2625) / .125,
                        1.e-7 + (.99 - edge) * (.2625 - 1.e-7) / .74)
    low, high = _span_bounds(headroom, xp)
    fraction = xp.where(protection <= .65, 1. - (13. / 14.) * protection / .65,
                        (KNEE_MAX - protection) / (14. * (KNEE_MAX - .65)))
    span = low + (high - low) * fraction
    return 1. - span, 1. - headroom / span


def to_b(knee, edge):
    """Translate fitted A values to B. At a collapsed interval use reset Protection."""
    span = 1. - np.asarray(knee)
    headroom = np.clip(span * (1. - np.asarray(edge)), 1.e-7, .875)
    low, high = _span_bounds(headroom, np)
    fraction = np.divide(span - low, high - low, out=np.full_like(headroom, 1. / 14.), where=high > low)
    protection = np.where(fraction >= 1. / 14., (1. - fraction) * .65 * 14. / 13.,
                          KNEE_MAX - fraction * 14. * (KNEE_MAX - .65))
    raw = np.where(headroom >= .2625, .25 - (headroom - .2625) * .125 / (.875 - .2625),
                   .99 - (headroom - 1.e-7) * .74 / (.2625 - 1.e-7))
    return np.clip(protection, 0., KNEE_MAX), np.clip(raw, EDGE_MIN, EDGE_MAX)


def shoulder(excess, width, edge, shape, model):
    """Map nonnegative excess chroma into the remaining span at the knee.

    Use only powers of numbers in (0, 1]. Above the incoming boundary
    factor the largest power out of the denominator before evaluating it.
    This also keeps a collapsed zero-lightness contour exactly black.
    """
    outside = excess > width
    scale = jnp.where(outside, width, excess)
    ratio = scale / stages._denominator(jnp.where(outside, excess, width))
    if model == "D":
        # h(x) = x + t*(x-1)^3/x^2 for x>1. Value, slope and curvature
        # are unchanged at the pivot. h grows without bound even at t=-.9.
        t = shape * (.75 - .15 * shape)
        ratio = jnp.where(outside, ratio / (1. + t * (1. - ratio)**3), ratio)
    # Only the prefactor matters at zero. Avoid differentiating 0^p.
    positive = ratio > 0.
    ratio = stages._denominator(ratio)
    p = -jnp.log(2.) / jnp.log(edge)
    if model == "C":
        # The middle term's exponent becomes 1-q in reciprocal coordinates.
        q = .5 + jnp.where(outside, -.25, .25) * shape
        p = 2. * p
        terms = 2. * ratio**(p * q) + ratio**p
    elif model in ("A", "B", "D"):
        terms = ratio**p
    else:
        raise ValueError(f"Unknown B17 shoulder {model}")
    return scale * jnp.exp(-jnp.log1p(jnp.where(positive, terms, 0.)) / p)


def compress(points, knee, edge, shape, density, shadow, model, path, gamut="ap1"):
    """Evaluate an enabled B17 Output from raw slider values on the open chart."""
    if path not in PATHS:
        raise ValueError(f"Unknown B17 Density path {path}")
    if model == "B":
        knee, edge = from_b(knee, edge, xp=jnp)

    def bend(chroma, start, excess, width):
        retained = shoulder(excess, width, edge, shape, model)
        return start + retained, excess - retained

    return b16_capacity.apply_shoulder(points, knee, density, shadow, path, gamut, bend)
