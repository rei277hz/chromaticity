"""Forward-only AP1 Output with saturation and gamut-relative contours."""
from functools import lru_cache
from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

from . import b12_cone, stages


@lru_cache(maxsize=1)
def _table():
    # Cache host data so the first query can safely occur inside jit.
    with files(__package__).joinpath("ap1_cone.npy").open("rb") as stream:
        table = np.load(stream, allow_pickle=False)
    table.flags.writeable = False
    return table


def capacity(hue, ja):
    """Estimate chroma at the AP1 boundary for hue in degrees and signed J_A."""
    # A weakly typed scalar would otherwise inherit the table's float32
    # precision while the same value in a chart batch uses float64.
    hue = jnp.asarray(hue, dtype=jnp.float64)
    ja = jnp.asarray(ja, dtype=jnp.float64)
    return b12_cone.lookup(jnp.asarray(_table()), hue, ja, xp=jnp)


def thresholds(hue, ja, knee, limit, transition):
    """Shape both contours in input chroma before applying the shoulder."""
    scale = (1. - transition) * jnp.abs(ja) + transition * capacity(hue, ja)
    return knee * scale, limit * scale


def compress(points, strength, knee, limit, transition, slope, shadow):
    """Differentiable half-power shoulder on the open signed chart.

    At full strength, map excess x to x / (1 + sqrt(x / width))².
    Strength controls the fraction removed. Density steers lightness
    along the existing B12 path after measuring the input contours.
    """
    points = jnp.asarray(points, dtype=jnp.float64)
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    start, end = thresholds(hue, ja, knee, limit, transition)
    # At equality maximum would pass half the tangent through the inactive
    # square-root branch into the density shift. Keep the identity tangent.
    active = c > start
    x = jnp.where(active, c - start, 0.)
    width = end - start
    # Use the reciprocal form for a collapsed contour at black.
    # Avoid evaluating sqrt' at zero even on the inactive side of the knee.
    root = jnp.sqrt(stages._denominator(x))
    span = jnp.where(width > 0., jnp.sqrt(stages._denominator(width)), 0.)
    retained = width / (span + root)**2
    gain = retained + (1. - retained) * (start / stages._denominator(c))
    gain = jnp.where(active, (1. - strength) + strength * gain, 1.)

    # Preserve F(|J_A|) - slope*C and the sign of J_A. The zero plane is fixed.
    height = jnp.abs(ja)
    level = jnp.where(height > 0., height, shadow)
    shift = slope * strength * x * (retained - 1.)
    axis = stages._slope_axis(level, shadow, 1.)
    moved = stages._slope_root(axis + shift, shadow, 1.)
    moved += jax.lax.stop_gradient(jnp.where(shift == 0., level - moved, 0.))
    lightness = jnp.where(height > 0., jnp.sign(ja) * moved, ja)
    return jnp.concatenate((lightness[..., None], ab * gain[..., None]), axis=-1)
