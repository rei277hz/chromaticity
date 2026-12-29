"""T17 gamut-relative compression and adjustable Density on the open chart."""
from functools import lru_cache
from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

from . import b16_cone, stages


PATHS = ("baseline", "original", "shared")
GAMUTS = b16_cone.GAMUTS


@lru_cache(maxsize=1)
def tables():
    with files(__package__).joinpath("b16_cone.npy").open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
    data.flags.writeable = False
    return data


def capacity(hue, ja, gamut="ap1", *, xp=np):
    """Chroma at the estimated gamut boundary for hue in degrees and signed J_A."""
    table = xp.asarray(tables()[GAMUTS.index(gamut)], dtype=xp.float64)
    return b16_cone.lookup(table, xp.asarray(hue, dtype=xp.float64), xp.asarray(ja, dtype=xp.float64), xp=xp)


def compress(points, strength, knee, density, shadow, path, gamut="ap1"):
    """Compute the half-power shoulder once and move along the selected Density path.

    Use chroma units at the incoming lightness for the shoulder. This is
    equivalent to normalizing by capacity, including at very small lightness.
    Only the historical baseline omits the final change of scale.
    """
    def shoulder(c, start, excess, width):
        span = jnp.where(width > 0., jnp.sqrt(stages._denominator(width)), 0.)
        retained = (span / (span + jnp.sqrt(stages._denominator(excess))))**2
        # Keep the small retained amount accurate even far beyond the boundary.
        flat = (1. - strength) * c + strength * (start + retained * excess)
        return flat, strength * excess * (1. - retained)

    return apply_shoulder(points, knee, density, shadow, path, gamut, shoulder)


def apply_shoulder(points, knee, density, shadow, path, gamut, shoulder):
    """Apply a shoulder in incoming chroma units, then follow its Density path."""
    if path not in PATHS:
        raise ValueError(f"Unknown Density path {path}")
    points = jnp.asarray(points, dtype=jnp.float64)
    ja, ab = points[..., 0], points[..., 1:]
    height = jnp.abs(ja)
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    boundary = capacity(hue, height, gamut, xp=jnp)
    start = knee * boundary
    active = c > start
    excess = jnp.where(active, c - start, 0.)
    width = (1. - knee) * boundary
    safe = stages._denominator
    flat, removed = shoulder(c, start, excess, width)
    flat = jnp.where(active, flat, c)
    if path == "shared":
        # P(u') - P(u), with P(u)=u/(1+u), in incoming chroma units.
        delta = -(removed / safe(c + boundary)) * (boundary / safe(flat + boundary))
        moved = height * jnp.exp2(4. * density * delta)
    else:
        slope = .9 * density / jnp.maximum(.45, knee)
        level = jnp.where(height > 0., height, shadow)
        axis = stages._slope_axis(level, shadow, 1.)
        shifted = stages._slope_root(axis - slope * removed, shadow, 1.)
        # Retain the Density derivative at reset while bypassing roundoff.
        shifted += jax.lax.stop_gradient(jnp.where(slope * removed == 0., level - shifted, 0.))
        moved = jnp.where(height > 0., shifted, height)
    gain = flat / safe(c)
    if path != "baseline":
        new_boundary = capacity(hue, moved, gamut, xp=jnp)
        gain *= jnp.where(boundary > 0., new_boundary / safe(boundary), 1.)
    # At zero lightness each shoulder determines how much chroma survives.
    out = jnp.concatenate(((jnp.sign(ja) * moved)[..., None], ab * gain[..., None]), axis=-1)
    return jnp.where(active[..., None], out, points)
