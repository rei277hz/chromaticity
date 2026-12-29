"""C2 Output in linear light, using the DCTL's audited HK cone and Density ray."""
from functools import lru_cache
from importlib.resources import files
import json

import jax
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, b22_capacity, b24_cone, chart, linear, stages
from .b22_spec import KNEE_MAX, RAY_STEPS
from .b24_cone import GAMUTS, HK, RADIUS_GUARD


_AUDIT = json.loads(files(__package__).joinpath("b24_audit.json").read_text())
DENSITY_MIN, DENSITY_MAX = _AUDIT["monotone_bounds"]
if not (-1. <= DENSITY_MIN < 0. < DENSITY_MAX <= 1. and _AUDIT["radius_guard"] == RADIUS_GUARD):
    raise ValueError("Invalid B24 HK audit")


@lru_cache(maxsize=1)
def tables():
    with files(__package__).joinpath("b24_cone.npy").open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
    data.flags.writeable = False
    return data


def capacity(hue, height, gamut="ap1", *, xp=np):
    return b24_cone.lookup(tables()[GAMUTS.index(gamut)], hue, height, xp=xp)


def _root(x):
    return jnp.where(x > 0., jnp.sqrt(stages._denominator(x)), 0.)


def _positive(visible, strength, knee, density, gamut):
    points = chart.enter(visible)
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    height = _root(ja**2 + HK * c)
    _, start, out, scale = b22_capacity.ray(hue, height, c, knee, density, strength, gamut, capacity)
    # Recover H' - sqrt(66 C') by differences, as in the DCTL. This retains
    # the original achromatic component even at very small Strength.
    base, root = _root(HK * c), _root(HK * out)
    delta = ja**2 / stages._denominator(height + base)
    u = delta + height * (scale - 1.) + HK * (c - out) / stages._denominator(base + root)
    light = jnp.sign(u) * _root(jnp.abs(u) * (jnp.abs(u) + 2. * root))
    moved = jnp.concatenate((light[..., None], ab * (out / stages._denominator(c))[..., None]), axis=-1)
    mapped = ap1_guard.decode(chart.close(moved))
    return jnp.where((c > start)[..., None], mapped, visible)


def compress(ap1, strength, knee, density, gamut="ap1"):
    """Split in the selected output RGB space. Both input and result are linear AP1."""
    ap1 = jnp.asarray(ap1, dtype=jnp.float64)
    if gamut == "ap1":
        rgb = ap1
        visible = jnp.maximum(rgb, 0.)
    else:
        transform = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        rgb = ap1 @ transform.T
        positive = jnp.maximum(rgb, 0.) @ np.linalg.inv(transform).T
        visible = jnp.where(jnp.any(rgb < 0., axis=-1, keepdims=True), positive, ap1)
    peak = jnp.max(rgb, axis=-1, keepdims=True)
    recovered = _positive(visible, strength, knee, density, gamut)
    result = recovered + (ap1 - visible) * (1. - strength)
    result = jnp.where(peak > 0., result, (1. - strength) * ap1 + strength * peak)
    # Exact bypass with the one-sided Strength derivative available to a cold fit.
    reset = jax.lax.stop_gradient(ap1) + (result - jax.lax.stop_gradient(result))
    return jnp.where(strength == 0., reset, result)
