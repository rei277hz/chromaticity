"""Experimental PG 0.1.2 with one brightness law for both Warp and Tone."""
from functools import partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from . import linear, metric, pg012_model as model, pg012_reference as ref, pg012_spec as spec
from . import pg012_tone, stages, tone, warp_pipeline


LAWS = ("flat", "aces_norm", "hellwig")
PAIRS = tuple(combinations(LAWS, 2))
COEFFICIENT = pg012_tone.HK_COEFFICIENT


def _inverse_norm(c, s):
    # aces-core 069b0bc3, Lib.Academy.OutputTransform.ctl:412-433.
    # ACES divides M by this rendering-space cusp approximation during
    # chroma compression. Only its reciprocal hue shape is borrowed here.
    return 1. / (77.12896 + 11.34072 * c + 16.46899 * (c*c - s*s) + 7.88380 * (4*c*c*c - 3*c)
                 + 14.66441 * s - 6.37224 * (2*c*s) + 9.19364 * (3*s - 4*s*s*s))


_GRID = np.arange(4096) * (2 * np.pi / 4096)
_ACES_MEAN = float(np.mean(_inverse_norm(np.cos(_GRID), np.sin(_GRID))))


def weight(c, s, law):
    """Mean one over uniform hue. The Hellwig series already has unit DC."""
    if law == "flat":
        return jnp.ones_like(c)
    if law == "aces_norm":
        return _inverse_norm(c, s) / _ACES_MEAN
    if law == "hellwig":
        return metric._eccentricity(c, s)
    raise ValueError(f"Unknown hue weight {law}")


def term(q, law):
    m = stages._chroma(q[..., 1:])
    denom = stages._denominator(m)
    c = jnp.where(m == 0., 1., q[..., 1] / denom)
    s = q[..., 2] / denom
    return COEFFICIENT * m * weight(c, s, law)


def height(q, law):
    energy = q[..., 0]**2 + term(q, law)
    return jnp.where(energy > 0., jnp.sqrt(stages._denominator(energy)), 0.)


def _scale(q, linear_term, target):
    # Solve J² s² + 55 e(h) M s = target² on the destination ray.
    gain = tone.ray_gain(q[..., 0], linear_term, stages._denominator(target), target == 0.)
    return q * gain[..., None]


def warp(q, moved, law):
    # The reverse Warp first recovers the original hue and reciprocal
    # density. Recompute the term from that ray even on a hue-only edit.
    return _scale(moved, term(moved, law), height(q, law))


def map_tone(q, curve, law, *, inverse=False):
    target = pg012_tone.remap(height(q, law), curve, "jmh", "jmh", inverse=inverse)
    return _scale(q, term(q, law), target)


def curve(theta):
    return model.prepare(theta, jnp.array([0., *spec.TONE_J[:2], 100., spec.TONE_J[2]]))


@partial(jax.jit, static_argnames=("law", "inverse"))
def grade(theta, scene, law, *, inverse=False):
    """All standard controls and stages, with H–K confined to X and T."""
    d = ref.DESIGN
    step = model.prepare_stage(theta, d)
    q = model.enter(scene if inverse else scene @ linear.ap1_matrix(theta, d.linear_axes).T)
    for token in reversed(d.order) if inverse else d.order:
        if token == "T":
            q = map_tone(q, curve(theta), law, inverse=inverse)
        else:
            moved = step(token, q, inverse=inverse)
            q = warp(q, moved, law) if token == "X" else moved
    rgb = model.leave(q)
    return warp_pipeline.undo_linear(theta, rgb, d.linear_axes) if inverse else rgb


def evaluate_ap1(scene, controls=None, *, law="flat", inverse=False, gamut=None, clip_negative=False):
    """Evaluate the study Grade in signed AP1 with optional forward Output."""
    ref._mode(inverse, gamut, clip_negative)
    theta = ref.parameters(controls)
    if inverse:
        ref._linear(theta, True)
    pixels = ref._triples(scene)
    result = ref._checked(grade(theta, pixels.reshape(-1, 3), law, inverse=inverse))
    if gamut is not None:
        result = ref._checked(ref._output(result, theta, gamut, clip_negative))
    return result.reshape(pixels.shape)


@partial(jax.jit, static_argnames=("is_tone",))
def isolated(pixels, theta, is_tone):
    """Evaluate all three alternatives together for a single physical edit."""
    q = model.enter(pixels)
    if is_tone:
        spline = curve(theta)
        points = [map_tone(q, spline, law) for law in LAWS]
    else:
        moved = model.prepare_stage(theta, ref.DESIGN)("X", q, inverse=False)
        points = [warp(q, moved, law) for law in LAWS]
    return model.leave(jnp.stack(points))
