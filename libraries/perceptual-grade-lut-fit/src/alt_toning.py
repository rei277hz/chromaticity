"""Fit-only interpolation and continuation laws for the five signed Toning pairs."""

import jax.numpy as jnp

from . import chart, control_appearance as response, control_landmarks as landmarks, stages


OPTIONS = {
    "tint-log": ("coordinate", "Log lightness", "Interpolate in log(1 + |J_A|).", 3),
    "tint-root": ("coordinate", "Square-root lightness", "Interpolate in √|J_A|.", 1),
    "tint-pchip": ("interpolation", "Shape-preserving cubic",
                   "Hermite interpolation with limited harmonic slopes on each opponent axis.", 5),
    "tint-smooth": ("fade", "Smooth black fade", "Use 3t² − 2t³ up to Shadows.", 1),
    "tint-quadratic": ("fade", "Quadratic black fade", "Use t² up to Shadows.", 1),
    "tint-linear-tail": ("tail", "Linear tail", "Continue the final secant above Highlights.", 1),
    "tint-damped-tail": ("tail", "Damped tail", "Extend the last interval rise by t/(1 + t).", 2),
    "tint-cone": ("plane", "Response opponents",
                  "Interpolate and add offsets before modCAM16 hue eccentricity correction.", 8),
    "tint-white": ("highlight", "Hold White", "Use the White tint at all higher levels.", -2),
    "tint-extend": ("highlight", "Extrapolate to Highlights",
                    "Continue the Midtones–White secant to the Highlights anchor.", -1),
    "tint-shared": ("highlight", "Shared highlight amount",
                    "Extend the Midtones–White secant by one shared amount in [−1, 1].", -1),
    "tint-peak": ("highlight", "Movable Highlights",
                  "Fit Highlights between 105 and 300 J_A independently per grade.", 0),
}
DIAGNOSTIC = ("tint-peak",)
_MODEL = response.FIXED.landmarks
KNOTS = _MODEL.knots[1]
PAIRS = _MODEL.colors
PEAK = landmarks.MIDDLE
AMOUNT = PAIRS[-1, 0]
_REDUCED = ("tint-white", "tint-extend", "tint-shared")


def compatible(options):
    if "tint-white" in options and any(i in options for i in ("tint-linear-tail", "tint-damped-tail")):
        return False
    # A forced quadratic or smoothstep fade would override the cubic join slope.
    return not ("tint-pchip" in options and any(i in options for i in ("tint-smooth", "tint-quadratic")))


def configure(options, names, reset, active):
    if any(i in options for i in _REDUCED):
        active[PAIRS[-1]] = False
        if "tint-shared" in options:
            names[AMOUNT] = "toning_highlight_amount"
            active[AMOUNT] = True
    if "tint-peak" in options:
        names[PEAK] = "toning_highlights_j"
        reset[PEAK] = KNOTS[-1]
        active[PEAK] = True


def start(options, z, origin):
    if any(i in options for i in _REDUCED):
        z[PAIRS[-1]] = .5
    if "tint-peak" in options:
        z[PEAK] = (KNOTS[-1] - 105.) / 195.


def decode(options, z, theta):
    if "tint-shared" in options:
        theta = theta.at[AMOUNT].set(2. * z[AMOUNT] - 1.)
    if "tint-peak" in options:
        theta = theta.at[PEAK].set(105. + 195. * z[PEAK])
    return theta


def _coordinate(options, height):
    if "tint-log" in options:
        return jnp.log1p(height)
    if "tint-root" in options:
        return jnp.where(height > 0., jnp.sqrt(stages._denominator(height)), 0.)
    return height


def _tangents(widths, values, *, tail):
    # PCHIP interior derivatives. Opposite or zero secants give a horizontal
    # tangent. Keep both candidate gradients finite when the tint is neutral.
    slopes = jnp.diff(values, axis=0) / widths[:, None]
    left, right = slopes[:-1], slopes[1:]
    w1 = (2. * widths[1:] + widths[:-1])[:, None]
    w2 = (widths[1:] + 2. * widths[:-1])[:, None]
    same = left * right > 0.
    denom = jnp.where(same, w1 * right + w2 * left, 1.)
    middle = jnp.where(same, (w1 + w2) * left * right / denom, 0.)
    last = slopes[-1:] if tail else jnp.zeros_like(slopes[-1:])
    return jnp.concatenate((slopes[:1], middle, last))


def _offset(options, theta, height, *, knots=None, first_pair=0):
    knots = jnp.asarray(KNOTS if knots is None else knots)
    if "tint-peak" in options:
        knots = knots.at[-1].set(theta[PEAK])
    levels = _coordinate(options, knots)
    x = _coordinate(options, height)
    widths = jnp.diff(levels)
    pairs = theta[PAIRS[first_pair:]]
    if "tint-cone" in options:
        # A neutral at a knot still receives the specified a/b coordinates.
        pairs = chart._opponent_scale(pairs, inverse=True)
    if "tint-white" in options:
        levels, widths, pairs = levels[:-1], widths[:-1], pairs[:-1]
    elif "tint-shared" in options or "tint-extend" in options:
        amount = theta[AMOUNT] if "tint-shared" in options else 1.
        rise = (pairs[-2] - pairs[-3]) * (widths[-1] / widths[-2])
        pairs = pairs.at[-1].set(pairs[-2] + amount * rise)
    values = jnp.concatenate((jnp.zeros((1, 2)), pairs))
    u = (x[..., None] - levels[:-1]) / widths
    t = jnp.clip(u, 0., 1.)
    if "tint-smooth" in options:
        t = t.at[..., 0].set(t[..., 0]**2 * (3. - 2. * t[..., 0]))
    elif "tint-quadratic" in options:
        t = t.at[..., 0].set(t[..., 0]**2)
    tail = "tint-linear-tail" in options or "tint-damped-tail" in options
    steps = jnp.diff(values, axis=0)
    if "tint-pchip" in options:
        slopes = _tangents(widths, values, tail=tail)
        factor = widths * t * (1. - t)
        shift = ((t**2 * (3. - 2. * t)) @ steps
                 + (factor * (1. - t)) @ slopes[:-1] - (factor * t) @ slopes[1:])
    else:
        shift = t @ steps
    if tail:
        extra = jnp.maximum(u[..., -1] - 1., 0.)
        if "tint-damped-tail" in options:
            extra = extra / (1. + extra)
        shift += extra[..., None] * steps[-1]
    return shift


def apply(options, theta, points, *, inverse=False, knots=None, first_pair=0):
    if not options and not inverse:
        return landmarks.tint(points, theta, _MODEL, knots)
    shift = _offset(options, theta, jnp.abs(points[..., 0]), knots=knots, first_pair=first_pair)
    ab = points[..., 1:]
    if "tint-cone" in options:
        ab = chart._opponent_scale(ab, inverse=True)
    moved = ab - shift if inverse else ab + shift
    if "tint-cone" in options:
        moved = chart._opponent_scale(moved, inverse=False)
    return jnp.concatenate((points[..., :1], moved), axis=-1)
