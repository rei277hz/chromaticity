"""Reversible stages surrounding the six-hue Warp experiments in the opened chart."""
import jax
import jax.numpy as jnp

from . import alt_black, alt_compression, alt_order_knots, alt_saturation, alt_tone, alt_tone_checks, alt_toning
from . import control_appearance as appearance, control_landmarks as anchors, control_toning, linear, stages, tone


_TONE = ("tone-kernel-tangent",)
_BLACK = ("black-negative-cubic",)
_TINT = ("tint-cone", "tint-linear-tail", "tint-root", "tint-smooth")
_BASE = appearance.FIXED.landmarks


def undo_linear(theta, scene):
    """Recover scene AP1 after decoding the opened chart back to linear AP1."""
    a, b, c = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    cofactors = jnp.stack((jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)))
    inverse = cofactors.T / (a @ cofactors[0])
    return scene @ inverse.T


def _negative_cubic(delta, b, k):
    # For x = −J/M in [0, 1], solve delta = b − y = c x + d x² − a x³.
    # Its derivative is at least 0.1 here. Center at the inflection m and
    # select the increasing root of the depressed cubic using the triple angle.
    a, d, c = b * (2. + k), b * (3. + 2. * k), 1. - b * k
    m = (3. + 2. * k) / (3. * (2. + k))
    h = c + d * m
    t = (delta - m * (c + m * (d - a * m))) / h
    s = jnp.where(a > 0., jnp.sqrt(jnp.where(a > 0., 3. * a / h, 1.)), 0.)
    w = 2. * jnp.sin(jnp.arcsin(jnp.clip(1.5 * s * t, -1., 1.)) / 3.)
    # Use t = (x − m)(1 − w²/3) to avoid dividing by sqrt(a) at reset.
    x = m + t / (1. - w**2 / 3.)
    return delta / (c + x * (d - a * x))


def _undo_black(level, lifted, knots, f9):
    def root(a, p, z):
        # Solve a x² + p x = z without cancellation near a linear segment.
        return 2. * z / (p + jnp.sqrt(p**2 + 4. * a * z))

    m, (q, r) = knots[3][0], knots[4]
    b, k = level / m, alt_black._k(alt_order_knots.BLACK, q)
    y = jnp.clip(lifted / m, -1., 1.)
    # The image of J = 0 is the lift itself. Positive outputs below b
    # therefore still belong to the negative branch.
    delta = jnp.maximum(b - y, 0.)
    if f9:
        negative = -_negative_cubic(delta, b, k)
    else:
        outer, inner = alt_order_knots.negative_coefficients(k, r)
        boundary = -r + b * outer * (1. - r)**2
        negative = jnp.where(y < boundary, root(b * outer, 1., 1. + y) - 1.,
                             -root(b * inner, 1. - b * k, delta))
    join = b + q * (1. - b * k)
    tail = 1. - root(-b / (1. - q**2), 1., 1. - jnp.maximum(join, y))
    positive = jnp.where(y <= join, (y - b) / (1. - b * k), tail)
    return jnp.where(jnp.abs(lifted) >= m, lifted, m * jnp.where(y < b, negative, positive))


def _tone(theta, points, knots, exact, inverse):
    target = knots[0]
    if exact:
        _, source, _ = alt_tone.landmarks_j(_TONE, theta)

    def curve(x):
        if exact:
            return alt_tone._exact(_TONE, theta, source, target, x)
        return anchors.curve(x, theta, _BASE, target)

    if not inverse:
        toned, e = control_toning.map_brightness(points, curve)
        return appearance.follow(toned, e, theta, "stronger")

    # Follow leaves H–K unchanged. The local contrast comes from the recovered
    # input brightness, so the inverse needs no saved forward intermediates.
    y = control_toning.brightness(points)
    if exact:
        h = alt_tone_checks.inverse(_TONE, theta, y, target=target)
    else:
        h = alt_order_knots.inverse_tone(theta, y, knots)
    black = y == 0.
    x = jnp.where(black, 1., h)
    value, tangent = jax.jvp(curve, (x,), (x,))
    e = jnp.where(black, 1., tangent / value)
    toned = appearance.follow(points, e, theta, "stronger", inverse=True)
    gain = tone.ray_gain(toned[..., 0], tone.HK * stages._chroma(toned[..., 1:]), x, black)
    return toned * gain[..., None]


def advance(token, theta, points, knots, *, f9=False, exact=False, inverse=False):
    """Apply or undo one pass with the caller's effective Black Level and learned knots."""
    theta = jnp.asarray(theta)
    if token == "T":
        return _tone(theta, points, knots, f9 or exact, inverse)
    if token == "B":
        if inverse:
            j = _undo_black(theta[alt_black.LEVEL], points[..., 0], knots, f9)
            return jnp.concatenate((j[..., None], points[..., 1:]), axis=-1)
        settings = theta.at[alt_black.ENDPOINT].set(knots[3][0]).at[alt_black.FRACTION].set(knots[4][0])
        if f9:
            return alt_black.apply(_BLACK, settings, points)
        return alt_order_knots.black(settings, points, knots)
    if token in ("L", "U", "N"):
        if token != "N":
            other = _BASE.colors[3:] if token == "L" else _BASE.colors[:3]
            theta = theta.at[other].set(0.)
        return alt_toning.apply(_TINT if f9 else (), theta, points, inverse=inverse, knots=knots[1])
    if token == "C":
        return alt_compression.apply(("comp-soft",) if f9 else (), theta, points,
                                     inverse=inverse, shadow=knots[2][0])
    if token == "S":
        return alt_saturation.radial(("sat-gain-contrast",) if f9 else (), theta, points,
                                     inverse=inverse, pivot=knots[4][1])
    raise ValueError(f"Unexpected Warp companion stage {token}")
