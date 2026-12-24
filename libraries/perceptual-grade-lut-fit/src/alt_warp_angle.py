"""Monotone circular maps through six hue primaries and six editable midpoints."""
import jax
import jax.numpy as jnp

from . import alt_warp as prior, alt_warp_checks as checks, control_warp_tone as geometry


OPTIONS = {
    "hue-linear": ("hue-base", "Linear angle", "Join each pair of adjacent hue knots by a straight line.", -4),
    "hue-local": ("hue-base", "Local harmonic slopes",
                  "Let midpoint edits affect both neighboring primaries via the two adjacent half-sector rates.", 0),
    "hue-minmod": ("hue-base", "Minmod slopes",
                   "Use the smaller of the two adjacent half-sector rates at every knot.", -1),
    "hue-pchip": ("hue-base", "Periodic monotone cubic",
                  "Interpolate all twelve knots with Hermite cubics and local harmonic slopes.", 2),
    "hue-unit": ("hue-base", "Unit knot slopes",
                 "Keep unit angular speed at each knot up to twice the smaller neighboring half-sector rate.", -1),
    "hue-sector": ("hue-base", "Sector midpoint slope",
                   "Use the whole sector rate at its midpoint, independent of the midpoint edit.", -1),
    "hue-tight": ("hue-base", "Narrow Midpoint Hue",
                  "Reduce the midpoint edit on both flanks with a quartic remap of each half-sector.", 2),
    "hue-wide": ("hue-base", "Broad Midpoint Hue",
                 "Extend the midpoint edit on both flanks with a quartic remap of each half-sector.", 2),
}
INITIAL = tuple((key,) for key in OPTIONS)
DIAGNOSTIC = ()
_OLD = {"hue-cubic", "hue-geometric", "hue-arithmetic"}


def compatible(options):
    chosen = OPTIONS.keys() & set(options)
    return not chosen or len(chosen) == 1 and not _OLD.intersection(options)


def _knots(options, anchors):
    offsets = anchors[:, 2]
    gaps = jnp.mod(60. + jnp.roll(offsets, -1) - offsets, 360.)
    rates = gaps / 60.
    split = .5 + .005 * anchors[:, 4]
    first, last = 2. * rates * split, 2. * rates * (1. - split)
    incoming = jnp.roll(last, 1)
    if "hue-minmod" in options:
        primary = jnp.minimum(incoming, first)
        middle = jnp.minimum(first, last)
    elif "hue-unit" in options:
        primary = jnp.minimum(1., 2. * jnp.minimum(incoming, first))
        middle = jnp.minimum(1., 2. * jnp.minimum(first, last))
    else:
        if "hue-local" in options or "hue-pchip" in options:
            primary = geometry._harmonic(incoming, first)
        else:
            primary = geometry._harmonic(jnp.roll(rates, 1), rates)
        middle = rates if "hue-sector" in options else geometry._harmonic(first, last)
    return gaps, split, first, last, primary, middle


def _slopes(knots, i, upper):
    _, _, first, last, primary, middle = knots
    rate = jnp.where(upper, last[i], first[i])
    left = jnp.where(upper, middle[i], primary[i])
    right = jnp.where(upper, primary[(i + 1) % 6], middle[i])
    return rate, left, right


def _shape(options, x, fraction):
    # Shift the internal coordinate in the same angular direction on both
    # halves. The added term and its derivative vanish at both endpoints.
    # |2(2f−1)| ≤ 1.8 and max |d[x²(1−x)²]/dx| = 1/(3√3), so it cannot fold.
    amount = (2. if "hue-wide" in options else -2.) * (2. * fraction - 1.)
    return x + amount * (x * (1. - x))**2


def _cubic(x, rate, left, right):
    # Equal-spacing PCHIP slopes are positive and each is below twice
    # the interval secant. Both normalized tangents therefore lie in (0, 2).
    return prior._hermite(x, 0., 1., left / rate, right / rate)


def hue_segment(options, anchors, i, t):
    """Unwrapped destination angle in degrees relative to the left primary."""
    if OPTIONS.keys().isdisjoint(options):
        return prior.hue_segment(options, anchors, i, t)
    knots = _knots(options, anchors)
    gap, fraction = knots[0][i], knots[1][i]
    upper = t >= .5
    x = jnp.where(upper, 2. * t - 1., 2. * t)
    if "hue-linear" in options:
        y = x
    else:
        slopes = _slopes(knots, i, upper)
        if "hue-tight" in options or "hue-wide" in options:
            x = _shape(options, x, fraction)
        y = _cubic(x, *slopes) if "hue-pchip" in options else geometry._rational(x, *slopes)
    return gap * jnp.where(upper, fraction + (1. - fraction) * y, fraction * y)


def _invert(y, forward):
    def step(_, bounds):
        low, high = bounds
        mid = .5 * (low + high)
        below = forward(mid) <= y
        return jnp.where(below, mid, low), jnp.where(below, high, mid)
    low, high = jax.lax.fori_loop(0, 54, step, (jnp.zeros_like(y), jnp.ones_like(y)))
    return .5 * (low + high)


def source(options, anchors, output_hue):
    """Return the source sector and its unit coordinate after undoing a hue edit."""
    if OPTIONS.keys().isdisjoint(options):
        return checks._source(options, anchors, output_hue)
    knots = _knots(options, anchors)
    gaps, split = knots[:2]
    rel = jnp.mod(output_hue - (30. + anchors[0, 2]), 360.)
    starts = jnp.cumsum(jnp.r_[0., gaps[:-1]])
    i = jnp.searchsorted(starts[1:], rel, side="right", method="compare_all")
    y = jnp.clip((rel - starts[i]) / gaps[i], 0., 1.)
    fraction = split[i]
    upper = y >= fraction
    u = jnp.where(upper, (y - fraction) / (1. - fraction), y / fraction)
    if "hue-linear" in options:
        x = u
    else:
        slopes = _slopes(knots, i, upper)
        if "hue-pchip" in options:
            x = _invert(u, lambda t: _cubic(t, *slopes))
        else:
            x = checks._invert_rational(u, *slopes)
            if "hue-tight" in options or "hue-wide" in options:
                x = _invert(x, lambda t: _shape(options, t, fraction))
    return i, jnp.where(upper, .5 + .5 * x, .5 * x)
