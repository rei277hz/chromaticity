"""B07 contrast and brightness inside the two lowest T12 intervals."""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import alt_order_knots, alt_tone, alt_tone_checks, b02_tone, control_toning
from . import control_warp_tone as warp, stages, tone


class _Rational(NamedTuple):
    source: object
    target: object
    slopes: object


class _Smooth(NamedTuple):
    source: object
    amount: object


def supports(design, target, geometry=None):
    """Return (low, pivot, high) in nominal T12 output coordinates for each active slider."""
    law = design.shadow_id
    g = design.geometry_values if geometry is None else geometry
    s, m = target[1:3]
    if law == "off":
        return ()
    if law in ("current", "adaptive"):
        return ((0., s, m),)
    if law == "local":
        left, right = g
        return (((1. - left) * s, s, s + right * (m - s)),)
    if law in ("detail", "brightness"):
        fraction, width = g
        pivot = s + fraction * (m - s)
        span = (s + (1. - width) * (pivot - s), pivot, m - (1. - width) * (m - pivot))
        return (span,) * (2 if law == "brightness" else 1)
    if law == "split":
        low, high = g
        return ((0., low * s, s), (s, s + high * (m - s), m))
    if law == "double":
        split, low, high = g
        cut = s + split * (m - s)
        return ((s, s + low * (cut - s), cut), (cut, cut + high * (m - cut), m))
    raise ValueError("Unknown B07 shadow curve")


def prepare(theta, target, design, geometry=None):
    """The first four fields contain T12 before the localized output remaps."""
    law = design.shadow_id
    direct = law in ("current", "adaptive")
    theta = jnp.asarray(theta)
    base = theta if direct else theta.at[alt_tone.SHADOW].set(0.)
    x, y, rates, slopes = b02_tone.prepare(base, target, 12)
    if law not in ("current", "off") and design.beta:
        difference = (rates[0] - rates[1]) / (rates[0] + rates[1])
        slopes = slopes.at[1].multiply(jnp.exp2(-design.beta * difference**2))

    edits = []
    if not direct and law != "off":
        regions = supports(design, y, geometry)
        brightness = law == "brightness"
        for i, span in enumerate(regions[:1] if brightness else regions):
            q = theta[alt_tone.SHADOW] if not i else theta[-1]
            nodes = jnp.array(span)
            if design.smooth:
                if brightness:
                    raise ValueError("Brightness requires the rational remap")
                edits.append(_Smooth(nodes, jnp.exp2(q / 3.) - 1.))
            else:
                dest = nodes
                if brightness:
                    # Multiply the ratio of the two rises by 2^b. Keep
                    # endpoint derivatives at 1 and pivot derivative at 2^q.
                    lo, pivot, hi = span
                    gain = jnp.exp2(theta[-1])
                    shift = (gain - 1.) * (pivot - lo) * (hi - pivot) / (gain * (pivot - lo) + hi - pivot)
                    dest = nodes.at[1].add(shift)
                edits.append(_Rational(nodes, dest, jnp.array([1., jnp.exp2(q), 1.])))
    return x, y, rates, slopes, tuple(edits)


def _smooth(x, amount):
    # On either side, normalize distance from the pivot by its own
    # width. Each pass has derivative 1+k(1-t²)²(1-7t²) >= 17/49 for
    # -1/2 <= k <= 1. The second derivative vanishes at all three joins.
    for _ in range(3):
        x = x + x * amount * (1. - x**2)**3
    return x


def _edit(h, edit, *, inverse=False):
    lo, pivot, hi = edit.source
    inside = (lo < h) & (h < hi)
    if isinstance(edit, _Smooth):
        width = jnp.where(h < pivot, pivot - lo, hi - pivot)
        t = jnp.where(inside, (h - pivot) / width, 0.)
        if inverse:
            absolute = b02_tone._bisect(jnp.abs(t), lambda x: _smooth(x, edit.amount))
            u = jnp.copysign(absolute, t)
        else:
            u = _smooth(t, edit.amount)
        # Add displacement to preserve tiny values at the outer endpoints.
        result = h + width * (u - t)
    elif inverse:
        result = alt_tone_checks._undo_rational(h, *edit)
    else:
        # The unit-secant case at distance t from the pivot is
        # t (a + (1-a)t) / (1 + (a-1)t(1-t)). Evaluate the general
        # rational quadratic so the same code admits brightness edits.
        i = (h >= pivot).astype(jnp.int32)
        width = jnp.diff(edit.source)[i]
        height = jnp.diff(edit.target)[i]
        t = jnp.where(inside, (h - edit.source[i]) / width, 0.)
        u = warp._rational(t, height / width, edit.slopes[i], edit.slopes[i + 1])
        result = edit.target[i] + height * u
    return jnp.where(inside, result, h)


def remap(h, prepared, *, inverse=False):
    """Inversion first removes the localized edit, then the underlying T12 curve."""
    if inverse:
        for edit in reversed(prepared[4]):
            h = _edit(h, edit, inverse=True)
        return b02_tone.remap(h, prepared[:4], 12, inverse=True)
    h = b02_tone.remap(h, prepared[:4], 12)
    for edit in prepared[4]:
        h = _edit(h, edit)
    return h


def apply(theta, points, prepared, *, inverse=False):
    h = control_toning.brightness(points)
    result = remap(h, prepared, inverse=inverse)
    gain = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(points[..., 1:]),
                         stages._denominator(result), h == 0.)
    return points * gain[..., None]


def intent(prepared, h, second=False):
    """Support and intended sign of an increasing control at fixed input brightness."""
    nominal = b02_tone.remap(h, prepared[:4], 12)
    edits = prepared[4]
    brightness = second and len(edits) == 1
    lo, pivot, hi = edits[int(second and not brightness)].source if edits else prepared[1][:3]
    sign = jnp.ones_like(h) if brightness else jnp.sign(nominal - pivot)
    return (lo < nominal) & (nominal < hi), sign


def _grid(nodes):
    return jnp.linspace(nodes[:-1], nodes[1:], 257, axis=1).ravel()


def _with_slope(fn, x):
    return jax.jvp(fn, (x,), (jnp.ones_like(x),))


def _relative(actual, expected):
    return jnp.max(jnp.abs(actual - expected) / (1. + jnp.abs(expected)))


@partial(jax.jit, static_argnums=0, static_argnames=("per_sample",))
def probes(design, theta, *, per_sample=False):
    """Test full remap and both sides of every nominal and internal join."""
    prepared = prepare(theta, alt_order_knots.knots(design.locations)[0], design)
    source, target, _, slopes, edits = prepared
    curve = partial(remap, prepared=prepared)
    x = jnp.r_[source, 1.1 * source[-1], 2. * source[-1]]
    expected = jnp.r_[target, target[-1] + slopes[-1] * (x[-2:] - source[-1])]
    endpoints = _relative(curve(x), expected)
    if design.shadow_id == "local":
        slopes = slopes.at[1].multiply(jnp.exp2(theta[alt_tone.SHADOW]))
    near = source[1:, None] + jnp.diff(source)[:, None] * jnp.array([-1.e-12, 0.])
    jump = _relative(_with_slope(curve, near)[1], slopes[1:, None])
    rows = [_grid(source), x]
    for i, edit in enumerate(edits):
        nodes = edit.source
        # Use independent expectations at the new joins. S5 moves only
        # the pivot, by changing the ratio of the two interval heights.
        dest = nodes
        if design.shadow_id == "brightness":
            lo, pivot, hi = nodes
            frac = 1. / (1. + (hi - pivot) / (pivot - lo) * jnp.exp2(-theta[-1]))
            dest = nodes.at[1].set(lo + frac * (hi - lo))
        nominal_input = b02_tone.remap(nodes, prepared[:4], 12, inverse=True)
        endpoints = jnp.maximum(endpoints, _relative(curve(nominal_input), dest))
        distances = jnp.diff(nodes)
        widths = jnp.r_[distances[0], distances.min(), distances[1]]
        offsets = nodes[:, None] + 1.e-12 * widths[:, None] * jnp.array([-1., 0., 1.])
        q = theta[-1] if i else theta[alt_tone.SHADOW]
        tangent = jnp.array([1., jnp.exp2(q), 1.])
        observed = _with_slope(lambda h: _edit(h, edit), offsets)[1]
        jump = jnp.maximum(jump, _relative(observed, tangent[:, None]))
        # Even very narrow supports get the same sampling density.
        rows.append(b02_tone.remap(_grid(nodes), prepared[:4], 12, inverse=True))
    samples = jnp.concatenate(rows)
    mapped, slope = _with_slope(curve, samples)
    errors = jnp.abs(curve(mapped, inverse=True) - samples) / (1. + jnp.abs(samples))
    return endpoints, jump, jnp.min(slope), errors if per_sample else jnp.max(errors)
