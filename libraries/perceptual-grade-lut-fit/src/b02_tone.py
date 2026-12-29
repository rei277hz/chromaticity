"""Exact-anchor B02 Tone candidates, with independent control of local slopes."""
import jax
import jax.numpy as jnp

from . import alt_tone, alt_tone_checks, control_toning, control_warp_tone as warp, f9_model, stages, tone


def _bend_knots(edge, fractions):
    return jnp.stack((edge[0], edge[1], edge[1] + fractions[0] * (edge[2] - edge[1]),
                      edge[2], edge[3], edge[3] + fractions[1] * (edge[4] - edge[3]), edge[4]))


def rational(family):
    return family <= 4 or family in (9, 10, 11, 12)


def prepare(theta, target, family, *, geometric_white=False):
    """Prepare one set of coefficients for all pixels of a grade. Family is static."""
    if family not in range(1, 15):
        raise ValueError("Unknown Tone family")
    target = jnp.asarray(target)
    if family == 1:
        return f9_model._spline(theta, target, 1.)
    source = alt_tone.landmarks_j(("tone-gap-01",), theta)[1]
    if family == 8:
        source = _bend_knots(source, (.5, .5))
        target = _bend_knots(target, 1. / (1. + jnp.exp2(-jnp.array([theta[alt_tone.FIT], theta[-3]]))))
    rates = jnp.diff(target) / jnp.diff(source)
    if family in (9, 10, 11, 12, 13):
        # PCHIP interior derivatives, retaining the linear tails and the
        # positive rational interpolant even after local slope edits.
        widths = jnp.diff(source)
        a, b = widths[:-1], widths[1:]
        inner = 3. * (a + b) / ((a + 2. * b) / rates[:-1] + (2. * a + b) / rates[1:])
        if family == 11:
            inner = .5 * (inner + warp._harmonic(rates[:-1], rates[1:]))
        if family == 12 or geometric_white:
            inner = inner.at[2].set(jnp.sqrt(rates[2] * rates[3]))
    else:
        inner = warp._harmonic(rates[:-1], rates[1:])
    inner = inner.at[0].multiply(jnp.exp2(theta[alt_tone.SHADOW]))
    if family not in (2, 8):
        inner = inner.at[1].multiply(jnp.exp2(theta[alt_tone.FIT]))
    if family in (4, 6, 10):
        inner = inner.at[2].multiply(jnp.exp2(theta[-3]))
    slopes = jnp.r_[rates[0], inner, rates[-1]]
    base = source, target, rates, slopes
    if rational(family):
        return base
    left, right = slopes[:-1], slopes[1:]
    a = .5 * rates / (rates + left)
    b = .5 * rates / (rates + right)
    if family == 7:
        # Each inner handle consumes less than half of both the run and rise.
        return *base, a, b, a * left / rates, b * right / rates
    # Blend from the endpoint slopes to a positive constant over disjoint
    # supports. Each cubic transition contributes half its width to the area.
    c = (rates - .5 * (a * left + b * right)) / (1. - .5 * (a + b))
    return *base, a, b, c


def landmarks(prepared, family):
    """Actual source, destination and slope at the five nominal knots."""
    source, target, _, slopes = prepared[:4]
    if family == 8:
        index = jnp.array([0, 1, 3, 4, 6])
        return source[index], target[index], slopes[index]
    return source, target, slopes


def _primitive(t):
    """Integral of 1 − smoothstep from 0 to t for nonnegative t."""
    t = jnp.minimum(t, 1.)
    return t + t**3 * (.5 * t - 1.)


def _integrated(t, a, b, c, left, right):
    return (c * t + (left - c) * a * _primitive(t / a)
            + (right - c) * b * (.5 - _primitive((1. - t) / b)))


def _bezier(t, a, b):
    """Bernstein polynomial with controls [0, a, 1−b, 1]."""
    return t * (t * (3. - 2. * t) + 3. * (1. - t) * (a * (1. - t) - b * t))


def _speed(t, a, b):
    return 3. * (a * (1. - t)**2 + 2. * (1. - a - b) * t * (1. - t) + b * t**2)


@jax.custom_jvp
def _parameter(x, a, b):
    # At ±3 stops each tangent is <16 times either neighboring secant.
    # Thus a,b >= 1/34 and a,b < 1/2 for the horizontal polynomial.
    def step(_, t):
        return jnp.clip(t + (x - _bezier(t, a, b)) / _speed(t, a, b), 0., 1.)
    return jax.lax.fori_loop(0, 8, step, x)


@_parameter.defjvp
def _parameter_jvp(primals, tangents):
    """Differentiate the root implicitly, including right and left endpoint limits."""
    x, a, b = primals
    dx, da, db = tangents
    t = _parameter(x, a, b)
    dt = (dx - 3. * t * (1. - t) * ((1. - t) * da - t * db)) / _speed(t, a, b)
    return t, dt


def _bisect(value, fn):
    # Inversion is only needed for replay. The vertical Bezier polynomial
    # can have much shorter handles than the horizontal one used in fitting.
    def halve(_, bounds):
        lo, hi = bounds
        mid = .5 * (lo + hi)
        lower = fn(mid) < value
        return jnp.where(lower, mid, lo), jnp.where(lower, hi, mid)
    limits = jnp.zeros_like(value), jnp.ones_like(value)
    result = .5 * sum(jax.lax.fori_loop(0, 60, halve, limits))
    return jnp.where(value == 0., 0., result)


def remap(h, prepared, family, *, inverse=False):
    """Remap nonnegative H–K magnitude, continuing on the terminal tangent."""
    source, target, rates, slopes = prepared[:4]
    if rational(family):
        if inverse:
            x = alt_tone_checks._undo_rational(h, source, target, slopes)
            return jnp.where(h >= target[-1], source[-1] + (h - target[-1]) / slopes[-1], x)
        return f9_model._evaluate(h, source, target, rates, slopes)

    x, y = (target, source) if inverse else (source, target)
    i = jnp.searchsorted(x[1:-1], h, side="right", method="compare_all")
    width = jnp.diff(x)[i]
    height = jnp.diff(y)[i]
    t = (jnp.where(h >= x[-1], x[-1], h) - x[i]) / width
    a, b = prepared[4][i], prepared[5][i]
    if family == 7:
        u, v = prepared[6][i], prepared[7][i]
        if inverse:
            parameter = _bisect(t, lambda s: _bezier(s, u, v))
            offset = height * _bezier(parameter, a, b)
        else:
            offset = height * _bezier(_parameter(t, a, b), u, v)
    else:
        c, left, right = prepared[6][i], slopes[i], slopes[i + 1]
        if inverse:
            offset = height * _bisect(t * rates[i], lambda s: _integrated(s, a, b, c, left, right))
        else:
            offset = width * _integrated(t, a, b, c, left, right)
    tail = 1. / rates[-1] if inverse else rates[-1]
    return jnp.where(h >= x[-1], y[-1] + (h - x[-1]) * tail, y[i] + offset)


def apply(theta, points, prepared, family, *, inverse=False):
    """Change brightness along the original signed ray, leaving saturation intact."""
    h = control_toning.brightness(points)
    result = remap(h, prepared, family, inverse=inverse)
    gain = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(points[..., 1:]),
                         stages._denominator(result), h == 0.)
    return points * gain[..., None]
