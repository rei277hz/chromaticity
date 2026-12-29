"""T17 Output. Fixed half-power compression along a shared density ray."""
import jax
import jax.numpy as jnp

from . import b16_capacity, b22_spec, stages


def _position(hue, jb, cb, density, p, chroma, out, gamut, capacity):
    """Invert C'/(C'+Cb) on the half-ray containing the compressed color.

    Neutral, the boundary and the original color are known exactly. Use a
    fixed number of samples between these anchors. Only the selected cell
    needs derivatives, so the fitter never tapes an entire sample grid.
    """
    safe = stages._denominator
    target = out / safe(out + cb)
    start = jnp.where(out > cb, .5, 0.)
    end = jnp.where(out > cb, p, jnp.minimum(.5, p))
    n = b22_spec.RAY_STEPS
    width = (end - start) / n

    def sample(t):
        height = jb * jnp.exp2(4. * density * (t - .5))
        a = t * capacity(hue, height, gamut, xp=jnp)
        return a / safe(a + (1. - t) * cb)

    def locate(first, stride, cells):
        def count(i, index):
            node = start + width * (first + stride * i)
            return index + (sample(node) < target).astype(jnp.int32)

        return jax.lax.fori_loop(1, cells, count, jnp.zeros_like(p, dtype=jnp.int32))

    # Sample the same fixed grid in groups of eight. Only the enclosing
    # group needs its seven interior samples.
    first = 8 * locate(0, 8, n // 8)
    index = first + locate(first, 1, 8)
    lo = start + index * width
    hi = lo + width
    last = jnp.where(end == p, chroma / safe(chroma + cb), .5)
    left = jnp.where(index == 0, start, sample(lo))
    right = jnp.where(index == n - 1, last, sample(hi))
    t = lo + width * (target - left) / safe(right - left)
    # Correct roundoff at the endpoints without halving the one-sided
    # Strength derivative at zero. The zero-width case is achromatic.
    return t + jax.lax.stop_gradient(jnp.clip(t, start, end) - t)


def _shoulder(excess, width):
    """Retain width * x/(1+sqrt(x))², where x = excess/width."""
    # Use the reciprocal above capacity, keeping the ratio in [0, 1].
    small = jnp.minimum(excess, width)
    ratio = small / stages._denominator(jnp.maximum(excess, width))
    # Avoid differentiating sqrt(0) at the knee or on a zero-capacity ray.
    root = jnp.where(ratio > 0., jnp.sqrt(stages._denominator(ratio)), 0.)
    return small / (1. + root)**2


def ray(hue, height, c, knee, density, strength, gamut, capacity):
    """Shared half-power shoulder and Density ray in either J_A or HK coordinates."""
    b = capacity(hue, height, gamut, xp=jnp)
    p = c / stages._denominator(c + b)
    jb = height * jnp.exp2(4. * density * (.5 - p))
    cb = capacity(hue, jb, gamut, xp=jnp)
    start = knee * cb
    retained = _shoulder(jnp.maximum(c - start, 0.), (1. - knee) * cb)
    target = jnp.minimum(start + retained, cb)
    out = (1. - strength) * c + strength * target
    t = _position(hue, jb, cb, density, p, c, out, gamut, capacity)
    return b, start, out, jnp.exp2(4. * density * (t - p))


def compress(points, knee, density, strength, gamut="ap1"):
    """Compress signed open-chart (J_A, a, b) triples in physical slider units."""
    points = jnp.asarray(points, dtype=jnp.float64)
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    b, start, out, scale = ray(hue, jnp.abs(ja), c, knee, density, strength, gamut, b16_capacity.capacity)
    light = ja * scale
    gain = jnp.where(b > 0., out / stages._denominator(c), 1. - strength)
    result = jnp.concatenate((light[..., None], ab * gain[..., None]), axis=-1)
    # Exact identity also at a disabled shoulder, retaining the reset gradient.
    result += jax.lax.stop_gradient(jnp.where((out == c)[..., None], points - result, 0.))
    return jnp.where((c > start)[..., None], result, points)
