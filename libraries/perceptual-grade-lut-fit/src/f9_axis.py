"""Closed-form Shadow Slope Transition alternatives for the F9 Compression stage."""
import jax
import jax.numpy as jnp

from . import alt_compression as prior, stages


_SHAPES = {"reciprocal": 1., "gentle": .5, "strong": 2.}
BRIDGES = {f"bridge{d}": float(d) for d in (2, 3, 4, 6)}
SMOOTH = {"smooth": 1., "smooth-half": .5, "smooth-two": 2.}
KINDS = (*_SHAPES, *BRIDGES, *SMOOTH)


def axis(kind, j, A):
    """F(j) on positive |J_A|. The signed zero plane is handled in compress."""
    if kind in _SHAPES:
        return stages._slope_axis(j, A, _SHAPES[kind])
    # F(j) = j − A (A/j)^p / p. All three have inverse slope 1/2 at j=A.
    if kind == "smooth-half":
        return j - 2. * A * jnp.sqrt(A / j)
    if kind == "smooth":
        return j - A**2 / j
    if kind == "smooth-two":
        return j - .5 * A**3 / j**2
    d = BRIDGES[kind]
    k = .5 * A
    # F'(j) = d (k/j)² below k. Integrate the straight line from (k,d)
    # to (A,1) with F(A)=A, then match the two segments at F(k)=(3-d)k/2.
    tail = .5 * (3. + d) * k - d * k**2 / j
    bridge = j - (d - 1.) / A * jnp.maximum(A - j, 0.)**2
    return jnp.where(j < k, tail, bridge)


@jax.custom_jvp
def _positive_cubic(b, c):
    """Unique positive solution of x³ − b x² − c = 0 for c > 0."""
    t = b / 3.
    q = t**3
    disc = c * (.25 * c + q)
    direct = disc >= 0.
    # Cardano's two cube roots have product t². Compute the larger first.
    u = (jnp.where(direct, q, 0.) + .5 * c + jnp.sqrt(jnp.maximum(disc, 0.)))**(1. / 3.)
    x = t + u + t**2 / u
    # For three real solutions the large negative b would cause cancellation.
    # Take the largest root of c z³ + b z − 1 = 0 instead, where z = 1/x.
    h = jnp.sqrt(jnp.where(direct, 1., -t / c))
    angle = jnp.arccos(jnp.minimum(1., .5 / (c * h**3)))
    return jnp.where(direct, x, .5 / (h * jnp.cos(angle / 3.)))


@_positive_cubic.defjvp
def _positive_cubic_jvp(primals, tangents):
    # At zero discriminant only the two negative roots coincide. Differentiate
    # the simple positive root directly to avoid singular sqrt/acos gradients.
    b, c = primals
    db, dc = tangents
    x = _positive_cubic(b, c)
    return x, (x**2 * db + dc) / (x * (3. * x - 2. * b))


def root(kind, p, A, rate=0.):
    """Solve F(j) − rate*j = p. The Knee and Slope bounds give |rate| ≤ 0.9."""
    if kind in _SHAPES:
        free = isinstance(rate, (int, float)) and rate == 0.
        return stages._slope_root(p, A, _SHAPES[kind], None if free else rate)
    g = 1. - rate
    if kind == "smooth-half":
        # x = sqrt(A/j) solves x³ + p/(2A) x² − g/2 = 0.
        return A / _positive_cubic(-.5 * p / A, .5 * g)**2
    if kind == "smooth-two":
        # x = j/A solves x³ − p/(gA) x² − 1/(2g) = 0.
        return A * _positive_cubic(p / (g * A), .5 / g)
    if kind == "smooth":
        radical = jnp.sqrt(p**2 + 4. * g * A**2)
        return jnp.where(p >= 0., (p + radical) / (2. * g),
                         2. * A**2 / (radical - jnp.minimum(p, 0.)))
    d = BRIDGES[kind]
    k = .5 * A
    split = (.5 * (3. - d) - rate) * k
    low = p < split
    # The reciprocal segment obeys rate*j² − b*j + d*k² = 0.
    # Evaluate dormant roots at their own joins to keep gradients finite.
    b = .5 * (3. + d) * k - jnp.where(low, p, split)
    c = d * k**2
    if isinstance(rate, (int, float)) and rate == 0.:
        tail = c / b
    else:
        tail = 2. * c / (b + jnp.sqrt(b**2 - 4. * rate * c))
    middle = (p >= split) & (p < g * A)
    # Solve in u = A − j to avoid subtracting two large, similar roots.
    x = jnp.where(middle, g * A - p, 0.)
    bridge = A - 2. * x / (g + jnp.sqrt(g**2 + (4. * (d - 1.) / A) * x))
    return jnp.where(low, tail, jnp.where(middle, bridge, p / g))


def compress(kind, theta, points, A, *, inverse=False):
    """Keep the comp-soft shoulder, the signed plane, and the invariant F(j) − slope*C."""
    if kind == "reciprocal":
        return prior.apply(("comp-soft",), theta, points, shadow=A, inverse=inverse)
    strength, position, slope = theta[prior.Q:prior.S + 1]
    knee = stages._decode_saturation(position)
    ja, ab = points[..., 0], points[..., 1:]
    height, c = jnp.abs(ja), stages._chroma(ab)
    active = c > knee * height
    interior = active & (height > 0.)
    level = jnp.where(interior, height, A)
    p = axis(kind, level, A)
    join = root(kind, p - slope * c, A, slope * knee)
    start = knee * jnp.where(interior, join, height)
    excess = jnp.where(active, c - start, 0.)
    ratio = prior._gain("comp-soft", excess, strength, inverse)
    shift = slope * excess * (ratio - 1.)
    mapped = root(kind, p + shift, A)
    mapped += jax.lax.stop_gradient(jnp.where(shift == 0., level - mapped, 0.))
    j = jnp.where(interior, jnp.sign(ja) * mapped, ja)
    gain = ratio + (1. - ratio) * start / stages._denominator(c)
    return jnp.concatenate((j[..., None], ab * gain[..., None]), axis=-1)
