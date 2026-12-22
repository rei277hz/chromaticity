"""Fit-only radial contrast families at the accepted 65 J_A shoulder and Strength to 8."""

import jax
import jax.numpy as jnp

from . import alt_compression as compression, alt_saturation as saturation
from . import control_appearance as prior, control_density as density, full, stages


OPTIONS = {
    "sat-log": ("contrast", "Log saturation",
                "Multiply radius C by a raised to tanh(log(C/P)/3), with contrast a and pivot radius P.", 8),
    "sat-compressed": ("contrast", "Compressed saturation",
                       "Apply a fractional linear contrast on both sides of the pivot in compressed saturation.", 3),
    "sat-rational": ("contrast", "Rational quadratic",
                     "Reflect the unit rational quadratic in log saturation with pivot tangent a.", 2),
    "sat-smooth": ("contrast", "Smooth rational",
                   "Map C to C(P + a C)/(a P + C) with pivot radius P and contrast a.", 0),
    "sat-muted-vivid": ("contrast", "Muted and vivid",
                        "Map C to C(LP + HC)/(P + C) with gains L and H and a fixed 0.5 pivot.", 0),
    "sat-unified": ("contrast", "Unified pivot and knee",
                    "On each constant slope axis, join fractional linear contrast to a shoulder with the same tangent.", -1),
    "sat-split": ("contrast", "Independent endpoint slopes",
                  "Use rational quadratics with endpoint slopes 1/a and b and a geometric tangent √(ab) at the pivot.", 3),
    "sat-shared": ("contrast", "Pivot follows Knee",
                   "Use Knee for both locations while keeping two independent gain curves.", 0),
    **saturation.OPTIONS,
    **compression.OPTIONS,
    "compression-first": ("sequence", "Compression first",
                          "Compress before applying the radial adjustment, within Appearance.", 0),
}
DIAGNOSTIC = ("sat-split",)
A, P, Q, K, S = prior.APPEARANCE_INDICES
HIGH = full.BLACK_INDEX
_BASE = prior.Design("extended-strength", "stronger")
_SMOOTH = prior.Design("smooth")
_MIX = prior.Design("muted-vivid")


def compatible(options):
    if "sat-unified" in options or "sat-split" in options:
        return len(options) == 1
    if "compression-first" in options and set(options).intersection(("sat-none", "comp-off")):
        return False
    return not ("sat-shared" in options and any(
        k.startswith("comp-knee-") or k in ("comp-off", "comp-strength-only") for k in options))


def configure(options, names, reset, active):
    saturation.configure(options, names, reset, active)
    compression.configure(options, names, reset, active)
    if "sat-muted-vivid" in options:
        names[A], names[P] = "muted_stops", "vivid_stops"
        reset[A] = reset[P] = 0.
    elif "sat-unified" in options or "sat-shared" in options:
        active[P] = False
        names[K] = "saturation_pivot_and_knee"
    elif "sat-split" in options:
        names[A], names[HIGH] = "inverse_neutral_slope", "high_chroma_slope"
        active[HIGH] = True
        reset[HIGH] = 1.


def start(options, z, origin):
    saturation.start(options, z, origin)
    compression.start(options, z, origin)
    if "sat-muted-vivid" in options:
        # Map both sides of the contrast draw around the neutral gain.
        center = _BASE.origin[A]
        delta = z[A] - center
        z[A] = .5 + .5 * delta / (center if delta < 0. else 1. - center)
    elif "sat-unified" in options or "sat-shared" in options:
        z[P] = _BASE.origin[P]
    elif "sat-split" in options:
        z[HIGH] = z[A]


def decode(options, z, theta):
    theta = saturation.decode(options, z, theta)
    theta = compression.decode(options, z, theta)
    if "sat-muted-vivid" in options:
        theta = theta.at[A:P + 1].set(4. * z[A:P + 1] - 2.)
    elif "sat-split" in options:
        theta = theta.at[HIGH].set(.1 + 3.9 * z[HIGH])
    return theta


def _log_gain(c, p, a, inverse):
    # The derivative in log radius is at least 1 + log(.1)/3 > 0.
    # Solve in log gain, keeping both bounds independent of input scale.
    log_r = jnp.log(stages._denominator(c)) - jnp.log(stages._denominator(p))
    k = jnp.log(a)
    if inverse:
        def update(_, bounds):
            low, high = bounds
            t = .5 * (low + high)
            smaller = t + k * jnp.tanh((log_r + t) / 3.) < 0.
            return jnp.where(smaller, t, low), jnp.where(smaller, high, t)
        bound = jnp.broadcast_to(jnp.abs(k), c.shape)
        l, h = jax.lax.fori_loop(0, 56, update, (-bound, bound))
        log_gain = (l + h) * .5
    else:
        log_gain = k * jnp.tanh(log_r / 3.)
    endpoint = -k if inverse else k
    return jnp.exp(jnp.where(p == 0., endpoint, jnp.where(c == 0., -endpoint, log_gain)))


def _compressed_gain(c, j, a, pivot):
    # Each half maps normalized distance t from its outer endpoint to
    # t / (a + (1-a)t). Both derivatives equal a at the pivot.
    h = stages.chroma_slope.SATURATION_AXIS_SCALE * j
    s = c / jnp.sqrt(stages._denominator(c*c + h*h))
    lower = s < pivot
    t = jnp.where(lower, s / pivot, (1. - s) / (1. - pivot))
    denom = a * (1. - t) + t
    y = jnp.where(lower, s / denom, 1. - (1. - s) / denom)
    # Cancel the vanishing factors before decoding at 0 and 1, including
    # the exact J_A = 0 plane where the outer gain approaches sqrt(a).
    factor = jnp.where(lower, 1. / denom, y / stages._denominator(s))
    tail = jnp.where(lower, (1. - s) / stages._denominator(1. - y), denom)
    return factor * jnp.sqrt(tail * (1. + s) / (1. + y))


def _quadratic_gain(c, p, low, high, inverse):
    # Use t = C/P below the pivot and t = P/C above it. A reciprocal
    # reflection makes the tangent continuous across the pivot.
    lower = c < p
    t = jnp.where(lower, c, p) / stages._denominator(jnp.where(lower, p, c))
    b = 1. / jnp.where(lower, low, high)
    d = jnp.sqrt(low * high) + b - 2.
    if inverse:
        # Invert y = (t² + b t(1−t)) / (1 + d t(1−t)) by the
        # conjugate quadratic root, cancelling the output y at zero.
        k = b - d * t
        ratio = 2. / (k + jnp.sqrt(k*k - 4. * (k - 1.) * t))
    else:
        ratio = (t + b * (1. - t)) / (1. + d * t * (1. - t))
    return jnp.where(lower, ratio, 1. / ratio)


def _unified(points, theta, inverse):
    """One radial law along F(j) − slope*C, using the invariant knee intersection."""
    ja, ab = points[..., 0], points[..., 1:]
    height, c = jnp.abs(ja), stages._chroma(ab)
    level = jnp.where(height > 0., height, 65.)
    a, q, slope = theta[A], theta[Q] / 100., theta[S]
    knee = stages._decode_saturation(theta[K])
    axis = stages._slope_axis(level, 65., 1.)
    join = stages._slope_root(axis - slope * c, 65., 1., slope * knee)
    p = jnp.where(height > 0., knee * join, 0.)
    lower = c < p
    t = jnp.where(lower, c, 0.) / stages._denominator(p)
    b = 1. / a if inverse else a
    bottom = 1. / (b * (1. - t) + t)
    excess = jnp.where(lower, 0., c - p)
    if inverse:
        divisor = a - q * excess
        top = 1. / jnp.where(divisor > 0., divisor, jnp.nan)
    else:
        top = a / (1. + q * excess)
    # On this axis the two pieces have derivative a at C = p.
    gain = jnp.where(lower, bottom, top + (1. - top) * p / stages._denominator(c))
    shift = slope * jnp.where(lower, c * (bottom - 1.), excess * (top - 1.))
    mapped = stages._slope_root(axis + shift, 65., 1.)
    mapped += jax.lax.stop_gradient(jnp.where(shift == 0., level - mapped, 0.))
    return jnp.concatenate(((jnp.sign(ja) * mapped)[..., None], ab * gain[..., None]), axis=-1)


def radial(options, theta, points, *, inverse=False):
    """Radial law before the separate shoulder. Unified has a single joint law."""
    if any(k in saturation.OPTIONS for k in options):
        return saturation.radial(options, theta, points, inverse=inverse)
    if "sat-shared" in options:
        return prior.radial(points, theta, prior.Design("shared"), inverse=inverse)
    if (not any(k.startswith("sat-") for k in options)
            or "sat-smooth" in options or "sat-muted-vivid" in options):
        design = _SMOOTH if "sat-smooth" in options else _MIX if "sat-muted-vivid" in options else _BASE
        return prior.radial(points, theta, design, inverse=inverse)
    if "sat-unified" in options:
        return _unified(points, theta, inverse)
    j, ab = jnp.abs(points[..., 0]), points[..., 1:]
    c = stages._chroma(ab)
    a, pivot = theta[A], theta[P]
    p = j * stages._decode_saturation(pivot)
    if "sat-log" in options:
        gain = _log_gain(c, p, a, inverse)
    elif "sat-compressed" in options:
        gain = _compressed_gain(c, j, 1. / a if inverse else a, pivot)
    else:
        gain = _quadratic_gain(c, p, a, theta[HIGH] if "sat-split" in options else a, inverse)
    return jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1)


def apply(options, theta, points, *, inverse=False):
    if not options:
        return prior.appearance(points, theta, _BASE, inverse=inverse)
    if "sat-unified" in options:
        return _unified(points, theta, inverse)

    def shoulder(rows):
        if any(k in compression.OPTIONS for k in options):
            return compression.apply(options, theta, rows, inverse=inverse)
        return stages._shoulder(rows[..., 0], rows[..., 1:], theta[density.SHOULDER], shadow=65., inverse=inverse)

    if inverse != ("compression-first" in options):
        return radial(options, theta, shoulder(points), inverse=inverse)
    return shoulder(radial(options, theta, points, inverse=inverse))
