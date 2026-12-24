"""Fit-only soft and interpolating H–K Tone mappings for the settled lower anchors."""
import jax
import jax.numpy as jnp
import numpy as np

from . import control_landmarks as landmarks, control_slope as slope, control_toning as toning
from . import control_warp_tone as warp, tone


FIT = landmarks.FIT
SHADOW = landmarks.SHADOW
EXTRA = -3
FIXED = slope.BASELINE.landmarks
OPTIONS = {
    "tone-kernel-algebraic": ("kernel", "Algebraic windows", "Integrate (1 + x/√(x² + 4))/2.", -2),
    "tone-kernel-compact": ("kernel", "Compact windows", "Integrate cubic smoothstep across [−3, 3].", -3),
    "tone-kernel-rq": ("kernel", "Rational quadratic", "Exact knots with harmonic-mean derivatives.", -5),
    "tone-kernel-rq-pchip": ("kernel", "Rational quadratic with PCHIP slopes", "Use interval-weighted harmonic means.", -5),
    "tone-kernel-pchip": ("kernel", "Monotone cubic", "Exact Hermite with interval-weighted harmonic means.", -4),
    "tone-kernel-cubic-harmonic": ("kernel", "Cubic with harmonic slopes", "Exact Hermite with harmonic means.", -4),
    "tone-kernel-direct": ("kernel", "Integrated Shadow Contrast", "Scale the first rational spline tangent directly.", -7),
    "tone-kernel-tangent": ("kernel", "Adjustable tangents", "Scale interior rational tangents by 2^(k × relative rate difference²).", -6),
    "tone-width-local": ("width", "Interval widths", "Use 4 times the interval width as the smoothing scale.", 0),
    "tone-width-neighbors": ("width", "Neighboring widths", "Use 4 times the mean width with immediate neighbors.", 0),
    "tone-floor-half": ("floor", "Half slope floor", "Reduce the minimum secant by up to half.", 0),
    "tone-floor-zero": ("floor", "Near-zero floor", "Reduce the floor to 10⁻⁵ of the minimum secant.", 0),
    "tone-floor-free": ("floor", "Adjustable floor", "Fit the minimum secant fraction per grade.", 0),
    "tone-tail-terminal": ("tail", "Terminal tangent", "Continue the tangent at the source peak.", 0),
    "tone-tail-secant": ("tail", "Final secant", "Blend the terminal tangent toward the last secant above peak.", 1),
    "tone-tail-unit": ("tail", "Unit highlight slope", "Blend the terminal tangent toward slope one above peak.", 1),
    "tone-peak-600": ("peak", "600-nit peak", "Use the neutral brightness of 600 nits.", 0),
    "tone-peak-1500": ("peak", "1,500-nit peak", "Use the neutral brightness of 1,500 nits.", 0),
    "tone-peak-2000": ("peak", "2,000-nit peak", "Use the neutral brightness of 2,000 nits.", 0),
    "tone-peak-shared": ("peak", "Shared peak", "Fit one 500–2,500 nit peak across all grades.", 0),
    "tone-gap-01": ("gap", "0.1 J_A spacing", "Enforce the shadow to midtone source gap during decode.", 0),
    "tone-gap-1": ("gap", "1 J_A spacing", "Reserve 1 J_A between the shadow and midtone sources.", 0),
    "tone-gap-5": ("gap", "5 J_A spacing", "Reserve 5 J_A between the shadow and midtone sources.", 0),
}
DIAGNOSTIC = ("tone-floor-free",)
EXACT = frozenset(("tone-kernel-rq", "tone-kernel-rq-pchip", "tone-kernel-pchip",
                   "tone-kernel-cubic-harmonic", "tone-kernel-direct", "tone-kernel-tangent"))
CUBIC = frozenset(("tone-kernel-pchip", "tone-kernel-cubic-harmonic"))


def compatible(options):
    if EXACT.intersection(options) and any(key.startswith(("tone-width-", "tone-floor-")) or
                                           key in ("tone-tail-terminal", "tone-tail-secant") for key in options):
        return False
    return not ("tone-floor-free" in options and any(key.startswith("tone-peak-") for key in options))


def _gap(options):
    return next((v for k, v in (("01", .1), ("1", 1.), ("5", 5.)) if "tone-gap-" + k in options), None)


def _peak(options):
    return next((v for v in (600, 1500, 2000) if "tone-peak-" + str(v) in options), 1000.)


def configure(options, names, reset, active):
    if "tone-floor-free" in options:
        names[EXTRA], active[EXTRA], reset[EXTRA] = "tone_minimum_slope_fraction", True, 1.
    elif any(k.startswith("tone-peak-") for k in options):
        names[EXTRA] = "tone_peak_nits"
        reset[EXTRA] = reset[11] = _peak(options)
    if "tone-kernel-tangent" in options:
        names[FIT], reset[FIT] = "tone_tangent_stops", 0.
    elif EXACT.intersection(options):
        active[FIT] = False


def start(options, z, origin, *, shared_peak=1000.):
    if "tone-floor-free" in options:
        z[EXTRA] = 1. if origin else .5
    if "tone-kernel-tangent" in options:
        z[FIT] = .5 if origin else np.clip(1.5 * z[FIT], 0., 1.)
    if origin and any(k.startswith("tone-peak-") for k in options):
        peak = shared_peak if "tone-peak-shared" in options else _peak(options)
        z[11] = np.log(peak / tone.LOWER[2]) / np.log(tone.UPPER[2] / tone.LOWER[2])
    gap = _gap(options)
    if gap is not None:
        # Keep the original physical starts wherever the new domain permits it.
        low, high = tone.LOWER, tone.UPPER
        shadow = low[0] * (high[0] / low[0])**z[9]
        old = max(low[1], np.nextafter(shadow, np.inf))
        mid = old * (high[1] / old)**z[10]
        floor = max(low[1], toning.nits(landmarks.neutral(shadow) + gap))
        z[10] = np.clip(np.log(mid / floor) / np.log(high[1] / floor), 0., 1.)


def decode(options, z, theta):
    gap = _gap(options)
    if gap is not None:
        floor = jnp.maximum(tone.LOWER[1], tone._nits_from_j(tone._neutral_j(theta[9]) + gap / 100.))
        mid = floor * jnp.exp(z[10] * jnp.log(tone.UPPER[1] / floor))
        theta = theta.at[10].set(mid)
    if "tone-floor-free" in options:
        theta = theta.at[EXTRA].set(z[EXTRA])
    elif _peak(options) != 1000.:
        theta = theta.at[EXTRA].set(_peak(options))
    if "tone-kernel-tangent" in options:
        theta = theta.at[FIT].set(4. * z[FIT] - 2.)
    return theta


def landmarks_j(options, theta):
    raw = jnp.r_[0., 100. * tone._neutral_j(jnp.stack(tone.input_nits(theta[9:12])))]
    # Same internal guard as the original soft map. The three gap variants
    # move the restriction into the decoder, with a feasible endpoint tangent.
    source = raw if _gap(options) is not None else raw.at[2].set(jnp.maximum(raw[2], raw[1] + .1))
    target = jnp.asarray(FIXED.knots[0])
    if any(k.startswith("tone-peak-") for k in options):
        target = target.at[-1].set(100. * tone._neutral_j(theta[EXTRA]))
    return raw, source, target


def _window(options, left, right):
    # Both replacement sigmoids have the logistic central slope of 1/4.
    if "tone-kernel-algebraic" in options:
        a, b = jnp.sqrt(4. + left**2), jnp.sqrt(4. + right**2)
        return .5 * (left - right) * (1. + (left + right) / (a + b))
    if "tone-kernel-compact" in options:
        def primitive(z):
            v = jnp.clip((z + 3.) / 6., 0., 1.)
            return jnp.where(z >= 3., z, 6. * v**3 * (1. - .5 * v))
        return primitive(left) - primitive(right)
    return jax.nn.softplus(left) - jax.nn.softplus(right)


def _soft(options, theta, source, target, h):
    lengths = jnp.diff(source)
    widths = source[-1]
    if "tone-width-local" in options:
        widths = 4. * lengths
    elif "tone-width-neighbors" in options:
        widths = 4. * jnp.stack((lengths[:2].mean(), lengths[:3].mean(), lengths[1:].mean(), lengths[2:].mean()))
    w = .05 * jnp.exp2(-theta[FIT]) * widths
    rates = jnp.diff(target) / lengths
    floor = jnp.min(rates)
    if any(k.startswith("tone-floor-") for k in options):
        fraction = theta[EXTRA] if "tone-floor-free" in options else .5 if "tone-floor-half" in options else 0.
        # Avoid injecting curvature into a straight line at reset. When
        # max/min >= 2 the whole selected reduction applies.
        reduction = jnp.minimum(floor, jnp.max(rates) - floor)
        floor -= (1. - jnp.maximum(fraction, 1.e-5)) * reduction
    residual = jnp.maximum(0., jnp.diff(target) - floor * lengths)

    def windows(height):
        x = height[..., None]
        if "tone-kernel-algebraic" not in options:
            x = jnp.minimum(x, source[1:] + 48. * w)
        return _window(options, (x - source[:-1]) / w, (x - source[1:]) / w)

    zero = windows(source[0])
    fractions = (windows(h) - zero) / (windows(source[-1]) - zero)
    return floor * h + fractions @ residual


def _exact(options, theta, source, target, h):
    widths, heights = jnp.diff(source), jnp.diff(target)
    rates = heights / widths
    a, b = rates[:-1], rates[1:]
    if "tone-kernel-rq-pchip" in options or "tone-kernel-pchip" in options:
        u, v = 2. * widths[1:] + widths[:-1], 2. * widths[:-1] + widths[1:]
        slopes = (u + v) / (u / a + v / b)
    else:
        slopes = warp._harmonic(a, b)
    if "tone-kernel-tangent" in options:
        slopes *= jnp.exp2(theta[FIT] * ((a - b) / (a + b))**2)
    if "tone-kernel-direct" in options or "tone-kernel-tangent" in options:
        slopes = slopes.at[0].multiply(jnp.exp2(theta[SHADOW]))
    slopes = jnp.r_[rates[0], slopes, rates[-1]]
    i = jnp.searchsorted(source[1:-1], h, side="right", method="compare_all")
    t = (jnp.where(h > source[-1], source[-1], h) - source[i]) / widths[i]
    if CUBIC.intersection(options):
        # Interior slopes are positive and below three times each adjacent
        # secant. The end slopes equal the adjacent secants.
        cross = t * (1. - t)
        value = t + cross * ((1. - t) * (slopes[i] / rates[i] - 1.) + t * (1. - slopes[i + 1] / rates[i]))
    else:
        value = warp._rational(t, rates[i], slopes[i], slopes[i + 1])
    return jnp.where(h > source[-1], target[-1] + rates[-1] * (h - source[-1]), target[i] + heights[i] * value)


def curve(options, theta, h):
    if not options:
        return landmarks.curve(h, theta, FIXED)
    _, source, target = landmarks_j(options, theta)
    exact = bool(EXACT.intersection(options))

    def mapping(x):
        y = (_exact if exact else _soft)(options, theta, source, target, x)
        if "tone-kernel-direct" in options or "tone-kernel-tangent" in options:
            return y
        return landmarks.reshape(y, theta, FIXED, target)

    y = mapping(h)
    if not any(k.startswith("tone-tail-") for k in options):
        return y
    # Match the peak tangent before transitioning toward the requested slope.
    peak = source[-1]
    terminal = jax.jvp(mapping, (peak,), (jnp.ones_like(peak),))[1]
    distance = jnp.maximum(h - peak, 0.)
    if "tone-tail-terminal" in options:
        gain = terminal
    else:
        rate = 1. if "tone-tail-unit" in options else (target[-1] - target[-2]) / (peak - source[-2])
        gain = rate + (terminal - rate) * peak / (peak + distance)
    return jnp.where(h > peak, target[-1] + distance * gain, y)


def apply(options, theta, points):
    return toning.map_brightness(points, lambda h: curve(options, theta, h))
