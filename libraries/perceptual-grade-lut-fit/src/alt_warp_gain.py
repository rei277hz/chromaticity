"""Additional periodic Exposure and Density interpolation laws for the fit-only Warp."""
from itertools import chain

import jax.numpy as jnp

from . import alt_warp as prior


OPTIONS = {
    "exposure-rational": ("exposure-kernel", "Rational Exposure",
                          "Interpolate stops with t² / (t² + (1 − t)²).", 2),
    "exposure-smoother": ("exposure-kernel", "Quintic Exposure",
                          "Interpolate stops with a quintic smoothstep, flat through second order at each primary.", 2),
    "exposure-cosine": ("exposure-kernel", "Cosine Exposure",
                        "Interpolate stops with (1 − cos(πt)) / 2.", 2),
    "exposure-factor-linear": ("exposure-kernel", "Linear exposure factor",
                               "Linearly interpolate 2^EV and return to stops before Neutral Protection.", 2),
    "exposure-factor-smooth": ("exposure-kernel", "Smooth exposure factor",
                               "Interpolate 2^EV by smoothstep before Neutral Protection.", 3),
    "exposure-factor-cubic": ("exposure-kernel", "Cubic exposure factor",
                              "Interpolate 2^EV by periodic monotone Hermite before Neutral Protection.", 4),
    "density-log-linear": ("density-base", "Linear log gain",
                           "Linearly interpolate log₂ gain, then add the midpoint trim.", -1),
    "density-log-cubic": ("density-base", "Cubic log gain",
                          "Periodic monotone Hermite interpolation in log₂ gain.", 2),
    "density-log-rational": ("density-base", "Rational log gain",
                             "Interpolate log₂ gain with t² / (t² + (1 − t)²).", 1),
    "density-harmonic": ("density-base", "Harmonic gain",
                         "Linearly interpolate reciprocal gains and invert.", -2),
    "density-harmonic-smooth": ("density-base", "Smooth harmonic gain",
                                "Interpolate reciprocal gains by smoothstep and invert.", -1),
    "bell-triangle": ("density-bell", "Triangular midpoint",
                      "Raise the midpoint weight linearly on each half-sector.", -1),
    "bell-cosine": ("density-bell", "Cosine midpoint",
                    "Use (1 − cos(2πt)) / 2 as midpoint weight.", 1),
    "bell-smooth": ("density-bell", "Smooth midpoint",
                    "Apply smoothstep to the triangular midpoint weight.", 0),
    "bell-rational": ("density-bell", "Rational midpoint weight",
                      "Apply u² / (u² + (1 − u)²) to the triangular midpoint weight.", 1),
    "density-knots-linear": ("density-trim", "12 linear log knots",
                             "Join the six primary and six adjusted midpoint log gains by straight lines.", -2),
    "density-knots-cubic": ("density-trim", "12 cubic log knots",
                            "Periodic monotone Hermite through interleaved log gains. Plot shows an isolated +1 trim.", 1),
    "density-knots-gain": ("density-trim", "12 cubic gain knots",
                           "Periodic monotone Hermite through interleaved gains. Plot shows an isolated +1 trim.", 0),
}
INITIAL = tuple((key,) for key in OPTIONS)
DIAGNOSTIC = ()
_KNOTS = frozenset(k for k in OPTIONS if k.startswith("density-knots-"))
_FACTORS = {key: entry[0] for key, entry in chain(OPTIONS.items(), prior.OPTIONS.items())}


def compatible(options):
    factors = [_FACTORS[key] for key in options if key in _FACTORS]
    if len(set(factors)) != len(factors):
        return False
    return not (_KNOTS.intersection(options) and {"density-base", "density-bell"}.intersection(factors))


def _rational(t):
    return t**2 / (t**2 + (1. - t)**2)


def _cosine(t):
    return .5 * (1. - jnp.cos(jnp.pi * t))


def _blend(values, i, j, t):
    return values[i] + t * (values[j] - values[i])


def bell(options, t):
    """For data-dependent knot slopes, show one +1 trim with neutral neighbors."""
    u = 2. * jnp.minimum(t, 1. - t)
    if "bell-triangle" in options or "density-knots-linear" in options:
        return u
    if "bell-smooth" in options or "density-knots-cubic" in options:
        return prior._smooth(u)
    if "density-knots-gain" in options:
        return jnp.log2(1. + prior._smooth(u))
    if "bell-cosine" in options:
        return _cosine(u)
    if "bell-rational" in options:
        return _rational(u)
    return prior._bell(options, t)


def _exposure(options, anchors, i, j, t):
    stops = anchors[:, 0] * prior._multiplier(options)
    if "exposure-rational" in options:
        return _blend(stops, i, j, _rational(t))
    if "exposure-smoother" in options:
        return _blend(stops, i, j, t**3 * (10. + t * (-15. + 6. * t)))
    if "exposure-cosine" in options:
        return _blend(stops, i, j, _cosine(t))
    factors = jnp.exp2(stops)
    if "exposure-factor-cubic" in options:
        return jnp.log2(prior._periodic(factors, i, j, t))
    u = prior._smooth(t) if "exposure-factor-smooth" in options else t
    return jnp.log2(_blend(factors, i, j, u))


def _interleaved(options, anchors, logs, i, t):
    # A trim still denotes stops relative to the geometric mean of the
    # neighboring primary gains. Interpolate through all twelve knots.
    middle = .5 * (logs + jnp.roll(logs, -1)) + anchors[:, 3]
    knots = jnp.stack((logs, middle), axis=1).ravel()
    upper = t >= .5
    left = 2 * i + upper.astype(int)
    right = (left + 1) % 12
    u = jnp.where(upper, 2. * t - 1., 2. * t)
    if "density-knots-linear" in options:
        return jnp.exp2(_blend(knots, left, right, u))
    if "density-knots-gain" in options:
        return prior._periodic(jnp.exp2(knots), left, right, u)
    return jnp.exp2(prior._periodic(knots, left, right, u))


def _density(options, anchors, i, j, t):
    gains = 1. + .01 * anchors[:, 1]
    logs = jnp.log2(gains)
    if _KNOTS.intersection(options):
        return _interleaved(options, anchors, logs, i, t)
    delta = anchors[i, 3] * bell(options, t)
    if "density-harmonic" in options or "density-harmonic-smooth" in options:
        u = prior._smooth(t) if "density-harmonic-smooth" in options else t
        base = 1. / _blend(1. / gains, i, j, u)
    elif any(k in prior.OPTIONS and prior.OPTIONS[k][0] == "density-base" for k in options):
        # Keep the earlier linear-gain kernels and replace just the bell.
        base = prior._radial(options, anchors.at[:, 3].set(0.), i, j, t)
    else:
        if "density-log-cubic" in options:
            value = prior._periodic(logs, i, j, t)
        else:
            u = prior._smooth(t)
            if "density-log-rational" in options:
                u = _rational(t)
            elif "density-log-linear" in options:
                u = t
            value = _blend(logs, i, j, u)
        if "density-multiply" not in options:
            return jnp.exp2(value + delta)
        base = jnp.exp2(value)
    if "density-multiply" in options:
        factor = jnp.where(delta >= 0., 1. + delta, 1. / jnp.maximum(1. - delta, 1.))
        return base * factor
    return base * jnp.exp2(delta)


def shape(options, anchors, i, t):
    """Positive radial gain and physical EV, both before neutral protection."""
    if not OPTIONS.keys() & set(options):
        return prior.shape(options, anchors, i, t)
    anchors = jnp.asarray(anchors)
    t = jnp.asarray(t)
    j = (i + 1) % 6
    gain, stops = prior.shape(options, anchors, i, t)
    if any(k.startswith("exposure-") and k in OPTIONS for k in options):
        stops = _exposure(options, anchors, i, j, t)
    if any(k.startswith(("bell-", "density-")) and k in OPTIONS for k in options):
        gain = _density(options, anchors, i, j, t)
    return gain, stops
