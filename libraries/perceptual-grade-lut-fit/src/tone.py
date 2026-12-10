"""Differentiable six-control Tone at the fixed 203-nit reference and 1000-nit peak."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.appearance import Appearance, response_constants
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage, ToneStageSettings
from color_tools.perceptual_grade_reference.responses import GAMMA, HK, signed_hk
from color_tools.perceptual_grade_reference.unified_chroma import _UnifiedTone


NAMES = ("input_shadows_nits", "input_midtones_nits", "input_white_nits",
         "input_highlights_nits", "black_compression_nits", "remap_fit")
_CANONICAL = ToneStageSettings(peak_nits=1000)
DEFAULTS = np.array([*_CANONICAL.input_nits, _CANONICAL.black_compression_nits, _CANONICAL.fit])
LOWER = np.array([.01, .1, 10., 100., 0., -2.])
UPPER = np.array([50., 250., 1000., 10000., 10., 2.])
_REFERENCE = _CANONICAL.reference_nits
_FL, _ = response_constants(_REFERENCE)
_WHITE_RESPONSE = _FL**.42 / (27.13 + _FL**.42)
_TARGET = ToneStage(_CANONICAL).target


def _neutral_j(nits):
    """Neutral J_A/100. Native nits have a singular right derivative at zero."""
    positive = nits > 0.
    p = (_FL / _REFERENCE * jnp.where(positive, nits, 1.)) ** .42
    return jnp.where(positive, ((p / (27.13 + p)) / _WHITE_RESPONSE)**GAMMA, 0.)


_BLACK_MAX = ((_FL * UPPER[4] / _REFERENCE)**.42 /
              (27.13 + (_FL * UPPER[4] / _REFERENCE)**.42) / _WHITE_RESPONSE)**GAMMA


def black_from_unit(z_black):
    """Native scoring uses nits; the solver directly varies the finite J threshold."""
    return z_black * _BLACK_MAX


def _nits_from_j(lightness):
    positive = lightness > 0.
    r = jnp.where(positive, lightness, 1.)**(1. / GAMMA) * _WHITE_RESPONSE
    nits = _REFERENCE / _FL * (27.13 * r / (1. - r)) ** (1. / .42)
    return jnp.where(positive, nits, 0.)


def from_unit(z):
    """Log-spaced legal input landmarks, then a linear J threshold and Fit."""
    z = jnp.asarray(z, dtype=jnp.float64)
    anchors = []
    for i in range(4):
        low = LOWER[i]
        if anchors:
            last = anchors[-1]
            # Round the lower limit one representable nit above the previous
            # landmark, retaining its derivative when it sets this limit.
            fixed = jax.lax.stop_gradient(last)
            low = jnp.maximum(low, last + (jnp.nextafter(fixed, jnp.inf) - fixed))
        high = UPPER[i]
        value = low * jnp.exp(z[i] * jnp.log(high / low))
        # At a box endpoint keep the exact bound and its feasible-side slope.
        endpoint = jnp.where(z[i] == 1., high, value)
        anchors.append(value + jax.lax.stop_gradient(endpoint - value))
    black_nits = _nits_from_j(black_from_unit(z[4]))
    return jnp.stack([*anchors, jnp.where(z[4] == 1., UPPER[4], black_nits), 4. * z[5] - 2.])


def to_unit(theta):
    """Encode legal native slider values in the solver's unit box."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (6,) or not np.isfinite(theta).all() or np.any(theta < LOWER)
            or np.any(theta > UPPER) or np.any(np.diff(theta[:4]) <= 0)):
        raise ValueError("Tone requires six in-range sliders with strictly increasing input nits")
    low = LOWER[:4].copy()
    low[1:] = np.maximum(low[1:], np.nextafter(theta[:3], np.inf))
    anchors = np.log(theta[:4] / low) / np.log(UPPER[:4] / low)
    p = (_FL * theta[4] / _REFERENCE)**.42
    black = ((p / (27.13 + p)) / _WHITE_RESPONSE)**GAMMA / _BLACK_MAX
    return np.clip([*anchors, black, (theta[5] + 2.) / 4.], 0., 1.)


def _compress(value, black):
    denominator = value + 2. * black
    return value * (value + black) / jnp.where(denominator > 0., denominator, 1.)


def _curve(height, anchors, black, fit):
    # Match the reference minimum spacing of 0.001 in neutral J_A/100.
    source = [0.]
    for anchor in _neutral_j(anchors):
        source.append(jnp.maximum(anchor, source[-1] + .001))
    compressed = _compress(jnp.stack(source), black)
    span = compressed[-1]
    knots = compressed / span
    dx = jnp.diff(knots)
    dy = jnp.asarray(np.diff(_TARGET))
    slope = jnp.min(dy / dx)
    residual = jnp.maximum(0., dy - slope * dx)
    t = _compress(height * .01, black) / span
    width = .05 * jnp.exp2(-fit)

    # For a knot interval [l,r], the integrated logistic window divided by
    # width is log1p((exp((r-l)/w)-1)*(1-exp(-t/w)) /
    # ((1+exp(-l/w))*(1+exp(r/w)*exp(-t/w)))). With |fit| <= 2 all
    # knot exponents are <= 80. The only per-pixel exponent has negative sign.
    factor = jnp.expm1(dx / width) / (1. + jnp.exp(-knots[:-1] / width))
    right = jnp.exp(knots[1:] / width)

    def window(x):
        x = x[..., None] / width
        return jnp.log1p(factor * (-jnp.expm1(-x)) / (1. + right * jnp.exp(-x)))

    transitions = window(jnp.minimum(t, 32.)) / window(jnp.asarray(1.))
    return 100. * (slope * t + transitions @ residual)


def apply(chart, theta, *, black_j=None):
    """Tone on opened (J_A, a, b) rows, preserving the common chart-ray gain."""
    chart = jnp.asarray(chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    ja, a, b = jnp.moveaxis(chart, -1, 0)
    chroma2 = a*a + b*b
    chroma = jnp.where(chroma2 > 0., jnp.sqrt(jnp.where(chroma2 > 0., chroma2, 1.)), 0.)
    black = (chroma == 0.) & (ja == 0.)
    height = jnp.sqrt(jnp.where(black, 1., ja*ja + HK * chroma))
    threshold = _neutral_j(theta[4]) if black_j is None else black_j
    mapped = _curve(height, theta[:4], threshold, theta[5])
    # A harmless nonblack chart point in the dormant black branch prevents
    # undefined gradients of hypot(0,0); real black always stays black.
    j_for_gain = jnp.where(black, 1., ja)
    denominator = jnp.hypot(HK * chroma, 2. * j_for_gain * mapped) + HK * chroma
    gain = jnp.where(black, 1., 2. * mapped**2 / denominator)
    output = chart * gain[..., None]
    # The reference identity shortcut must preserve parameter sensitivities.
    identity = jnp.all(theta[:4] == jnp.asarray(DEFAULTS[:4])) & (threshold == 0.)
    return output + jax.lax.stop_gradient(jnp.where(identity, chart - output, 0.))


def reference_apply(chart, theta):
    """Independent float64 reference curve with the experiment's fractional Fit."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (6,) or not np.isfinite(theta).all() or np.any(theta < LOWER)
            or np.any(theta > UPPER)):
        raise ValueError("Invalid Tone slider vector")
    # The shipped stage validates integer Fit. Its underlying Tone evaluator
    # already accepts a real fit and calculates the same width continuously.
    settings = ToneStageSettings(input_nits=tuple(theta[:4]), black_compression_nits=theta[4])
    curve = _UnifiedTone(SimpleNamespace(input_nits=settings.input_nits,
                                         black_compression_nits=settings.black_compression_nits,
                                         peak_nits=settings.peak_nits, fit=theta[5]))
    chart = np.asarray(chart, dtype=np.float64)
    ja, a, b = np.moveaxis(chart, -1, 0)
    q = np.stack([signed_hk(ja, np.hypot(a, b)), a, b], axis=-1)
    result = curve.apply(Appearance(q, ja))
    return np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
