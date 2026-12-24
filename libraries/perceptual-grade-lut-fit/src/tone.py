"""Differentiable Tone with fixed input white, full H–K, and continuous Remap Fit."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.appearance import response_constants
from color_tools.perceptual_grade_reference.dctl_stages import (
    INPUT_WHITE_NITS, TONE_MIN_NITS, TONE_MAX_NITS, ToneStage, ToneStageSettings,
)
from color_tools.perceptual_grade_reference.responses import GAMMA, HK
from color_tools.perceptual_grade_reference.unified_chroma import _UnifiedTone


_CANONICAL = ToneStageSettings(peak_nits=1000)
FIXED_SETTINGS = {"input_white_nits": INPUT_WHITE_NITS, "tone_hk_influence": 1.}
LANDMARK_NAMES = ("input_shadows_nits", "input_midtones_nits", "input_highlights_nits")
NAMES = (*LANDMARK_NAMES, "black_compression_nits", "remap_fit")
BLACK_INDEX = len(LANDMARK_NAMES)
DEFAULTS = np.array([*_CANONICAL.input_nits, _CANONICAL.black_compression_nits, _CANONICAL.fit])
LOWER = np.array([*TONE_MIN_NITS, 0., -2.])
UPPER = np.array([*TONE_MAX_NITS, 10., 2.])
_REFERENCE = _CANONICAL.reference_nits
_FL, _ = response_constants(_REFERENCE)
_WHITE_RESPONSE = _FL**.42 / (27.13 + _FL**.42)
_TARGET = ToneStage(_CANONICAL).target


def _neutral_j(nits):
    """Neutral J_A/100. Native nits have a singular right derivative at zero."""
    positive = nits > 0.
    p = (_FL / _REFERENCE)**.42 * jnp.where(positive, nits, 1.)**.42
    return jnp.where(positive, ((p / (27.13 + p)) / _WHITE_RESPONSE)**GAMMA, 0.)


_BLACK_MAX = ((_FL * UPPER[BLACK_INDEX] / _REFERENCE)**.42 /
              (27.13 + (_FL * UPPER[BLACK_INDEX] / _REFERENCE)**.42) / _WHITE_RESPONSE)**GAMMA


def black_from_unit(z_black):
    """Native scoring uses nits; the solver directly varies the finite J threshold."""
    return z_black * _BLACK_MAX


def _nits_from_j(lightness):
    positive = lightness > 0.
    r = jnp.where(positive, lightness, 1.)**(1. / GAMMA) * _WHITE_RESPONSE
    nits = _REFERENCE / _FL * (27.13 * r / (1. - r)) ** (1. / .42)
    return jnp.where(positive, nits, 0.)


def from_unit(z):
    """Log-spaced free landmarks on either side of input white, then black and Fit."""
    z = jnp.asarray(z, dtype=jnp.float64)
    anchors = []
    for i in range(len(LANDMARK_NAMES)):
        low = LOWER[i]
        if i == 1:
            previous = anchors[0]
            fixed = jax.lax.stop_gradient(previous)
            # Advance one representable nit while keeping the predecessor's
            # derivative only when it sets the new lower bound.
            low = jnp.maximum(low, previous + (jnp.nextafter(fixed, jnp.inf) - fixed))
        high = UPPER[i]
        value = low * jnp.exp(z[i] * jnp.log(high / low))
        # At a box endpoint keep the exact bound and its feasible-side slope.
        endpoint = jnp.where(z[i] == 0., low, jnp.where(z[i] == 1., high, value))
        anchors.append(value + jax.lax.stop_gradient(endpoint - value))
    black_unit = z[BLACK_INDEX]
    black_nits = _nits_from_j(black_from_unit(black_unit))
    return jnp.stack([*anchors, jnp.where(black_unit == 1., UPPER[BLACK_INDEX], black_nits),
                      4. * z[-1] - 2.])


def to_unit(theta):
    """Encode legal native slider values in the solver's unit box."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all() or np.any(theta < LOWER)
            or np.any(theta > UPPER) or theta[0] >= theta[1]):
        raise ValueError("Tone requires five in-range sliders and Shadows < Midtones < 203 < Highlights")
    low = LOWER[:BLACK_INDEX].copy()
    low[1] = max(low[1], np.nextafter(theta[0], np.inf))
    anchors = np.log(theta[:BLACK_INDEX] / low) / np.log(UPPER[:BLACK_INDEX] / low)
    p = (_FL * theta[BLACK_INDEX] / _REFERENCE)**.42
    black = ((p / (27.13 + p)) / _WHITE_RESPONSE)**GAMMA / _BLACK_MAX
    return np.clip([*anchors, black, (theta[-1] + 2.) / 4.], 0., 1.)


def input_nits(theta):
    """Physical Tone curve landmarks in shadow, midtone, white, highlight order."""
    return theta[0], theta[1], INPUT_WHITE_NITS, theta[2]


def _compress(value, black):
    denominator = value + 2. * black
    # At zero with no black compression the right derivative is one.
    result = value * (value + black) / jnp.where(denominator > 0., denominator, 1.)
    return jnp.where(denominator > 0., result, value)


def _curve(height, anchors, black, fit, *, target=_TARGET, split_fit=None, extended=False):
    # Match the reference minimum spacing of 0.001 in neutral J_A/100.
    source = [0.]
    for anchor in _neutral_j(anchors):
        source.append(jnp.maximum(anchor, source[-1] + .001))
    compressed = _compress(jnp.stack(source), black)
    span = compressed[-1]
    knots = compressed / span
    dx = jnp.diff(knots)
    dy = jnp.diff(jnp.asarray(target))
    slope = jnp.min(dy / dx)
    residual = jnp.maximum(0., dy - slope * dx)
    t = _compress(height * .01, black) / span
    width = .05 * jnp.exp2(-fit)

    if split_fit is not None or extended:
        # In the Tone study the narrowest windows can exceed exp(710).
        # Evaluate their integrated sigmoid differences without exponentiating
        # positive arguments. Saturate each term only after its right edge.
        if split_fit is not None:
            width = jnp.stack([width, width, .05 * jnp.exp2(-split_fit),
                               .05 * jnp.exp2(-split_fit)]) * target[-1] / span
        left, right = knots[:-1] / width, knots[1:] / width

        def integrated(x):
            u = jnp.minimum(x[..., None] / width, right + 48.)
            return jax.nn.softplus(u - left) - jax.nn.softplus(u - right)

        zero = integrated(jnp.asarray(0.))
        fractions = (integrated(t) - zero) / (integrated(jnp.asarray(1.)) - zero)
        return 100. * (slope * t + fractions @ residual)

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


def ray_gain(ja, hk_chroma, mapped, zero_height):
    """Scale along a chart ray to a target brightness magnitude."""
    j_for_gain = jnp.where(zero_height, 1., ja)
    denominator = jnp.hypot(hk_chroma, 2. * j_for_gain * mapped) + hk_chroma
    return jnp.where(zero_height, 1., 2. * mapped**2 / denominator)


def apply(chart, theta, *, black_j=None, with_slope=False, ja_driver=None):
    """Tone on opened (J_A, a, b) rows, preserving the common chart-ray gain."""
    chart = jnp.asarray(chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    ja, a, b = jnp.moveaxis(chart, -1, 0)
    chroma2 = a*a + b*b
    chroma = jnp.where(chroma2 > 0., jnp.sqrt(jnp.where(chroma2 > 0., chroma2, 1.)), 0.)
    hk_chroma = HK * chroma
    zero_height = (hk_chroma == 0.) & (ja == 0.)
    height = jnp.sqrt(jnp.where(zero_height, 1., ja*ja + hk_chroma))
    if ja_driver is not None:
        height = jnp.where(ja_driver, jnp.abs(ja), height)
    zero = height == 0.
    threshold = _neutral_j(theta[BLACK_INDEX]) if black_j is None else black_j
    anchors = jnp.stack(input_nits(theta))
    if with_slope or ja_driver is not None:
        # At x=0 use F'(0) for the continuous limit of F(x)/x. Else use x F'(x).
        mapped, tangent = jax.jvp(lambda x: _curve(x, anchors, threshold, theta[-1]),
                                  (height,), (jnp.where(zero, 1., height),))
    else:
        mapped = _curve(height, anchors, threshold, theta[-1])
    gain = ray_gain(ja, hk_chroma, jnp.where(zero, 1., mapped), zero_height)
    if ja_driver is not None:
        ja_gain = jnp.where(zero, tangent, mapped / jnp.where(zero, 1., height))
        gain = jnp.where(ja_driver, ja_gain, gain)
    output = chart * gain[..., None]
    # The reference identity shortcut must preserve parameter sensitivities.
    identity = jnp.all(theta[:BLACK_INDEX] == jnp.asarray(DEFAULTS[:BLACK_INDEX])) & (threshold == 0.)
    result = output + jax.lax.stop_gradient(jnp.where(identity, chart - output, 0.))
    if with_slope:
        return result, jnp.where(zero | zero_height | identity, 1., tangent / jnp.where(zero, 1., mapped))
    return result


def reference_apply(chart, theta):
    """Independent float64 Tone replay with the shipped H–K term and fractional Fit."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all() or np.any(theta < LOWER)
            or np.any(theta > UPPER)):
        raise ValueError("Invalid Tone slider vector")
    # The shipped stage validates integer Fit. Its underlying Tone evaluator
    # already accepts a real fit and calculates the same width continuously.
    settings = ToneStageSettings(input_nits=theta[:BLACK_INDEX], black_compression_nits=theta[BLACK_INDEX])
    curve = _UnifiedTone(SimpleNamespace(black_compression_nits=settings.black_compression_nits,
                                         peak_nits=settings.peak_nits, fit=theta[-1]), input_nits(theta))
    chart = np.asarray(chart, dtype=np.float64)
    ja, a, b = np.moveaxis(chart, -1, 0)
    if not curve.active:
        return chart.copy()
    hk_chroma = HK * np.hypot(a, b)
    height = np.hypot(ja, np.sqrt(hk_chroma))
    mapped = curve.remap(height)
    denominator = np.hypot(hk_chroma, 2. * ja * mapped) + hk_chroma
    gain = np.divide(2. * mapped**2, denominator, out=np.ones_like(mapped), where=height > 0.)
    return chart * gain[..., None]
