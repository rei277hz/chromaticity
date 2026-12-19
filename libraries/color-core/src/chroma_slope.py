"""Hue-preserving rational shoulder in the open signed Appearance chart."""
import math

import numpy as np


# HDR Color Picker RADIUS_K / 75, shared with Appearance Distribution.
SATURATION_AXIS_SCALE = 34.09902169100728 / 75.
# Neutral J_A at linear Y=1024 under the fixed 203-nit viewing conditions.
# This is the upper endpoint for slope easing only. It never caps lightness.
WHITE_J = 1094.6833710287838
LIMITS = {
    "chroma_compression_strength": (0., 4.),
    "saturation_knee": (0., .95),
    "compression_slope": (-1., 1.),
    "shadow_slope_transition": (1., 1093.),
    "highlight_slope_transition": (2., 1094.),
}


def raw_saturation(position):
    return SATURATION_AXIS_SCALE * position / math.sqrt((1. - position) * (1. + position))


def slope_limit(position):
    return .9 / max(.9, raw_saturation(position))


def validate_path(settings):
    """Check coupled controls after validating their individual ranges."""
    if abs(settings.compression_slope) > slope_limit(settings.saturation_knee) + 1.e-12:
        raise ValueError("Compression Slope magnitude times the decoded Saturation Knee exceeds 0.90")
    if settings.shadow_slope_transition >= settings.highlight_slope_transition:
        raise ValueError("Shadow Slope Transition must be below Highlight Slope Transition")


def _intersection(position, rate, shadow, highlight):
    """Solve Y(L) - rate L = position, using distance to the nearer endpoint in each tail."""
    gain = 1. - rate
    high = position > gain * highlight
    low = position < gain * shadow
    width = np.where(high, WHITE_J - highlight, shadow)
    p = np.where(high, gain * WHITE_J - position, position)
    b = 2. - np.where(high | low, p, 0.) / width
    distance = (width / b) * (2. / (1. + np.sqrt(1. - 4. * rate / b / b)))
    return np.where(low, distance, np.where(high, WHITE_J - distance, position / gain))


def map_chroma(ja, chroma, settings, *, inverse=False, strict=True):
    """Map signed J_A and chroma. Stack baking can reject unreachable rows individually."""
    strength = settings.chroma_compression_strength
    if not strength:
        return ja, chroma
    knee = raw_saturation(settings.saturation_knee)
    height = np.abs(ja)
    active = chroma > knee * height
    if not np.any(active):
        return ja, chroma

    slope = settings.compression_slope
    shadow = settings.shadow_slope_transition
    highlight = settings.highlight_slope_transition
    interior = active & (height > 0.) & (height < WHITE_J) & (slope != 0.)
    # The reciprocal tails meet the straight segment with unit derivative.
    level = np.where(interior, height, shadow)
    span = WHITE_J - highlight
    axis = np.where(level < shadow, shadow + shadow * (level - shadow) / level,
                    np.where(level > highlight, highlight + span * (level - highlight) / (WHITE_J - level),
                             level))
    # Y(L) - slope*C is invariant, so both directions find the same knee.
    start = knee * np.where(interior, _intersection(axis - slope * chroma, slope * knee,
                                                   shadow, highlight), height)
    excess = np.where(active, chroma - start, 0.)
    denominator = 1. + (-strength if inverse else strength) * (excess / 100.)
    if inverse and strict and np.any(denominator <= 0.):
        raise ValueError("Chroma lies outside the inverse rational shoulder")
    radius = np.where(active, start + excess / np.where(denominator > 0., denominator, np.nan), chroma)
    shifted = axis + slope * (radius - chroma)
    # Invert Y directly. Clamp inactive denominators before evaluating either branch.
    mapped = np.where(shifted < shadow, shadow**2 / (shadow + np.maximum(shadow - shifted, 0.)),
                      np.where(shifted > highlight,
                               WHITE_J - span**2 / (span + np.maximum(shifted - highlight, 0.)), shifted))
    return np.where(interior & (radius != chroma), np.copysign(mapped, ja), ja), radius
