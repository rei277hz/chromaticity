"""Appearance Distribution controls in compressed saturation coordinates."""

from functools import lru_cache
import math

import numpy as np

from ...kernel.a02_spec import PIVOT
from ...kernel.prepare import _saturate, saturation_position, saturation_value
from ...kernel.settings import APPEARANCE_LIMITS, AppearanceSettings


CONTRAST_HANDLES = ("contrast_left", "contrast_right")
CAP_OFFSET = 9.
FIELDS = {
    **dict.fromkeys(CONTRAST_HANDLES, ("saturation_contrast",)),
    "saturation_knee": ("saturation_knee",),
    "saturation_stops": ("saturation_stops",),
    "compression": ("sqrt_chroma_compression_strength", "compression_slope"),
}
_RAW_PIVOT = float(saturation_value(PIVOT))
_SAMPLES = np.array(((1., float(saturation_value(.25)), 0.),
                     (1., _RAW_PIVOT, 0.),
                     (1., float(saturation_value(.75)), 0.)))
_SAMPLES.setflags(write=False)


@lru_cache(maxsize=8)
def _contrast_positions(contrast, stops):
    """Map both quarter marks and the pivot before Chroma Compression."""
    settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
    result = _saturate(_SAMPLES, settings, inverse=False)
    return tuple(map(float, saturation_position(result[:, 1])))


def contrast_samples(rect, appearance):
    """Exact mapped quarter points on the top edge of the plot."""
    x, y, width, height = rect
    positions = _contrast_positions(appearance.saturation_contrast, appearance.saturation_stops)
    return tuple((x + width * position, y + height) for position in positions)


def contrast_handles(rect, appearance, scale):
    """Keep the caps apart while preserving each sample's exact drag distance."""
    (left, top), (pivot, _), (right, _) = contrast_samples(rect, appearance)
    y = top + 15. * scale
    offset = CAP_OFFSET * scale
    return (left - offset, y), (pivot, y), (right + offset, y)


def knee_point(rect, value):
    x, y, width, _ = rect
    return x + value * width, y


def region(rect, appearance, mode):
    """Return the exact plot area highlighted by a region gesture."""
    x, y, width, height = rect
    knee = appearance.saturation_knee
    if mode == "saturation_stops":
        center = _contrast_positions(appearance.saturation_contrast, appearance.saturation_stops)[1]
        return x, y, width * min(knee, center), height
    if mode == "compression":
        return x + width * knee, y, width * (1. - knee), height
    raise ValueError("Unknown Appearance Distribution region")


def control_at(rect, appearance, point, scale):
    x, y, width, height = rect
    px, py = point
    top = y + height
    if py >= top:
        left, center, right = contrast_handles(rect, appearance, scale)
        radius = 9. * scale
        if not center[1] - radius <= py < center[1] + radius:
            return None
        # Keep the diamond inert even with pixel rounding on a crowded plot.
        if max(abs(px - center[0]), abs(py - center[1])) <= 3. * scale + .5:
            return None
        for cap, mode in zip((left, right), CONTRAST_HANDLES, strict=True):
            if abs(px - cap[0]) <= radius:
                return mode
        return None
    band = 5. * scale
    knee = appearance.saturation_knee
    handle = knee_point(rect, knee)
    if math.dist(point, handle) <= band:
        return "saturation_knee"
    if not (x <= px <= x + width and y <= py):
        return None
    # Leave space for both drags when the guide approaches either edge.
    side = knee if px < handle[0] else 1. - knee
    if abs(px - handle[0]) <= min(band, width * side / 3.):
        return "saturation_knee"
    if px > handle[0]:
        return "compression"
    if px < x + region(rect, appearance, "saturation_stops")[2]:
        return "saturation_stops"
    return None


def _drag_contrast(contrast, stops, left, delta):
    """Invert the held sample's response at its press-relative destination."""
    if delta == 0.:
        return contrast
    index = 0 if left else 2
    target = _contrast_positions(contrast, stops)[index] + delta
    low, high = APPEARANCE_LIMITS["saturation_contrast"]
    first, last = (high, low) if left else (low, high)
    if target <= _contrast_positions(first, stops)[index]:
        return first
    if target >= _contrast_positions(last, stops)[index]:
        return last
    raw = float(saturation_value(target)) / 2.**stops
    source = _SAMPLES[index, 1]
    # Contrast scales distance from the pivot in raw saturation above it
    # and in reciprocal saturation below it.
    if left:
        value = (1. / raw - 1. / _RAW_PIVOT) / (1. / source - 1. / _RAW_PIVOT)
    else:
        value = (raw - _RAW_PIVOT) / (source - _RAW_PIVOT)
    return min(high, max(low, float(value)))


def drag_values(mode, values, dx, dy, rect, *, saturation_stops=0.):
    """Use full plot dimensions so sensitivity is independent of the knee."""
    dx /= rect[2]
    if mode in CONTRAST_HANDLES:
        return (_drag_contrast(values[0], saturation_stops, mode == "contrast_left", dx),)
    if mode == "saturation_knee":
        low, high = APPEARANCE_LIMITS[mode]
        return (min(high, max(low, values[0] + dx)),)
    deltas = (-dx, -dy / rect[3]) if mode == "compression" else (dx,)
    result = []
    for name, value, delta in zip(FIELDS[mode], values, deltas, strict=True):
        low, high = APPEARANCE_LIMITS[name]
        result.append(min(high, max(low, value + delta * (high - low))))
    return tuple(result)
