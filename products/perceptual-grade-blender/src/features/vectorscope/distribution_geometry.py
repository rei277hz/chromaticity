"""Appearance Distribution controls in compressed saturation coordinates."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ...kernel.a02_spec import PIVOT
from ...kernel.prepare import _saturate, saturation_position, saturation_value
from ...kernel.settings import APPEARANCE_LIMITS, TONE_LIMITS, AppearanceSettings, ToneSettings
from ...kernel.tables import readonly
from . import appearance_scope, geometry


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
_FOLLOW_LIMITS = TONE_LIMITS["color_follows_contrast"]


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


@dataclass(frozen=True)
class FollowSample:
    """Keep the pressed lightness and its signed saturation response throughout a drag."""
    position: float
    amount: float
    appearance: AppearanceSettings


@lru_cache(maxsize=8)
def _follow_profile(input_ev, tangent, shadow):
    """Sample each output interval densely near its knots, independently of Follow."""
    tone = ToneSettings(input_ev=input_ev, tone_tangent_stops=tangent, shadow_contrast=shadow)
    model = geometry.tone_model(tone)
    knots = model.target * 100.
    t = .5 - .5 * np.cos(np.linspace(0., np.pi, 128, endpoint=False))
    samples = knots[:-1, None] + t * np.diff(knots)[:, None]
    h = np.append(samples, knots[-1])
    amount = model.follow_amount(h)
    # A sharp bend can span many pixels in a fraction of a lightness row.
    # Bound the response change per segment so interpolating a grabbed
    # point before Saturation Contrast keeps it on the displayed stroke.
    for _ in range(16):
        steep = np.flatnonzero(np.abs(np.diff(amount)) > .012)
        if not steep.size:
            break
        middle = .5 * (h[steep] + h[steep + 1])
        h = np.insert(h, steep + 1, middle)
        amount = np.insert(amount, steep + 1, model.follow_amount(middle))
    rows = appearance_scope.lightness_position(h, geometry.tone_peak_j(tone))
    return readonly(rows), readonly(amount)


def _follow_positions(raw, stops, appearance):
    # Tone's ray adjustment preserves C/|J_A|. A unit J_A therefore suffices
    # to apply Saturation Contrast and Saturation to any brightness row.
    chroma = raw * np.exp2(stops)
    samples = np.zeros(chroma.shape + (3,))
    samples[..., 0] = 1.
    samples[..., 1] = chroma
    return saturation_position(_saturate(samples, appearance, False)[..., 1])


@lru_cache(maxsize=8)
def follow_contours(rect, tone, appearance):
    """Map the three reference saturations at each Tone output lightness."""
    rows, amount = _follow_profile(tone.input_ev, tone.tone_tangent_stops, tone.shadow_contrast)
    columns = _follow_positions(_SAMPLES[:, 1, None], tone.color_follows_contrast * amount, appearance)
    x, y, width, height = rect
    points = np.empty(columns.shape + (2,))
    points[..., 0] = x + width * columns
    points[..., 1] = y + height * rows
    return readonly(points)


@lru_cache(maxsize=8)
def follow_responsive(rect, tone, appearance, scale):
    """Select center segments with enough travel throughout the segment."""
    _, amount = _follow_profile(tone.input_ev, tone.tone_tangent_stops, tone.shadow_contrast)
    low, high = _follow_positions(_RAW_PIVOT, np.outer(_FOLLOW_LIMITS, amount), appearance)
    span = rect[2] * (high - low)
    enough = np.abs(span) >= 12. * scale
    return readonly(enough[:-1] & enough[1:] & (span[:-1] * span[1:] > 0.), dtype=bool)


def clear_follow_cache():
    _follow_profile.cache_clear()
    follow_contours.cache_clear()
    follow_responsive.cache_clear()


def follow_hit(rect, tone, appearance, point, scale):
    """Project onto the nearest draggable part of the center contour."""
    x, y, width, height = rect
    if not (x <= point[0] <= x + width and y <= point[1] < y + height):
        return None
    responsive = follow_responsive(rect, tone, appearance, scale)
    if not responsive.any():
        return None
    center = follow_contours(rect, tone, appearance)[1]
    directions = np.diff(center, axis=0)
    offsets = point - center[:-1]
    lengths = np.sum(directions**2, axis=1)
    projection = np.clip(np.sum(directions * offsets, axis=1) / lengths, 0., 1.)
    distances = np.sum((offsets - projection[:, None] * directions)**2, axis=1)
    distances[~responsive] = np.inf
    index = int(np.argmin(distances))
    if distances[index] > (4. * scale)**2:
        return None
    rows, amount = _follow_profile(tone.input_ev, tone.tone_tangent_stops, tone.shadow_contrast)
    t = projection[index]
    position = (1. - t) * rows[index] + t * rows[index + 1]
    response = (1. - t) * amount[index] + t * amount[index + 1]
    return FollowSample(float(position), float(response), appearance)


def follow_point(rect, sample, value):
    """Return the moving center at the pressed lightness."""
    x, y, width, height = rect
    position = _follow_positions(_RAW_PIVOT, sample.amount * value, sample.appearance)
    return x + width * float(position), y + height * sample.position


def drag_follow(sample, value, dx, rect):
    """Invert the horizontal motion relative to the pressed or reset value."""
    if dx == 0.:
        return value
    first, last = _FOLLOW_LIMITS if sample.amount > 0. else reversed(_FOLLOW_LIMITS)
    left, start, right = _follow_positions(
        _RAW_PIVOT, sample.amount * np.array((first, value, last)), sample.appearance)
    target = start + dx / rect[2]
    if target <= left:
        return first
    if target >= right:
        return last
    point = np.array((1., saturation_value(target), 0.))
    raw = _saturate(point, sample.appearance, True)[1]
    result = math.log2(raw / _RAW_PIVOT) / sample.amount
    low, high = _FOLLOW_LIMITS
    return min(high, max(low, result))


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
