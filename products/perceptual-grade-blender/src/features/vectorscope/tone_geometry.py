"""Shared screen geometry for the Tone spline, Black Level and Follow."""

from functools import lru_cache
import math

import numpy as np

from ...kernel.a02_spec import LIMITS
from ...kernel.tone_ui import TONE_EDITABLE_KNOTS, TONE_LEVEL_FIELDS
from . import geometry


VERTICAL = frozenset(("tone_tangent_stops", "shadow_contrast", "color_follows_contrast"))
FIELDS = VERTICAL | {"merged_black_level", "exposure"}
_FOLLOW_PADDING = 9.
_BLACK_TRAVEL = .25


def black_point(rect, value):
    x, y, width, height = rect
    fraction = value / LIMITS["merged_black_level"][1]
    return x + width * _BLACK_TRAVEL * fraction, y + .75 * height


def follow_point(box, value):
    """Center the tab against the outside of Appearance Distribution."""
    x, y, width, height = box["appearance"]
    scale = box["scale"]
    padding = _FOLLOW_PADDING * scale
    low, high = LIMITS["color_follows_contrast"]
    fraction = (value - low) / (high - low)
    center = y + padding + fraction * (height - 2 * padding)
    return x + width + 7 * scale, center


@lru_cache(maxsize=8)
def segments(rect, tone):
    """Sample each knot interval separately, including its exact endpoints."""
    x, y, width, height = rect
    model = geometry.tone_model(tone)
    peak = geometry.tone_peak_j(tone)
    # If input Highlights is off the graph, the spline ends at the right
    # border. Otherwise it reaches the top border at that knot.
    knots = np.minimum(model.source, peak)
    source = np.linspace(knots[:-1], knots[1:], 49, axis=1)
    target = model.remap(source * 100.) / 100.
    points = np.stack((x + width * source / peak, y + height * target / peak), axis=-1)
    points.setflags(write=False)
    return points


def nearest_segment(curves, point, *, tangent_only=False):
    """Find the nearest point on the drawn strokes, including steep intervals."""
    directions = np.diff(curves, axis=1)
    offsets = point - curves[:, :-1]
    lengths = np.sum(directions * directions, axis=-1)
    projection = np.clip(np.sum(directions * offsets, axis=-1) / lengths, 0., 1.)
    residual = offsets - projection[..., None] * directions
    distances = np.sum(residual * residual, axis=-1).min(axis=1)
    if tangent_only:
        distances[1] = np.inf  # Keep the pressed control as the curve moves.
    index = int(np.argmin(distances))
    return index, math.sqrt(distances[index])


def control_at(box, tone, selected, point):
    scale = box["scale"]
    appearance = box["appearance"]
    edge = appearance[0] + appearance[2]
    if edge <= point[0] <= edge + 18 * scale:
        _, center = follow_point(box, tone.color_follows_contrast)
        if center - 11 * scale <= point[1] <= center + 11 * scale:
            return "color_follows_contrast"
    rect = box["curve"]
    x, y, width, height = rect
    # At zero lift the left arrow extends beyond the curve's usual hit padding.
    bx, by = black_point(rect, tone.merged_black_level)
    on_black = (bx - 15 * scale <= point[0] <= bx + 15 * scale
                and by - 10 * scale <= point[1] <= by + 10 * scale)
    pad = 4 * scale
    if not on_black and not geometry.contains((x - pad, y - pad, width + 2 * pad, height + 2 * pad), point):
        return None
    model = geometry.tone_model(tone)
    peak = geometry.tone_peak_j(tone)
    sources, targets = geometry.tone_anchor_levels(model)
    distance, _, index = min(
        (math.dist(point, geometry.curve_point(rect, source, target, peak)), i != selected, i)
        for i, (source, target) in enumerate(zip(sources, targets))
    )
    if distance <= 7 * scale:
        if index not in TONE_EDITABLE_KNOTS:
            return None  # Fixed White also blocks the underlying curve and background.
        return TONE_LEVEL_FIELDS[TONE_EDITABLE_KNOTS.index(index)]
    interval, distance = nearest_segment(segments(rect, tone), point)
    if distance <= 5 * scale:
        return "shadow_contrast" if interval == 1 else "tone_tangent_stops"
    if on_black:
        return "merged_black_level"
    return "exposure" if geometry.contains(rect, point) else None


def drag_value(mode, value, dx, dy, rect, scale):
    """Map press-relative travel through the same ranges as the visible handles."""
    low, high = LIMITS[mode]
    if mode == "merged_black_level":
        fraction = dx / (rect[2] * _BLACK_TRAVEL)
    elif mode == "color_follows_contrast":
        fraction = dy / (rect[3] - 2 * _FOLLOW_PADDING * scale)
    elif mode in VERTICAL:
        fraction = dy / rect[3]
    else:
        fraction = dx / rect[2]
    return min(high, max(low, value + fraction * (high - low)))
