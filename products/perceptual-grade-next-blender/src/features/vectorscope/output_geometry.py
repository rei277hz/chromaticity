"""Working-space xy guides for editing the seven Output controls."""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

from ...color_core import linear
from ...kernel.settings import OUTPUT_LIMITS
from . import output_scope


HUES = ("cyan", "magenta", "yellow")
_Point = tuple[float, float]


@dataclass(frozen=True)
class Tick:
    field: str
    anchor: _Point
    center: _Point
    start: _Point
    end: _Point


@dataclass(frozen=True)
class Guide:
    name: str
    origin: _Point
    boundary: _Point
    end: _Point
    threshold: Tick
    limit: Tick


def _move(point, direction, distance):
    return point[0] + direction[0] * distance, point[1] + direction[1] * distance


def _tick(field, anchor, normal, offset, half):
    center = _move(anchor, normal, offset)
    return Tick(field, anchor, center, _move(center, normal, -half),
                _move(center, normal, half))


def marker_scale(rect, scale):
    """Shrink the white ring and ticks together when the chart is narrow."""
    return min(scale, rect[2] / 128.)


@lru_cache(maxsize=24)
def _ray(rect, space, name, scale):
    """Map 0, 1 and 2 to native white, the RGB secondary and the outer stop."""
    x, y, width, height = rect
    unit = width / output_scope.X_MAX
    rgb = tuple(float(i != HUES.index(name)) for i in range(3))
    secondary = linear.xy(linear.mv(linear.rgb_to_xyz(space), rgb))
    origin = _move((x, y), linear.SPACES[space][1], unit)
    boundary = _move((x, y), secondary, unit)
    length = math.dist(origin, boundary)
    direction = tuple((b - a) / length for a, b in zip(origin, boundary))
    # Shorten only the outer segment where a full second radius would
    # leave the chart. Keep room for both ends of the limit cross-tick.
    size = marker_scale(rect, scale)
    outer = length
    for b, d, low, high in zip(boundary, direction, (x, y), (x + width, y + height)):
        if d:
            edge = high - 9 * size if d > 0 else low + 9 * size
            outer = min(outer, (edge - b) / d)
    return origin, boundary, direction, length, outer, size


def _guide(rect, space, name, settings, scale):
    origin, boundary, direction, inner, outer, size = _ray(rect, space, name, scale)
    normal = -direction[1], direction[0]
    threshold, limit = name + "_threshold", name + "_limit"
    inside = (1. - getattr(settings, threshold)) * inner
    outside = (getattr(settings, limit) - 1.) * outer
    # Separate the strokes along their own normals while keeping the
    # authored points on the ray. At zero, fan around the white marker.
    split = max(0., 1. - (inside + outside) / (8 * size))
    # Keep the entire shorter stroke clear of the white ring as it turns
    # through the fan, including between zero and the first centered tick.
    fan = math.sqrt(max(0., (10 * size) ** 2 - (inner - inside) ** 2))
    threshold_offset = max(7. * size * split, fan)
    return Guide(
        name, origin, boundary, _move(boundary, direction, outer),
        _tick(threshold, _move(boundary, direction, -inside), normal,
              threshold_offset, 5 * size),
        _tick(limit, _move(boundary, direction, outside), normal,
              -9 * size * split, 7 * size),
    )


def _separate_threshold(guide, previous, size):
    # In C, M, Y order each fanned stroke points towards the next ray.
    # Slide the next stroke along its normal just far enough to leave
    # the previous stroke's center selectable. Its ratio stays fixed.
    tick = guide.threshold
    other = previous.threshold.center
    half = 5 * size
    clearance = half + 3 * size
    distance = math.dist(tick.center, other)
    if distance >= clearance:
        return guide
    normal = tuple((b - a) / half for a, b in zip(tick.center, tick.end))
    across = sum((c - p) * n for c, p, n in zip(tick.center, other, normal))
    shift = math.sqrt(clearance ** 2 - distance ** 2 + across ** 2) - across
    offset = math.dist(tick.anchor, tick.center) + shift
    return replace(guide, threshold=_tick(tick.field, tick.anchor, normal, offset, half))


def guides(rect, space, settings, scale):
    rays = tuple(_guide(rect, space, name, settings, scale) for name in HUES)
    size = marker_scale(rect, scale)
    return tuple(_separate_threshold(guide, rays[i - 1], size) for i, guide in enumerate(rays))


def _tick_hit(tick, point, scale):
    """Inside the colored stroke prefer the nearest center after pixel rounding."""
    length = math.dist(tick.start, tick.end)
    axis = tuple((b - a) / length for a, b in zip(tick.start, tick.end))
    along = sum((p - a) * d for p, a, d in zip(point, tick.start, axis))
    nearest = _move(tick.start, axis, min(length, max(0., along)))
    distance = math.dist(point, nearest)
    return max(scale, distance), math.dist(point, tick.center), tick.field


def control_at(box, space, settings, point):
    if not settings.limit_to_gamut:
        return None
    x, y, width, height = box["roll_off"]
    scale = box["scale"]
    if x - 4 * scale <= point[0] <= x + width + 4 * scale and y <= point[1] <= y + height:
        return "roll_off"
    hits = (_tick_hit(tick, point, scale)
            for guide in guides(box["output"], space, settings, scale)
            for tick in (guide.threshold, guide.limit))
    distance, _, field = min(hits)
    return field if distance <= 5 * scale else None


def roll_off_position(value):
    low, high = OUTPUT_LIMITS["roll_off"]
    return math.log(value / low) / math.log(high / low)


def drag_value(rect, space, field, value, dx, dy, scale):
    """Apply press-relative motion, ignoring any movement across the rail."""
    low, high = OUTPUT_LIMITS[field]
    if field == "roll_off":
        if dx == 0.:
            return value
        position = roll_off_position(value) + dx / rect[2]
        return low * (high / low) ** min(1., max(0., position))
    name, control = field.split("_")
    _, _, direction, inner, outer, _ = _ray(rect, space, name, scale)
    delta = dx * direction[0] + dy * direction[1]
    length = inner if control == "threshold" else outer
    return min(high, max(low, value + delta / length))
