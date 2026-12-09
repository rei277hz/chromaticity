"""The six-anchor cone Warp shared by the native and CPU grade paths.

The implementation mirrors ``products/perceptual-grade-dctl/src/warp6.dctlh``.
Warp6 is deliberately kept independent of Blender objects so settings can be
validated before a grade kernel is published.
"""

# pg-book: technical-report/en#grade-policy.warp-projection

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import struct

import numpy as np


ANCHOR_DEGREES = (30., 90., 150., 210., 270., 330.)
FIELD_RANGES = {
    "exposure_stops": (-.5, .5),
    "radial_spread": (-100., 150.),
    "radial_hue_offset": (-180., 180.),
    "perpendicular_spread": (-90., 90.),
    "perpendicular_hue_offset": (-90., 90.),
}
_DEG = math.pi / 180.
_SECTOR = 60. * _DEG
_ORIGIN = 30. * _DEG
_EPSILON = 2.e-6
_FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
_RNA_ROW = struct.Struct("=6f")


def _array(values, name):
    values = tuple(values)
    if len(values) != 6:
        raise ValueError(f"{name} must contain six values")
    low, high = FIELD_RANGES[name]
    if not all(math.isfinite(value) and low <= value <= high for value in values):
        raise ValueError(f"{name} must contain finite values between {low} and {high}")
    # Project the exact values read back from Blender RNA and packed in the
    # parameter texture. Rounding a boundary solution after the check can fold it.
    return _RNA_ROW.unpack(_RNA_ROW.pack(*values))


@dataclass(frozen=True)
class Warp6Settings:
    """Six fixed hue anchors with DCTL-compatible control bounds."""

    exposure_stops: tuple = (0.,) * 6
    radial_spread: tuple = (0.,) * 6
    radial_hue_offset: tuple = (0.,) * 6
    perpendicular_spread: tuple = (0.,) * 6
    perpendicular_hue_offset: tuple = (0.,) * 6
    exposure_half_saturation: float = .25

    def __post_init__(self):
        for name in FIELD_RANGES:
            object.__setattr__(self, name, _array(getattr(self, name), name))
        if not .05 <= self.exposure_half_saturation <= 1.:
            raise ValueError("exposure_half_saturation must be between 0.05 and 1")

    @property
    def active(self):
        return any(value != 0. for name in FIELD_RANGES
                   for value in getattr(self, name))

    def field(self, name):
        if name not in FIELD_RANGES:
            raise ValueError(f"Unknown Warp6 field {name}")
        return getattr(self, name)

    def replace_field(self, name, values):
        if name not in FIELD_RANGES:
            raise ValueError(f"Unknown Warp6 field {name}")
        return replace(self, **{name: tuple(values)})


def _direction(angle):
    return np.array((math.cos(angle), math.sin(angle)), dtype=np.float64)


def anchor_matrix(settings, index):
    """Return the 2x2 matrix at one fixed hue anchor."""
    return np.array(_columns_at(settings, index)).T


def _columns_at(settings, index):
    return _anchor_columns(
        index, settings.radial_spread[index], settings.radial_hue_offset[index],
        settings.perpendicular_spread[index], settings.perpendicular_hue_offset[index],
    )


@lru_cache(maxsize=2048)
def _anchor_columns(index, radial_spread, radial_hue, tangent_spread, tangent_hue):
    radial_offset = radial_hue * _DEG
    tangent_offset = tangent_hue * _DEG
    radial_gain = 1. + .01 * radial_spread
    tangent_gain = 1. + .01 * tangent_spread
    axis = _direction(_ORIGIN + index * _SECTOR)
    radial = _direction(_ORIGIN + index * _SECTOR + radial_offset) * radial_gain
    turned = _direction(_ORIGIN + index * _SECTOR + tangent_offset) * tangent_gain
    tangent = np.array((-turned[1], turned[0]))
    return (tuple(radial * axis[0] - tangent * axis[1]),
            tuple(radial * axis[1] + tangent * axis[0]))


def _matrix_at(left, right, fraction):
    return left + (right - left) * fraction


def _cross(left, right):
    return left[0] * right[1] - left[1] * right[0]


def _minimum_quadratic(coefficients, low, high):
    c0, c1, c2 = coefficients
    values = [c0 + low * (c1 + low * c2),
              c0 + high * (c1 + high * c2)]
    if c2 > 0.:
        extremum = -.5 * c1 / c2
        if low < extremum < high:
            values.append(c0 + extremum * (c1 + extremum * c2))
    return min(values)


def sector_certificate(left, right, sector):
    """Conservatively certify one interpolated sector.

    The determinant minimum is solved analytically. The angular-derivative
    lower bound uses the eight DCTL intervals and a Lipschitz bound for the
    sinusoidal term, so narrow folds cannot pass between samples.
    """
    dx = right[:, 0] - left[:, 0]
    dy = right[:, 1] - left[:, 1]
    determinant = (_cross(left[:, 0], left[:, 1]),
                   _cross(dx, left[:, 1]) + _cross(left[:, 0], dy),
                   _cross(dx, dy))
    scale = max(1., float(np.abs(left).max()), float(np.abs(right).max()))
    # Anchor matrices and interval arithmetic are eventually evaluated by
    # float32 shader instructions. Reserve a 128-ulp product envelope for
    # trigonometry, products, and the determinant/q polynomial evaluation.
    epsilon = math.nextafter(
        (_EPSILON + 128. * _FLOAT32_EPSILON) * scale * scale,
        math.inf,
    )
    if _minimum_quadratic(determinant, 0., 1.) <= epsilon:
        return False

    xx = _cross(left[:, 0], dx)
    yy = _cross(left[:, 1], dy)
    q0 = .5 * (xx + yy)
    qc = .5 * (xx - yy)
    qs = .5 * (_cross(left[:, 0], dy) + _cross(left[:, 1], dx))
    amplitude = math.hypot(qc, qs)
    if _SECTOR * _minimum_quadratic(determinant, 0., 1.) + q0 - amplitude > epsilon:
        return True

    for interval in range(8):
        low = interval / 8.
        high = (interval + 1) / 8.
        det_minimum = _minimum_quadratic(determinant, low, high)
        middle = low + .0625
        angle_twice = 2. * (_ORIGIN + (sector + middle) * _SECTOR)
        q = q0 + qc * math.cos(angle_twice) + qs * math.sin(angle_twice)
        lower_bound = _SECTOR * det_minimum + q - .125 * _SECTOR * amplitude
        if lower_bound <= epsilon:
            return False
    return True


def _radial_gaps(settings):
    gaps = []
    winding = 1
    for index in range(6):
        delta = (60. + settings.radial_hue_offset[(index + 1) % 6]
                 - settings.radial_hue_offset[index])
        turns = math.floor(delta / 360.)
        gap = delta - 360. * turns
        if gap <= 0.:
            return None
        gaps.append(gap)
        winding -= turns
    return tuple(gaps) if winding == 1 else None


@lru_cache(maxsize=256)
def certificate(settings):
    """Return whether all sectors and the cyclic radial winding are valid."""
    if _radial_gaps(settings) is None:
        return False
    return all(_certified_sector(settings, i) for i in range(6))


def _certified_sector(settings, index):
    return _certified_edge(index, _columns_at(settings, index),
                           _columns_at(settings, (index + 1) % 6))


@lru_cache(maxsize=4096)
def _certified_edge(sector, left, right):
    # Editing one spoke changes at most two sectors. A cascade reuses the
    # earlier edge checks as it opens the next sector around the wheel.
    return sector_certificate(np.array(left).T, np.array(right).T, sector)


def _wrap_degrees(value):
    return value - 360. * math.floor(value / 360.)


def _sector_for_output(angle, settings):
    gaps = _radial_gaps(settings)
    if gaps is None:
        raise ValueError("Warp6 radial hue settings have no certified winding")
    position = _wrap_degrees(angle / _DEG - 30. - settings.radial_hue_offset[0])
    sector = 0
    while sector < 5 and position >= gaps[sector]:
        position -= gaps[sector]
        sector += 1
    return sector, position, gaps[sector]


def _inverse_fraction(left, right, sector, destination, wanted, gap):
    if wanted == 0.:
        return 0.
    low, high = 0., 1.
    for _ in range(25):
        middle = .5 * (low + high)
        matrix = _matrix_at(left, right, middle)
        unit = _direction(_ORIGIN + (sector + middle) * _SECTOR)
        output = matrix @ unit
        angle = math.atan2(output[1], output[0]) / _DEG - destination
        offset = _wrap_degrees(angle - .5 * gap + 180.) + .5 * gap - 180.
        if offset == wanted:
            return middle
        if offset < wanted:
            low = middle
        else:
            high = middle
    return .5 * (low + high)


def _first_certified(build):
    """Search from a rejected endpoint, then refine a certified bracket.

    Coarse probes can find an interior solution even if both endpoints fail.
    Thirteen refinements keep the endpoint close to the first certified value
    across the full control range.
    """
    steps = 16
    for index in range(1, steps + 1):
        high = index / steps
        best = build(high)
        if not certificate(best):
            continue
        low = (index - 1) / steps
        for _ in range(13):
            middle = (low + high) / 2.
            trial = build(middle)
            if certificate(trial):
                high, best = middle, trial
            else:
                low = middle
        return best
    return None


def _mix(start, end, amount):
    if amount == 1.:
        return end
    return tuple(a + amount * (b - a) for a, b in zip(start, end))


def _exposure_weight(ja, opponent, half_saturation):
    # Scale before taking the norm so the weight is independent of chart units
    # even when the unscaled chroma would overflow.
    a, b = opponent[..., 0], opponent[..., 1]
    scale = np.maximum(np.abs(ja), np.maximum(np.abs(a), np.abs(b)))
    scale = np.where(scale > 0., scale, 1.)
    chroma_squared = np.square(a / scale) + np.square(b / scale)
    chroma_fourth = np.square(chroma_squared)
    half_fourth = np.square(np.square(half_saturation * (ja / scale)))
    total = chroma_fourth + half_fourth
    return np.divide(chroma_fourth, total, out=np.zeros_like(total), where=total > 0.)


def _forward_state(values, matrices, stops, half_saturation):
    opponent = values[..., 1:]
    angle = np.arctan2(opponent[..., 1], opponent[..., 0])
    position = np.remainder(np.rad2deg(angle) - 30., 360.) / 60.
    sector = np.minimum(position.astype(np.intp), 5)
    fraction = position - sector
    following = (sector + 1) % 6

    output = values.copy()
    # Gathering each row avoids allocating an image of per-pixel matrices.
    for axis in range(2):
        x, y = matrices[:, axis, 0], matrices[:, axis, 1]
        left = x[sector] * opponent[..., 0] + y[sector] * opponent[..., 1]
        right = x[following] * opponent[..., 0] + y[following] * opponent[..., 1]
        output[..., axis + 1] = left + fraction * (right - left)
    if np.any(stops):
        weight = _exposure_weight(values[..., 0], opponent, half_saturation)
        hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
        output *= np.exp2(weight * hue_stops)[..., None]
    neutral = (opponent[..., 0] == 0.) & (opponent[..., 1] == 0.)
    return np.where(neutral[..., None], values, output)


def _inverse_state_batch(values, settings, matrices, stops):
    """Invert a batch of Warp samples without a Python loop per pixel."""
    shape = values.shape
    flat = values.reshape(-1, 3)
    opponent = flat[:, 1:]
    neutral = (opponent[:, 0] == 0.) & (opponent[:, 1] == 0.)
    gaps = np.asarray(_radial_gaps(settings), dtype=np.float64)
    boundaries = np.cumsum(gaps)
    position = np.remainder(
        np.rad2deg(np.arctan2(opponent[:, 1], opponent[:, 0]))
        - 30. - settings.radial_hue_offset[0],
        360.,
    )
    sector = np.minimum(np.searchsorted(boundaries, position, side="right"), 5)
    prior_boundary = np.where(sector == 0, 0., boundaries[np.maximum(sector - 1, 0)])
    wanted = position - prior_boundary
    following = (sector + 1) % 6
    low = np.zeros(len(flat), dtype=np.float64)
    high = np.ones(len(flat), dtype=np.float64)
    origin = 30. + 60. * sector
    destination = origin + np.asarray(settings.radial_hue_offset)[sector]
    gap = gaps[sector]
    left = matrices[sector]
    delta = matrices[following] - left

    for _ in range(25):
        fraction = .5 * (low + high)
        angle = np.deg2rad(origin + 60. * fraction)
        unit = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        matrix = left + fraction[:, None, None] * delta
        ray = np.einsum("nij,nj->ni", matrix, unit)
        relative = np.rad2deg(np.arctan2(ray[:, 1], ray[:, 0])) - destination
        relative = (np.remainder(relative - .5 * gap + 180., 360.)
                    + .5 * gap - 180.)
        below = relative < wanted
        low = np.where(below, fraction, low)
        high = np.where(below, high, fraction)

    fraction = .5 * (low + high)
    matrix = left + fraction[:, None, None] * delta
    determinant = (matrix[:, 0, 0] * matrix[:, 1, 1]
                   - matrix[:, 0, 1] * matrix[:, 1, 0])
    adjusted = np.empty_like(opponent)
    adjusted[:, 0] = (matrix[:, 1, 1] * opponent[:, 0]
                      - matrix[:, 0, 1] * opponent[:, 1]) / determinant
    adjusted[:, 1] = (-matrix[:, 1, 0] * opponent[:, 0]
                      + matrix[:, 0, 0] * opponent[:, 1]) / determinant
    # Undoing the matrix recovers source a/b up to the same gain as J_A.
    weight = _exposure_weight(flat[:, 0], adjusted, settings.exposure_half_saturation)
    hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
    gain = np.exp2(-weight * hue_stops)
    output = np.empty_like(flat)
    output[:, 0] = flat[:, 0] * gain
    output[:, 1:] = adjusted * gain[:, None]
    output[neutral] = flat[neutral]
    return output.reshape(shape)


def apply_state(state, settings, *, invert=False):
    """Apply the DCTL Warp to a J/a/b triple or an array of triples."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    values = np.asarray(state, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Warp6 state must contain finite J/a/b triples")
    if not settings.active:
        return values.copy()
    if not certificate(settings):
        raise ValueError("Warp6 settings must define a certified invertible transform")
    matrices = np.stack([anchor_matrix(settings, index) for index in range(6)])
    stops = np.asarray(settings.exposure_stops)
    if not invert:
        return _forward_state(values, matrices, stops, settings.exposure_half_saturation)

    return _inverse_state_batch(values, settings, matrices, stops)


def project(settings, *, active_field=None, active_index=None, requested=None):
    """Certify evaluated frames and project interactive handles in RNA precision."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    if active_field is None and active_index is None and requested is None:
        if certificate(settings):
            return settings

        def toward_identity(amount):
            return replace(settings, **{
                name: _mix(settings.field(name), (0.,) * 6, amount)
                for name in FIELD_RANGES if name != "exposure_stops"
            })

        # Identity shape and any allowed exposure row always pass.
        return _first_certified(toward_identity)
    if active_field not in FIELD_RANGES or requested is None:
        raise ValueError("Unknown active Warp6 control")
    return _author_edit(settings, active_index, (active_field,), (requested,))


def project_pair(settings, *, active_fields, active_index, requested, target_for_spoke=None):
    """Project a two-axis gesture from its original geometry.

    For a dragged diamond, target_for_spoke(spread, hue) returns the raw
    perpendicular values needed at that trial spoke to reach the same pointer.
    Scalar entry and numeric pairs specify control values directly.
    """
    fields = tuple(active_fields)
    if (len(fields) != 2 or len(set(fields)) != 2
            or any(field not in FIELD_RANGES for field in fields)):
        raise ValueError("Warp6 pair edits require two distinct Warp fields")
    return _author_edit(settings, active_index, fields, tuple(requested), target_for_spoke)


def _set_anchor(settings, index, edits):
    return replace(settings, **{
        name: settings.field(name)[:index] + (value,) + settings.field(name)[index + 1:]
        for name, value in edits.items()
    })


def _edge_valid(settings, sector, initial_gaps):
    left, right = sector, (sector + 1) % 6
    # Continue on the original winding branch. Reducing a negative gap modulo
    # 360 would mistake an overtaken neighbor for one almost a full turn away.
    gap = initial_gaps[sector] + settings.radial_hue_offset[right] - settings.radial_hue_offset[left]
    return 0. < gap < 360. and _certified_sector(settings, sector)


def _first_feasible(probe, *, samples=12):
    """Find the first sampled feasible bracket on a bounded assistance ray."""
    for step in range(1, samples + 1):
        high = step / samples
        found = probe(high)
        if found is not None:
            low = (step - 1) / samples
            for _ in range(10):
                middle = .5 * (low + high)
                trial = probe(middle)
                if trial is None:
                    low = middle
                else:
                    high, found = middle, trial
            return found
    return None


def _push_hues(candidate, index, direction, gap_origins):
    """Only a failed front edge authorizes pushing its next radial hue."""
    if direction == 0:
        return None
    current = index
    for _ in range(5):
        neighbor = (current + direction) % 6
        edge = current if direction > 0 else neighbor
        if _edge_valid(candidate, edge, gap_origins):
            break
        hue = candidate.radial_hue_offset[neighbor]
        bound = 180. if direction > 0 else -180.
        # Beyond a quarter turn from its own tangent, the neighbor would
        # itself fold. Lift its tangent onto the same angular branch as hue.
        tangent = candidate.perpendicular_hue_offset[neighbor]
        tangent = hue + (tangent - hue + 180.) % 360. - 180.
        travel = max(0., min(direction * (bound - hue),
                             90. + direction * (tangent - hue)))
        if travel == 0.:
            return None

        def open_edge(amount):
            moved = _set_anchor(candidate, neighbor, {
                "radial_hue_offset": hue + direction * travel * amount,
            })
            return moved if _edge_valid(moved, edge, gap_origins) else None

        moved = _first_feasible(open_edge)
        if moved is None:
            return None
        candidate, current = moved, neighbor
    return candidate if certificate(candidate) else None


def _author_edit(settings, index, fields, values, target_for_spoke=None):
    if (not isinstance(settings, Warp6Settings) or type(index) is not int or index not in range(6)
            or len(fields) != len(values) or not all(math.isfinite(value) for value in values)):
        raise ValueError("Warp6 authoring requires finite values and a valid anchor")
    base = project(settings)
    start = tuple(base.field(field)[index] for field in fields)
    limits = tuple(FIELD_RANGES[field] for field in fields)

    def bounded(values):
        return tuple(min(high, max(low, value)) for value, (low, high) in zip(values, limits))

    wanted = bounded(values)
    direct = _set_anchor(base, index, dict(zip(fields, wanted)))
    if certificate(direct) and (target_for_spoke is None or wanted == values):
        return direct
    radial_spread = base.radial_spread[index]
    radial_hue = base.radial_hue_offset[index]
    gaps = _radial_gaps(base)
    gap_origins = tuple(gap - base.radial_hue_offset[(i + 1) % 6] + base.radial_hue_offset[i]
                        for i, gap in enumerate(gaps))

    # When a diamond cannot reach the pointer exactly, compare feasible
    # handles in the plane. The common half-length and rotation cancel from
    # the distance between the requested and stored tangent vectors.
    def distance(candidate):
        if target_for_spoke is not None:
            spread, hue = target_for_spoke(candidate.radial_spread[index],
                                           candidate.radial_hue_offset[index])
            needed = 1. + .01 * spread
            actual = 1. + .01 * candidate.perpendicular_spread[index]
            half_angle = .5 * _DEG * (hue - candidate.perpendicular_hue_offset[index])
            return (actual - needed) ** 2 + 4. * actual * needed * math.sin(half_angle) ** 2
        return sum(((candidate.field(field)[index] - value) / (high - low)) ** 2
                   for field, value, (low, high) in zip(fields, wanted, limits))

    closest = base
    smallest_error = distance(base)

    def remember(candidate):
        nonlocal closest, smallest_error
        error = distance(candidate)
        if error < smallest_error:
            closest, smallest_error = candidate, error

    def solve(target, pointer=None):
        candidate = _set_anchor(base, index, dict(zip(fields, target)))
        if certificate(candidate):
            if pointer is None or target == values:
                return candidate
            remember(candidate)
        radial_delta = candidate.radial_hue_offset[index] - radial_hue
        tangent_delta = candidate.perpendicular_hue_offset[index] - base.perpendicular_hue_offset[index]
        turn = radial_delta or tangent_delta
        direction = (turn > 0.) - (turn < 0.)
        if not all(field.startswith("perpendicular_") for field in fields):
            return _push_hues(candidate, index, direction, gap_origins)

        def assisted(spread, hue, allow_push):
            edits = dict(zip(fields, target))
            exact = True
            if pointer is not None:
                needed = tuple(pointer(spread, hue))
                clipped = bounded(needed)
                edits.update(zip(fields, clipped))
                exact = needed == clipped
            edits.update(radial_spread=spread, radial_hue_offset=hue)
            trial = _set_anchor(base, index, edits)
            if not certificate(trial):
                if not allow_push:
                    return None
                # The two diamonds can need opposite midpoint motion for
                # the same tangent edit. Follow the actual radial motion.
                push_direction = (hue > radial_hue) - (hue < radial_hue)
                back = (index - 1) % 6 if push_direction > 0 else index
                if not _edge_valid(trial, back, gap_origins):
                    return None
                trial = _push_hues(trial, index, push_direction, gap_origins)
                if trial is None:
                    return None
            if not exact:
                remember(trial)
                return None
            return trial

        # A numeric tangent edit can turn the spoke toward its requested hue.
        # A chart target instead constrains the endpoint of the diamond, so
        # either sign of spoke rotation may move the midpoint toward it.
        hue_bound = 180. if direction > 0 else -180.
        turn_limit = min(abs(turn), abs(hue_bound - radial_hue))
        turns = [direction * turn_limit] if turn_limit else []
        if pointer is not None and turns:
            for bound in (-180., 180.):
                delta = bound - radial_hue
                if delta and delta not in turns:
                    turns.append(delta)
        motions = [(0., dh) for dh in turns]
        for limit in (150., -100.):
            resize = limit - radial_spread
            if resize:
                motions.append((resize, 0.))
                motions.extend((resize, dh) for dh in turns)
        for allow_push in (False, True):
            best = None
            best_cost = math.inf
            for ds, dh in motions:
                if allow_push and not dh:
                    continue

                def probe(amount):
                    return assisted(radial_spread + ds * amount,
                                    radial_hue + dh * amount, allow_push)

                trial = _first_feasible(probe)
                if trial is not None:
                    cost = ((trial.radial_spread[index] - radial_spread) / 250.) ** 2
                    cost += ((trial.radial_hue_offset[index] - radial_hue) / 180.) ** 2
                    if cost < best_cost:
                        best, best_cost = trial, cost
            if best is not None:
                return best
        return None

    accepted = solve(wanted, target_for_spoke)
    if accepted is not None:
        return accepted

    # Follow safe motion at a hard limit. Try the full spread first so a
    # blocked hue cannot freeze the size of a dragged handle (and vice versa).
    paths = [start]
    if len(fields) == 2:
        paths.extend(((wanted[0], start[1]), (start[0], wanted[1])))
    for end in paths:
        final = solve(end)
        if final is None:
            continue
        if end == wanted:
            remember(final)
            continue
        low, high = 0., 1.
        for _ in range(11):
            fraction = (low + high) * .5
            target = tuple(a + fraction * (b - a) for a, b in zip(end, wanted))
            trial = solve(target)
            if trial is None:
                high = fraction
            else:
                low, final = fraction, trial
        remember(final)
    return closest
