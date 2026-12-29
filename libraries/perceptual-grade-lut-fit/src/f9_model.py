"""F9-044 with independently movable landmarks and reversible curve alternatives.

The optimizer uses the same unit-box coordinates and matched starts as F9-044.
Changing a range rescales that coordinate before the original decoder.  Keep the
Black Level coordinate relative to its bound until placement supplies M and q.
"""
from dataclasses import dataclass, asdict
from functools import cached_property
from hashlib import sha256
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_compression, alt_order_knots, alt_output, alt_tone, alt_tone_checks, alt_toning
from . import balance_model as prior, chart, control_appearance as appearance, control_density, control_landmarks
from . import control_model, control_toning, control_warp_tone as warp, full, linear, stages, tone, warp_kernels, warp_pipeline


LOCATIONS = prior.LOCATIONS
BLACKS = ("current", "quadratic", "rational", "spline")
SHAPES = (.5, 2., 1.)
RANGES = ("linear-exposure", "highlights", "tangent", "shadow-contrast", "follow", "warp-exposure",
          "density", "midpoint-density", "midpoint-hue", "protection", "toning", "contrast",
          "saturation", "slope", "limit")
_ANCHORS = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)
_PROTECTION = full.WARP.stop - 1
_LIMIT = control_density.OUTPUT.start + 3
_NOMINAL_LIFT = alt_black.maximum(alt_order_knots.BLACK, alt_black.DEFAULT, .5)


def _bound(black, floor, m, q):
    if black == "spline":
        # With unit tangents, the minimum occurs halfway through the shorter
        # image interval, where the derivative is (1-b)^2/(1-b/2).
        return m * (1. - (floor + math.sqrt(floor * (floor + 8.))) / 4.)
    if black == "rational":
        return m * (1. - math.sqrt(floor))
    return m * ((1. - floor) / (2. / (1. + q) if black == "current" else 2.))


def maximum(design):
    return _bound(design.black, design.floor, design.locations[6], design.locations[9])


def lift_scale(design):
    """Physical Black Level per unit of the fitter's nominal lift coordinate."""
    return maximum(design) / _NOMINAL_LIFT


def minimum(design, level):
    b = level / design.locations[6]
    if design.black == "spline":
        return (1. - b)**2 / (1. - .5 * b)
    if design.black == "rational":
        return (1. - b)**2
    return 1. - 2. * b / (1. + design.locations[9])


def _slope_scale(z):
    knee = stages.chroma_slope.raw_saturation(.95 * z[appearance.KNEE])
    return max(.9, knee) / max(.45, knee)


def remap(z, source, destination):
    """Transport a fitted point to another box, retaining physical slider values."""
    z = np.asarray(z, dtype=float)
    if source == destination:
        return z.copy()
    a, b = source.transform
    c, d = destination.transform
    result = (a * z + b - d) / c
    scale = _slope_scale(z)
    if ("slope" in source.ranges) != ("slope" in destination.ranges):
        factor = scale if "slope" in source.ranges else 1. / scale
        result[appearance.SLOPE] = .5 + (z[appearance.SLOPE] - .5) * factor
    result[alt_black.LEVEL] *= maximum(source) / maximum(destination)
    return np.clip(result, 0., 1.)


@dataclass(frozen=True)
class Design:
    locations: tuple = LOCATIONS
    black: str = "current"
    floor: float = .1
    shapes: tuple = SHAPES
    ranges: tuple = ()
    ties: tuple = ()

    order = prior.BASELINE.order
    output = prior.BASELINE.output
    choice = prior.BASELINE.choice
    f9 = True
    hue = "rational"
    edits = ()

    def __post_init__(self):
        # The concluding range comparison adds an intermediate value without
        # changing the historical list of isolated range experiments.
        if (self.black not in BLACKS or not 0. < self.floor < 1.
                or set(self.ranges) - set(RANGES) - {"tangent-3"}
                or {"tangent", "tangent-3"}.issubset(self.ranges)):
            raise ValueError("Unknown F9 curve, safety floor or slider range")
        for name in ("ranges", "ties"):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))
        object.__setattr__(self, "floor", float(self.floor))
        object.__setattr__(self, "shapes", tuple(map(float, self.shapes)))
        if (len(self.shapes) != 3 or not np.isfinite(self.shapes).all()
                or self.shapes[0] < .5 or self.shapes[1] < 1. or self.shapes[2] <= 0.):
            raise ValueError("Invalid Toning, tangent or Compression shape")
        a, b, x, y, z, transition, m, peak, high, q, pivot = map(float, self.locations)
        if self.black != "current":
            q = 0.
        positions = (a, b, x, y, z, transition, m, peak, high, q, pivot)
        if (not np.isfinite(positions).all() or not 1. <= transition <= 100. or not m > 0.
                or not 0. <= q < 1. or not 0. < pivot < 1.
                or min(np.diff((0., x, y, z, 100., high))) < .1 - 1.e-9
                or min(np.diff((0., a, b, 100., peak))) < .1 - 1.e-9):
            raise ValueError("Invalid or unordered F9 positions")
        reset = control_toning.nits([a, b, peak])
        upper = [*tone.UPPER[:2], 40000. if "highlights" in self.ranges else 10000.]
        if np.any(reset < tone.LOWER[:3] - 1.e-9) or np.any(reset > np.array(upper) + 1.e-8):
            raise ValueError("F9 Tone destinations must allow exact neutral reset")
        object.__setattr__(self, "locations", positions)

    @cached_property
    def key(self):
        if self == BASELINE:
            return "f9-044"
        return "f9-" + self.black + "-" + sha256(repr(self).encode()).hexdigest()[:16]

    def fields(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def read(cls, fields):
        d = cls(**fields)
        if d.fields() != fields:
            raise ValueError("Noncanonical F9 design")
        return d

    def names(self):
        return prior.BASELINE.names()

    def mask(self, mode):
        return prior.BASELINE.mask(mode)

    @cached_property
    def transform(self):
        scale = np.ones_like(prior.BASELINE.origin)
        offset = np.zeros_like(scale)
        centered = {
            "linear-exposure": (0, 8. / 6.), "tangent": (alt_tone.FIT, 2.),
            "tangent-3": (alt_tone.FIT, 1.5),
            "shadow-contrast": (alt_tone.SHADOW, 2.), "follow": (appearance.FOLLOW, 2.),
            "warp-exposure": (_ANCHORS[:, 0], 2.), "midpoint-density": (_ANCHORS[:, 3], 2.),
            "midpoint-hue": (_ANCHORS[:, 4], 95. / 90.), "toning": (alt_toning.PAIRS, 1.5),
            "saturation": (appearance.PIVOT, 1.5),
        }
        for key in self.ranges:
            if key in centered:
                index, value = centered[key]
                scale[index], offset[index] = value, .5 * (1. - value)
            elif key == "highlights":
                scale[11] = np.log(40000. / tone.LOWER[2]) / np.log(tone.UPPER[2] / tone.LOWER[2])
            elif key == "density":
                scale[_ANCHORS[:, 1]] = 345. / 245.
            elif key == "protection":
                scale[_PROTECTION], offset[_PROTECTION] = 1.975 / .95, -.025 / .95
            elif key == "contrast":
                scale[appearance.CONTRAST] = 7.9 / 3.9
            elif key == "limit":
                scale[_LIMIT] = 2.
            # The coupled Slope bound is evaluated after the Knee is decoded.
        return scale, offset

    @cached_property
    def reset(self):
        theta = prior.BASELINE.reset.copy()
        theta[9:12] = control_toning.nits([self.locations[i] for i in (0, 1, 7)])
        return theta

    @cached_property
    def origin(self):
        if self == BASELINE:
            return prior.BASELINE.origin.copy()
        z = remap(prior.BASELINE.origin, BASELINE, self)
        low = tone.LOWER[:3].copy()
        low[1] = max(low[1], np.nextafter(self.reset[9], np.inf))
        upper = tone.UPPER[:3].copy()
        if "highlights" in self.ranges:
            upper[2] = 40000.
        z[9:12] = np.clip(np.log(self.reset[9:12] / low) / np.log(upper / low), 0., 1.)
        return z

    def start(self, mode, point):
        z = prior.BASELINE.start(mode, point)
        if self == BASELINE:
            return z
        # Reinterpolate the original four tint pairs directly. Interpolating
        # from a previous five-pair fit would move a matched initial setting.
        if self.locations != LOCATIONS:
            old = control_landmarks.PREVIOUS.start(mode, point)
            grid = [*self.locations[2:5], 100., control_landmarks.PEAK]
            for src, dst in zip(control_landmarks.COLOR.T, alt_toning.PAIRS.T, strict=True):
                z[dst] = np.interp(grid, control_toning.GRID[::2], np.r_[.5, old[src]])
                z[dst[-1]] = np.interp(self.locations[8], [0., *grid], np.r_[.5, z[dst]])
        moved = remap(z, BASELINE, self)
        if np.array_equal(z[9:11], prior.BASELINE.origin[9:11]):
            moved[9:11] = self.origin[9:11]
        if z[11] == prior.BASELINE.origin[11]:
            moved[11] = self.origin[11]
        return np.where(self.mask(mode), moved, self.origin)

    def warp_values(self, z):
        scale, offset = self.transform
        low, high = warp.BOUNDS["midpoint"]
        return low + (scale[full.WARP] * np.asarray(z)[full.WARP] + offset[full.WARP]) * (high - low)

    @cached_property
    def warp_bounds(self):
        return self.warp_values(np.zeros_like(self.origin)), self.warp_values(np.ones_like(self.origin))

    def certified(self, values, *, widths=60.):
        low, high = self.warp_bounds
        if not np.all((low - 1.e-12 <= values) & (values <= high + 1.e-12)):
            return False
        rotations = values[2:-1:5]
        gaps = np.mod(widths + np.roll(rotations, -1) - rotations, 360.)
        return bool(gaps.min() >= warp._MIN_GAP and abs(gaps.sum() - 360.) < 1.e-8)


BASELINE = Design()
PARENT = BASELINE


def hits(design, z, mode):
    z = np.asarray(z)
    idx = np.flatnonzero(design.mask(mode) & ((z <= 1.e-6) | (z >= 1. - 1.e-6)))
    return [design.names()[i] for i in idx]


def decode(z, active, design):
    if not design.ranges:
        return prior.decode(z, active, prior.BASELINE)
    scale, offset = design.transform
    unit = jnp.asarray(z)
    theta = prior.decode(unit * scale + offset, active, prior.BASELINE)
    if "slope" in design.ranges:
        k = stages._decode_saturation(theta[appearance.KNEE])
        theta = theta.at[appearance.SLOPE].set((2. * unit[appearance.SLOPE] - 1.) * (.9 / jnp.maximum(.45, k)))
    return theta


def settings(theta, knots, design):
    m, q = knots[3][0], knots[4][0]
    cap = _bound(design.black, design.floor, m, q)
    # Black's negative offsets describe the end of the original F9 vector.
    # New Tone and color controls can follow that vector.
    end = len(prior.BASELINE.reset)
    return (jnp.asarray(theta).at[control_landmarks.TRANSITION].set(knots[2][0])
            .at[end + alt_black.ENDPOINT].set(m).at[end + alt_black.FRACTION].set(q)
            .at[alt_black.LEVEL].set(theta[alt_black.LEVEL] * (cap / _NOMINAL_LIFT)))


def physical(theta, design):
    result = np.array(settings(theta, alt_order_knots.knots(design.locations), design))
    result[_ANCHORS[:, 0]] *= design.choice[1]
    return result


def black_j(design, j, level, endpoint, fraction, *, inverse=False):
    """Evaluate the signed Black Level map or its closed-form inverse."""
    kind = design.black
    b = level / endpoint
    t = jnp.clip(j / endpoint, -1., 1.)
    if kind == "spline":
        # Two rational quadratic segments through (-1,-1), (0,b), (1,1).
        # All three derivatives are one, so the inverse quadratic has the
        # same form on both intervals and reduces to a line at reset.
        right = t >= (b if inverse else 0.)
        start = jnp.where(right, 0., -1.)
        base = jnp.where(right, b, -1.)
        rate = jnp.where(right, 1. - b, 1. + b)
        if inverse:
            y = (t - base) / rate
            h = 1. - 2. * y
            p = h + 2. * rate * y
            root = jnp.sqrt(h**2 + 4. * rate**2 * y * (1. - y))
            # For p < 0 the quadratic coefficient rate-p is positive.
            x = jnp.where(p >= 0., 2. * rate * y / jnp.where(p >= 0., p + root, 1.),
                          (root - p) / (2. * jnp.where(p < 0., rate - p, 1.)))
            result = start + x
        else:
            result = base + rate * warp._rational(t - start, rate, 1., 1.)
        return jnp.where(jnp.abs(j) < endpoint, endpoint * result, j)

    if kind == "current" and inverse:
        return warp_pipeline._undo_black(level, j, (None, None, None, (endpoint,), (fraction, None)), True)
    k = 2. / (1. + fraction) if kind == "current" else 2. - b if kind == "rational" else 2.
    if not inverse:
        negative = (1. + t)**2 * (1. - (2. + k) * t)
        positive = (1. - t)**2
        if kind == "current":
            positive = jnp.where(t < fraction, 1. - k * t, positive / (1. - fraction**2))
        elif kind == "rational":
            positive /= 1. - b * t
        return j + level * jnp.where(t >= 0., positive, negative)

    negative = -warp_pipeline._negative_cubic(jnp.maximum(b - t, 0.), b, k)
    distance = jnp.maximum(t - b, 0.)
    if kind == "rational":
        positive = distance / ((1. - b)**2 + b * distance)
    else:
        d = 1. - 2. * b
        positive = 2. * distance / (d + jnp.sqrt(d**2 + 4. * b * distance))
    return jnp.where(jnp.abs(j) < endpoint, endpoint * jnp.where(t < b, negative, positive), j)


def _power(x, exponent):
    """Keep zero inputs finite, including the derivative with respect to exponent."""
    if isinstance(exponent, (int, float)):
        if exponent in (1., 2., 3., 4.):
            return x if exponent == 1. else x**int(exponent)
        if exponent in (.5, 1.5):
            root = jnp.where(x > 0., jnp.sqrt(stages._denominator(x)), 0.)
            return root if exponent == .5 else x * root
    return jnp.where(x > 0., stages._denominator(x)**exponent, 0.)


def _spline(theta, target, exponent):
    _, source, _ = alt_tone.landmarks_j(warp_pipeline._TONE, theta)
    rates = jnp.diff(target) / jnp.diff(source)
    a, b = rates[:-1], rates[1:]
    scale = _power(jnp.abs((a - b) / (a + b)), exponent)
    inner = warp._harmonic(a, b) * jnp.exp2(theta[alt_tone.FIT] * scale)
    inner = inner.at[0].multiply(jnp.exp2(theta[alt_tone.SHADOW]))
    return source, target, rates, jnp.r_[rates[0], inner, rates[-1]]


def _evaluate(h, source, target, rates, slopes):
    i = jnp.searchsorted(source[1:-1], h, side="right", method="compare_all")
    t = (jnp.where(h > source[-1], source[-1], h) - source[i]) / jnp.diff(source)[i]
    value = warp._rational(t, rates[i], slopes[i], slopes[i + 1])
    return jnp.where(h > source[-1], target[-1] + slopes[-1] * (h - source[-1]),
                     target[i] + jnp.diff(target)[i] * value)


def tone_curve(theta, h, target, exponent):
    return _evaluate(h, *_spline(theta, target, exponent))


def _tone(theta, points, knots, exponent, inverse):
    source, target, rates, slopes = _spline(theta, knots[0], exponent)

    def curve(x):
        return _evaluate(x, source, target, rates, slopes)

    if not inverse:
        toned, e = control_toning.map_brightness(points, curve)
        return appearance.follow(toned, e, theta, "stronger")

    y = control_toning.brightness(points)
    recovered = alt_tone_checks._undo_rational(y, source, target, slopes)
    x = jnp.where(y > target[-1], source[-1] + (y - target[-1]) / rates[-1], recovered)
    black = y == 0.
    x = jnp.where(black, 1., x)
    value, tangent = jax.jvp(curve, (x,), (x,))
    e = jnp.where(black, 1., tangent / value)
    toned = appearance.follow(points, e, theta, "stronger", inverse=True)
    gain = tone.ray_gain(toned[..., 0], tone.HK * stages._chroma(toned[..., 1:]), x, black)
    return toned * gain[..., None]


def toning(design, theta, points, knots, *, inverse=False, shapes=None):
    if shapes is None and design.shapes[0] == .5:
        return warp_pipeline.advance("N", theta, points, knots, f9=True, inverse=inverse)
    exponent = (design.shapes if shapes is None else shapes)[0]
    levels = _power(knots[1], exponent)
    height = _power(jnp.abs(points[..., 0]), exponent)
    u = (height[..., None] - levels[:-1]) / jnp.diff(levels)
    t = jnp.clip(u, 0., 1.)
    t = t.at[..., 0].set(t[..., 0]**2 * (3. - 2. * t[..., 0]))
    t = t.at[..., -1].set(jnp.maximum(u[..., -1], 0.))
    pairs = chart._opponent_scale(theta[alt_toning.PAIRS], inverse=True)
    shift = t @ jnp.diff(jnp.concatenate((jnp.zeros((1, 2)), pairs)), axis=0)
    ab = chart._opponent_scale(points[..., 1:], inverse=True)
    moved = chart._opponent_scale(ab - shift if inverse else ab + shift, inverse=False)
    return jnp.concatenate((points[..., :1], moved), axis=-1)


def compress(design, theta, points, knots, *, inverse=False, shapes=None):
    if shapes is None and design.shapes[2] == 1.:
        return warp_pipeline.advance("C", theta, points, knots, f9=True, inverse=inverse)
    shadow = knots[2][0]
    shape = (design.shapes if shapes is None else shapes)[2]

    def root(p, rate=0.):
        # F(j) - rate*j = p. The positive root below A is continuous at
        # shape = 1-rate, including the case of a vanishing quadratic term.
        g = 1. - rate
        low = p < g * shadow
        v = jnp.where(low, p, 0.)
        disc = jnp.sqrt(v**2 + 4. * shape * shadow * (g * shadow - v))
        return jnp.where(low, 2. * shape * shadow**2 / (2. * shape * shadow - v + disc), p / g)

    ja, ab = points[..., 0], points[..., 1:]
    strength, position, slope = theta[appearance.STRENGTH:appearance.SLOPE + 1]
    knee = stages._decode_saturation(position)
    height, c = jnp.abs(ja), stages._chroma(ab)
    active = c > knee * height
    interior = active & (height > 0.)
    level = jnp.where(interior, height, shadow)
    axis = level - shape * jnp.maximum(shadow - level, 0.)**2 / level
    join = root(axis - slope * c, slope * knee)
    start = knee * jnp.where(interior, join, height)
    x = jnp.where(active, c - start, 0.)
    ratio = alt_compression._gain("comp-soft", x, strength, inverse)
    shift = slope * x * (ratio - 1.)
    mapped = root(axis + shift)
    mapped += jax.lax.stop_gradient(jnp.where(shift == 0., level - mapped, 0.))
    j = jnp.where(interior, jnp.sign(ja) * mapped, ja)
    gain = ratio + (1. - ratio) * start / stages._denominator(c)
    return jnp.concatenate((j[..., None], ab * gain[..., None]), axis=-1)


def advance(token, theta, points, knots, design, choice=None, *, inverse=False, shapes=None):
    """Apply one stage with effective settings from settings()."""
    with jax.named_scope("pg_" + token):
        if token in ("X", "E"):
            return warp_kernels.apply(token, theta, points, design.choice, inverse=inverse)
        if token == "B":
            j = black_j(design, points[..., 0], theta[alt_black.LEVEL], knots[3][0], knots[4][0],
                        inverse=inverse)
            return jnp.concatenate((j[..., None], points[..., 1:]), axis=-1)
        if token == "T" and (shapes is not None or design.shapes[1] != 2.):
            return _tone(theta, points, knots, (design.shapes if shapes is None else shapes)[1], inverse)
        if token == "N":
            return toning(design, theta, points, knots, inverse=inverse, shapes=shapes)
        if token == "C":
            return compress(design, theta, points, knots, inverse=inverse, shapes=shapes)
        return warp_pipeline.advance(token, theta, points, knots, f9=True, inverse=inverse)


def grade(theta, scene, *, design, display=False, inverse=False, knots=None, shapes=None, tone_stage=None,
          color_stage=None, stage=None):
    if display and inverse:
        raise ValueError("Node Output has no unique inverse")
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    with jax.named_scope("pg_BlackSettings"):
        theta = settings(theta, knots, design)
    axes = getattr(design, "linear_axes", linear.DEFAULT_AXES)
    with jax.named_scope("pg_Enter"):
        points = chart.enter(scene) if inverse else control_model.enter(theta, scene, axes)
    for token in reversed(design.order) if inverse else design.order:
        if stage is not None:
            points = stage(token, theta, points, knots, design, inverse=inverse)
        elif token == "T" and tone_stage is not None:
            points = tone_stage(theta, points, inverse=inverse)
        elif token == "F" and color_stage is not None:
            points = color_stage(theta, points, inverse=inverse)
        else:
            points = advance(token, theta, points, knots, design, inverse=inverse, shapes=shapes)
    with jax.named_scope("pg_Output"):
        if display and getattr(design, "node_output", False):
            points = design.finish_chart(theta, points, knots)
        elif display:
            return alt_output.apply(design.output, theta, points)
        rgb = stages.output(chart.close(points), theta[control_density.OUTPUT], limit_to_gamut=False)
    if inverse:
        with jax.named_scope("pg_Linear"):
            return warp_pipeline.undo_linear(theta, rgb, axes)
    return rgb


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, shapes=shapes)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class backend:
    """Bind the solver's host Warp certificate to the active slider domain."""
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
