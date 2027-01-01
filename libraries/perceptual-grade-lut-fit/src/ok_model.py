"""PG 0.1 chart study. Keep the product model and its frozen landmarks independent."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from numbers import Real

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_knots, alt_tone, alt_toning, b02_color, b02_tone, b22_capacity, f9_model
from . import full, linear, ok_jmh, ok_space, pg01_model as pg, pg01_reference, pg01_spec as spec
from . import stages, tone, warp, warp_kernels, warp_pipeline
from .pg01_model import CONTRAST, DENSITY, KNEE, STRENGTH


_PG = pg.design()
_NAMES = {"cam": spec.MODEL, "oklch": "PG 0.1 Oklch", "oklch-plus": "PG 0.1 Oklch+", "jmh": "PG 0.1 JMh"}
_LOW, _HIGH = _PG.input_bounds()
_EV_NAMES = tuple(f"input_{name}_ev" for name in spec.SOURCE_LIMITS)


def neutral(nits, space):
    if space == "jmh":
        return ok_jmh.neutral(nits)
    return 100. * tone._neutral_j(nits) if space == "cam" else ok_space.neutral(nits, space)


def nits(height, space):
    if space == "jmh":
        return ok_jmh.nits(height)
    return tone._nits_from_j(height / 100.) if space == "cam" else ok_space.nits(height, space)


def enter(scene, space):
    return ok_jmh.enter(scene) if space == "jmh" else ok_space.enter(scene, space)


def leave(points, space):
    return ok_jmh.leave(points) if space == "jmh" else ok_space.leave(points, space)


def capacity(hue, light, gamut, space):
    return ok_jmh.capacity(hue, light, gamut) if space == "jmh" else ok_space.capacity(hue, light, gamut, space)


@lru_cache(maxsize=len(_NAMES))
def fixed_layout(space):
    """Match PG's neutral-equivalent light levels, including the four regional fades."""
    if space == "cam":
        return (*spec.TONE_J, *spec.TONING_J[:3], spec.TONING_J[-1], spec.BLACK_ENDPOINT,
                spec.SATURATION_PIVOT, *spec.SATURATION[:4], spec.REGIONAL_PEAK)
    levels = (*spec.TONE_NITS, *spec.TONING_NITS[:3], spec.TONING_NITS[-1],
              spec.nits(spec.BLACK_ENDPOINT), spec.REGIONAL_PEAK_NITS)
    heights = neutral(jnp.asarray(levels), space)
    cam = b02_color.height(jnp.asarray(spec.SATURATION[:4]), spec.REGIONAL_PEAK)
    regional = b02_color.position(neutral(nits(cam, "cam"), space), heights[-1])
    return tuple(map(float, (*heights[:-1], spec.SATURATION_PIVOT, *regional, heights[-1])))


def _locations(layout):
    """Pack the historic knot vector. Its compressed pivot and transition slots are inert."""
    return (*layout[:2], *layout[3:6], _PG.locations[5], layout[7], layout[2], layout[6],
            0., _PG.locations[10])


def _mid_floor(first, space):
    return jnp.maximum(_LOW[1], nits(neutral(first, space) + spec.MIN_TONE_GAP, space))


@dataclass(frozen=True)
class Design:
    space: str
    layout: tuple

    # Reuse PG's exact solver coordinates, travel penalty and hue certificate.
    mask = staticmethod(_PG.mask)
    names = staticmethod(_PG.names)
    certified = staticmethod(_PG.certified)
    warp_values = staticmethod(_PG.warp_values)
    linear_axes = _PG.linear_axes
    regional_indices = _PG.regional_indices
    seed, response_reserve, hue_gap = _PG.seed, _PG.response_reserve, _PG.hue_gap
    order, choice, floor, black = _PG.order, _PG.choice, _PG.floor, _PG.black

    def __post_init__(self):
        a = np.asarray(self.layout)
        if self.space not in _NAMES or a.shape != (14,) or not np.isfinite(a).all():
            raise ValueError("Expected a known grading chart and fourteen finite landmarks")
        if (min(np.diff(np.r_[0., a[:2], 100., a[2]])) < spec.MIN_TONE_GAP - 1.e-10
                or min(np.diff(np.r_[0., a[3:6], 100., a[6]])) <= 0.
                or min(a[7:9]) <= 0. or a[9] < 0. or min(np.diff(np.r_[a[9:13], 1.])) <= 0.
                or a[13] <= 100.):
            raise ValueError("Invalid or unordered chart landmarks")
        if np.any(self.reset[9:12] < _LOW - 1.e-10) or np.any(self.reset[9:12] > _HIGH + 1.e-8):
            raise ValueError("Tone destinations must permit exact reset")

    @property
    def key(self):
        return _NAMES[self.space]

    @property
    def locations(self):
        return _locations(self.layout)

    def fields(self):
        return dict(space=self.space, layout=list(self.layout))

    @cached_property
    def reset(self):
        theta = _PG.reset.copy()
        theta[9:12] = np.asarray(nits(jnp.asarray(self.layout[:3]), self.space))
        return theta

    @cached_property
    def ev_limits(self):
        return np.log2(_LOW / self.reset[9:12]), np.log2(_HIGH / self.reset[9:12])

    @cached_property
    def limits(self):
        limits = spec.LIMITS.copy()
        limits.update(zip(_EV_NAMES, zip(*self.ev_limits, strict=True), strict=True))
        limits["merged_black_level"] = (0., f9_model.maximum(self))
        return limits

    def input_units(self, ev):
        low = _LOW.copy()
        values = np.clip(self.reset[9:12] * np.exp2(ev), low, _HIGH)
        low[1] = float(_mid_floor(values[0], self.space))
        return np.clip(np.log(values / low) / np.log(_HIGH / low), 0., 1.)

    @cached_property
    def origin(self):
        unit = _PG.origin.copy()
        unit[9:12] = self.input_units(np.zeros(3))
        return unit


def design(space, layout=None):
    if space not in _NAMES:
        raise ValueError("Unknown grading chart")
    return Design(space, fixed_layout(space) if layout is None else tuple(map(float, layout)))


def decode(z, active, design):
    """Keep PG's physical nit bounds. Measure the low-midtones gap in this chart."""
    theta = pg.decode(z, active, _PG)
    first = jnp.where(active[9], theta[9], design.reset[9])
    floor = _mid_floor(first, design.space)
    mid = floor * jnp.exp(z[10] * jnp.log(_HIGH[1] / floor))
    inputs = jnp.stack((first, mid, theta[11]))
    return theta.at[9:12].set(jnp.where(active[9:12], inputs, design.reset[9:12]))


def controls(d, theta, mode):
    return pg.controls(d, theta, mode)


def parameters(d, controls=None, *, extra_slots=None):
    """Pack a partial or complete set of physical sliders, using the current layout's limits."""
    edits = {} if controls is None else controls
    indices = pg01_reference._INDEX if not extra_slots else pg01_reference._INDEX | extra_slots
    if set(edits) - indices.keys() or set(edits) - d.limits.keys():
        raise ValueError("Unknown Grade or Output control")
    theta = d.reset.copy()
    for name, value in edits.items():
        low, high = d.limits[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not low - 1.e-10 <= value <= high + 1.e-10:
            raise ValueError(f"{name} must be finite in [{low}, {high}]")
        i = indices[name]
        if name.endswith("_ev"):
            value = d.reset[i] * np.exp2(value)
        elif name.startswith("warp_exposure_stops_"):
            value /= d.choice[1]
        elif name == "merged_black_level":
            value /= f9_model.lift_scale(d)
        theta[i] = value
    first, mid = neutral(jnp.asarray(theta[9:11]), d.space)
    if mid - first < spec.MIN_TONE_GAP - 1.e-10:
        raise ValueError("Insufficient Tone input separation")
    if not d.certified(theta[full.WARP]):
        raise ValueError("Invalid Warp controls or hue order")
    return theta


def compress(points, knee, density, strength, gamut, space):
    """Apply Relative Chroma with the cone boundary of the active space."""
    if space == "cam":
        return pg.compress(points, knee, density, strength, gamut)
    return relative_chroma(points, knee, density, strength, lambda h, j: capacity(h, j, gamut, space))


def relative_chroma(points, knee, density, strength, boundary_at):
    """The study and production evaluator supply the same capacity in different forms."""
    points = jnp.asarray(points, dtype=jnp.float64)
    light, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    b = boundary_at(hue, light)
    start = knee * b
    retained = b22_capacity._shoulder(jnp.maximum(c - start, 0.), (1. - knee) * b)
    u = (1. - strength) * c + strength * jnp.minimum(b, start + retained)
    return move_relative_chroma(points, hue, c, b, start, u, density, 1. - strength, boundary_at)


def move_relative_chroma(points, hue, c, b, start, u, density, zero_gain, boundary_at):
    """Move a mapped radius u along PG's signed Relative Chroma density path."""
    light, ab = points[..., 0], points[..., 1:]
    safe = stages._denominator
    delta = -((c - u) / safe(c + b)) * (b / safe(u + b))
    moved = light * jnp.exp2(4. * density * delta)
    boundary = boundary_at(hue, moved)
    gain = jnp.where(b > 0., (u / safe(c)) * (boundary / safe(b)), zero_gain)
    result = jnp.concatenate((moved[..., None], ab * gain[..., None]), axis=-1)
    result += jax.lax.stop_gradient(jnp.where((u >= c)[..., None], points - result, 0.))
    return jnp.where((c > start)[..., None], result, points)


def _curve(theta, target, space):
    if space == "cam":
        return pg.prepare(theta, target, _PG)
    # Use PG's three independent tangent edits after converting the nits
    # to native lightness. The interval widths set the harmonic weights.
    low, mid, peak = neutral(theta[9:12], space)
    source = jnp.stack((0., low, mid, 100., peak))
    widths = jnp.diff(source)
    rates = jnp.diff(target) / widths
    a, b = widths[:2], widths[1:3]
    inner = 3. * (a + b) / ((a + 2. * b) / rates[:2] + (2. * a + b) / rates[1:3])
    inner = jnp.r_[inner, jnp.sqrt(rates[2] * rates[3])]
    edits = theta[jnp.array([alt_tone.SHADOW, alt_tone.FIT, CONTRAST])]
    return source, target, rates, jnp.r_[rates[0], inner * jnp.exp2(edits), rates[-1]]


def _native_tone(points, curve, inverse):
    """Preserve signed chart rays. At zero L use the limiting gain, even if C is nonzero."""
    height = jnp.abs(points[..., 0])
    value = b02_tone.remap(height, curve, _PG.family, inverse=inverse)
    slope = curve[3][0]
    gain = jnp.where(height > 0., value / stages._denominator(height), 1. / slope if inverse else slope)
    return points * gain[..., None]


def _native_warp(theta, points, inverse, density=warp_kernels.density):
    """Change hue and density at constant L. Density is always sampled in the input hue."""
    turned = warp_kernels.apply("H", theta, points, _PG.choice, inverse=inverse)
    source = turned if inverse else points
    a, b = source[..., 1], source[..., 2]
    hue = jnp.rad2deg(jnp.arctan2(b, jnp.where((a != 0.) | (b != 0.), a, 1.)))
    i, t = warp.sector_fraction(hue)
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    gain = density(warp_kernels.DENSITY[_PG.choice[2]], anchors, i, t)
    ab = turned[..., 1:] * (1. / gain if inverse else gain)[..., None]
    return jnp.concatenate((turned[..., :1], ab), axis=-1)


def _native_regional(points, prepared, inverse):
    height = jnp.abs(points[..., 0])
    stops = b02_color.amount(height, prepared)
    gain = jnp.where(height == 0., 1., jnp.exp2(-stops if inverse else stops))
    return jnp.concatenate((points[..., :1], points[..., 1:] * gain[..., None]), axis=-1)


def grade(theta, scene, *, design, display=False, inverse=False, layout=None, trace=None):
    """Evaluate signed AP1, optionally tracing all fourteen shared positions for placement."""
    if display and inverse:
        raise ValueError("Output is forward only")
    space = design.space
    v = jnp.asarray(design.layout if layout is None else layout)
    knots = alt_order_knots.knots(_locations(v))
    theta = jnp.asarray(theta)
    curve = (design.tone_curve(theta, knots[0]) if hasattr(design, "tone_curve")
             else _curve(theta, knots[0], space))
    regional = b02_color.prepare(theta, curve, _PG.family, _PG.color, levels=jnp.r_[v[9:13], 1.])
    regional = regional._replace(target=regional.target.at[-1].set(v[13]))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "S":
            if hasattr(design, "global_saturation"):
                return design.global_saturation(theta, points, v[8], inverse)
            return pg._global_saturation(theta, points, v[8], inverse)
        if space == "cam":
            if token == "T":
                return b02_tone.apply(theta, points, curve, _PG.family, inverse=inverse)
            if token == "F":
                return pg._regional_saturation(points, regional, inverse)
        else:
            if token == "X":
                return _native_warp(theta, points, inverse, getattr(design, "density", warp_kernels.density))
            if token == "T":
                return _native_tone(points, curve, inverse)
            if token == "F":
                if hasattr(design, "regional_saturation"):
                    return design.regional_saturation(points, regional, inverse)
                return _native_regional(points, regional, inverse)
            if token == "B" and hasattr(design, "black_endpoint"):
                # Preserve the calibrated physical floor while varying its support.
                level = theta[alt_black.LEVEL]
                height = f9_model.black_j(_PG, points[..., 0], level, design.black_endpoint(level),
                                           knots[4][0], inverse=inverse)
                return jnp.concatenate((height[..., None], points[..., 1:]), axis=-1)
            if token == "N":
                if hasattr(design, "tint_curve"):
                    return design.tint_curve(theta, points, knots[1], inverse)
                return alt_toning.apply(("tint-smooth", "tint-linear-tail"), theta, points,
                                        inverse=inverse, knots=knots[1])
        return f9_model.advance(token, theta, points, knots, _PG.base, inverse=inverse)

    if space == "cam":
        # The standard driver packs Black Level itself, so pass the original vector.
        return f9_model.grade(theta, scene, design=_PG, display=display, inverse=inverse, knots=knots, stage=stage)
    theta = f9_model.settings(theta, knots, _PG)
    rgb = jnp.asarray(scene)
    if not inverse:
        rgb = rgb @ linear.ap1_matrix(theta, design.linear_axes).T
    points = enter(rgb, space)
    if trace is not None and not inverse:
        trace.update(linear=rgb, enter=points)
    for token in reversed(design.order) if inverse else design.order:
        # Single-letter keys refer to the same boundary in either direction.
        if trace is not None and inverse:
            trace[token] = points
        if trace is not None and token == "T":
            trace["input"] = points
        points = stage(token, theta, points, knots, design, inverse=inverse)
        if trace is not None and not inverse:
            trace[token] = points
        if trace is not None and token in "TBN":
            trace[{"T": "tone", "B": "black", "N": "toning"}[token]] = points
    if display:
        points = compress(points, theta[KNEE], theta[DENSITY], theta[STRENGTH], "ap1", space)
    rgb = leave(points, space)
    if trace is not None and inverse:
        trace.update(linear=rgb, enter=points)
    return warp_pipeline.undo_linear(theta, rgb, design.linear_axes) if inverse else rgb
