"""Continuous PG chart studies with independent choices of landmarks and Warp response."""
from dataclasses import dataclass
from functools import cached_property, partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_knots, alt_tone, alt_toning, ap1_guard, b02_color, b02_tone, chart
from . import control_density, f9_model, jmh_density, linear, ok_jmh, ok_model, pg01_model as cam, pg01_spec
from . import pg012_model as jmh, pg012_spec as spec, pg013_spec, warp_kernels, warp_pipeline


LABELS = {"cam": "PG 0.1.2 modCAM16", "jmh": "PG 0.1.2 JMh"}
VARIANTS = LABELS | {"pg013": pg013_spec.MODEL}
WARP_HK = pg013_spec.WARP_HK
LOW = "input_low_midtones_ev"
TOE = "toe_lift_ev"
BLACK = "merged_black_level"
PEAKS = (2, 6, 13)
PG = cam.design()
decode = ok_model.decode


@dataclass(frozen=True)
class Design(ok_model.Design):
    # Keep the historical 14-vector intact for the nit and EV converters.
    black_start: float
    compensated_warp: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.space not in LABELS or not 0. < self.black_start <= self.layout[7]:
            raise ValueError("Expected an increasing Black falloff in a PG chart")
        if self.compensated_warp and self.space != "jmh":
            raise ValueError("PG 0.1.3 requires the signed JMh chart")

    @property
    def variant(self):
        return "pg013" if self.compensated_warp else self.space

    @property
    def key(self):
        return VARIANTS[self.variant]

    @property
    def positions(self):
        return (*self.layout, self.black_start)

    @property
    def compress(self):
        return cam.compress if self.space == "cam" else jmh.compress

    def pack(self, values):
        return ok_model.parameters(self, values)

    def unpack(self, theta, mode):
        return cam.controls(self, theta, mode)

    def mask(self, mode):
        active = super().mask(mode)
        active[alt_tone.SHADOW] = False
        return active

    @cached_property
    def sliders(self):
        bounds = self.limits.copy()
        bounds.pop("shadow_contrast")
        lo, hi = bounds.pop(LOW)
        bounds[TOE] = (-hi, -lo)
        return bounds


def design(space, positions=None):
    compensated = space == "pg013"
    if compensated:
        space = "jmh"
    if positions is None:
        if space == "jmh":
            positions = (*jmh.design().layout, spec.BLACK_START)
        else:
            values = list(ok_model.fixed_layout("cam"))
            values[7] = pg01_spec.neutral(spec.nits(spec.BLACK_ENDPOINT))
            positions = (*values, pg01_spec.neutral(spec.nits(spec.BLACK_START)))
    if len(positions) != 15:
        raise ValueError("Expected fifteen positions")
    return Design(space, tuple(map(float, positions[:14])), float(positions[14]), compensated)


def parameters(d, settings):
    if set(settings) - d.sliders.keys():
        raise ValueError(f"Unknown {d.key} control")
    values = dict(settings)
    if TOE in values:
        toe = values.pop(TOE)
        if isinstance(toe, bool):
            raise ValueError("Expected Toe Lift in EV")
        values[LOW] = -toe
    return d.pack(values)


def controls(d, theta, mode):
    physical = d.unpack(theta, mode)
    values = physical["grade"] | (physical["output"] or {})
    values[TOE] = -values.pop(LOW)
    if set(values) != set(spec.GRADE_NAMES if mode == "xyz" else d.sliders):
        raise ValueError("Unexpected active sliders")
    for name, value in values.items():
        lo, hi = d.sliders[name]
        if not lo - 1.e-9 <= value <= hi + 1.e-9:
            raise ValueError(f"Out of range {name}")
        values[name] = min(hi, max(lo, value))
    return values


def curve(d, theta, target):
    return jmh.prepare(theta, target, neutral=partial(ok_model.neutral, space=d.space))


def endpoint(start, end, level):
    return start + (end - start) * level / (end * (1. - math.sqrt(spec.MIN_SLOPE)))


def prepare_stage(d, theta, positions=None):
    v = jnp.asarray(d.positions if positions is None else positions)
    knots = alt_order_knots.knots(ok_model._locations(v))
    spline = curve(d, theta, knots[0])
    a, b = d.regional_indices
    regional = b02_color._Smooth(knots[0].at[-1].set(v[13]), jnp.r_[v[9:13], 1.],
                                 jnp.stack((theta[a], 0., theta[b])))
    effective = f9_model.settings(theta, knots, d)
    level = effective[alt_black.LEVEL]
    support = endpoint(v[14], v[7], level)

    def stage(token, points, *, inverse=False):
        if token == "B":
            j = f9_model.black_j(d, points[..., 0], level, support, 0., inverse=inverse)
            return jnp.concatenate((j[..., None], points[..., 1:]), axis=-1)
        if token == "S":
            return cam._global_saturation(effective, points, v[8], inverse)
        if token == "X":
            # Centered interpolation on both halves avoids float32 midpoint drift.
            turned = ok_model._native_warp(effective, points, inverse, jmh.density)
            if d.space == "cam":
                return control_density.preserve(points[..., 0], points[..., 1:], turned[..., 1:])
            if d.compensated_warp:
                return jmh_density.compensate(points, turned, (WARP_HK, 0.))
            return turned
        if d.space == "cam":
            if token == "T":
                return b02_tone.apply(effective, points, spline, PG.family, inverse=inverse)
            if token == "F":
                return cam._regional_saturation(points, regional, inverse)
            if token == "N":
                return f9_model.toning(PG.base, effective, points, knots, inverse=inverse)
        else:
            if token == "T":
                return ok_model._native_tone(points, spline, inverse)
            if token == "F":
                stops = b02_color.amount(jnp.abs(points[..., 0]), regional)
                gain = jnp.exp2(-stops if inverse else stops)
                return jnp.concatenate((points[..., :1], points[..., 1:] * gain[..., None]), axis=-1)
            if token == "N":
                return alt_toning.apply(("tint-smooth", "tint-linear-tail"), effective, points,
                                        inverse=inverse, knots=knots[1])
        if token == "E":
            return warp_kernels.apply(token, effective, points, d.choice, inverse=inverse)
        raise ValueError(token)

    return stage


def grade(theta, scene, *, design, positions=None, inverse=False, display=False, gamut="ap1", trace=None):
    if inverse and display:
        raise ValueError("Output is forward only")
    theta = jnp.asarray(theta)
    step = prepare_stage(design, theta, positions)
    rgb = scene if inverse else scene @ linear.ap1_matrix(theta, design.linear_axes).T
    use_cam = design.space == "cam"
    points = chart.enter(rgb) if use_cam else ok_jmh.enter(rgb)
    for token in reversed(design.order) if inverse else design.order:
        if trace is not None:
            trace[token] = points
        points = step(token, points, inverse=inverse)
    if display:
        points = design.compress(points, theta[cam.KNEE], theta[cam.DENSITY], theta[cam.STRENGTH], gamut)
    rgb = ap1_guard.decode(chart.close(points)) if use_cam else ok_jmh.leave(points)
    return warp_pipeline.undo_linear(theta, rgb, design.linear_axes) if inverse else rgb


@partial(jax.jit, static_argnames=("design", "inverse", "display", "gamut"))
def _render(theta, rgb, *, design, inverse, display, gamut):
    return grade(theta, rgb, design=design, inverse=inverse, display=display, gamut=gamut)


def evaluate_ap1(d, scene, settings, *, inverse=False, gamut=None):
    """Replay a named physical Grade, with optional forward-only Output."""
    rgb = np.asarray(scene, dtype=float)
    if rgb.shape[-1:] != (3,) or not np.isfinite(rgb).all() or not jax.config.x64_enabled:
        raise ValueError("Expected finite AP1 triples with JAX_ENABLE_X64=1")
    if gamut is not None and gamut not in ap1_guard.GAMUTS:
        raise ValueError("Unknown Output gamut")
    theta = parameters(d, settings)
    if inverse and np.linalg.matrix_rank(np.asarray(linear.ap1_matrix(theta, d.linear_axes))) != 3:
        raise ValueError("Singular Linear")
    result = np.asarray(_render(theta, rgb, design=d, inverse=inverse, display=gamut is not None,
                                gamut=gamut or "ap1"))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite evaluated Grade")
    return result
