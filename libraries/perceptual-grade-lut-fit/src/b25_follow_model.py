"""B25 experiment replacing the regional saturation controls with A02 Follow."""
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp

from . import alt_order_knots, b02_model, b15_model, b25_model, control_appearance, control_model
from . import control_toning, f9_model, stages, tone
from .b25_model import DENSITY, KNEE, OUTPUT, STRENGTH, controls


FOLLOW = control_appearance.FOLLOW
HIGHLIGHT = -2
LAW = "stronger"


@dataclass(frozen=True)
class Design(b25_model.Design):
    follow: str = LAW

    # Apply Tone and Follow together so each direction needs only one
    # spline lookup. Their order is Tone, Follow, Black, Toning, Saturation.
    order = "XTBNSE"

    def __post_init__(self):
        super().__post_init__()
        if self.follow != LAW:
            raise ValueError("Expected the native A02 Follow law")

    @property
    def key(self):
        return "B25-T17-Follow-half-power-shared-ray"

    def fields(self):
        return dict(super().fields(), follow=self.follow)

    def mask(self, mode):
        active = super().mask(mode)
        active[FOLLOW] = True
        active[HIGHLIGHT] = False
        return active

    def names(self):
        names = list(super().names())
        names[FOLLOW] = "color_follows_contrast"
        return tuple(names)

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        return theta.at[FOLLOW].set(jnp.where(active[FOLLOW], 2. * z[FOLLOW] - 1., 0.))


def design_from(parent):
    return Design(**asdict(parent))


def design():
    return design_from(b25_model.design())


decode = b25_model.decode


def prepare(theta, *, design, knots=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    return b15_model.prepare(theta, knots[0], design.variant, design.shadow_j)


def _elasticity(x, prepared):
    black = x == 0.
    h = jnp.where(black, 1., x)
    y, tangent = jax.jvp(lambda v: b15_model.remap(v, prepared), (h,), (h,))
    return jnp.where(black, 1., tangent / y)


def _input_height_and_elasticity(output_h, prepared):
    x = b15_model.remap(output_h, prepared, inverse=True)
    return x, _elasticity(x, prepared)


def follow_gain_at_output(output_h, theta, prepared):
    """Return the C/|J_A| multiplier at the actual post-Tone H–K magnitude."""
    _, e = _input_height_and_elasticity(jnp.asarray(output_h), prepared)
    return control_appearance.follow_gain(e, theta, LAW)


def apply_follow(points, theta, prepared, *, inverse=False):
    """Adjust saturation on a post-Tone chart ray at fixed signed H–K brightness."""
    _, e = _input_height_and_elasticity(control_toning.brightness(points), prepared)
    return control_appearance.follow(points, e, theta, LAW, inverse=inverse)


def apply_tone_follow(theta, points, prepared, *, inverse=False):
    if inverse:
        y = control_toning.brightness(points)
        x, e = _input_height_and_elasticity(y, prepared)
        toned = control_appearance.follow(points, e, theta, LAW, inverse=True)
        gain = tone.ray_gain(toned[..., 0], tone.HK * stages._chroma(toned[..., 1:]), x, y == 0.)
        return toned * gain[..., None]

    toned, e = control_toning.map_brightness(points, lambda x: b15_model.remap(x, prepared))
    return control_appearance.follow(toned, e, theta, LAW)


def grade(theta, scene, *, design, inverse=False, display=False, knots=None, shapes=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, design=design, knots=knots)

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return apply_tone_follow(theta, points, curve, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, inverse=inverse)

    return f9_model.grade(theta, scene, design=design, inverse=inverse, display=display,
                          knots=knots, stage=stage)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, shapes=shapes)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
    grade = staticmethod(grade)


Placement = Backend
