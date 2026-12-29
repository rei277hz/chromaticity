"""White Contrast on the Precision family, shared by the study and PG 0.1."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from . import alt_order_knots, b02_color, b02_model, b02_tone, b26_model, b26_opendrt
from . import control_landmarks, control_model, f9_model, linear, metric
from .b26_model import controls, decode


# This is the original B02 White Contrast slot. Precision leaves it inactive.
CONTRAST = b02_model._BASE


@dataclass(frozen=True)
class Design(b26_model.Design):
    white_contrast: bool = True

    def __post_init__(self):
        super().__post_init__()
        if (self.white_contrast is not True or self.law != "precision"
                or abs(self.locations[7] - control_landmarks.neutral(1000.)) > 1.e-11):
            raise ValueError("Expected B26 Precision with White Contrast and 1,000-nit Tone")

    @property
    def key(self):
        return super().key + "-white"

    def fields(self):
        return dict(super().fields(), white_contrast=True)

    def mask(self, mode):
        active = super().mask(mode)
        active[CONTRAST] = True
        return active

    def names(self):
        names = list(super().names())
        names[CONTRAST] = "white_contrast"
        return tuple(names)


def prepare(theta, target, d):
    """Use B02's ±3-stop control on the existing T17 geometric tangent."""
    x, y, rates, slopes = b26_model.prepare(theta, target, d)
    return x, y, rates, slopes.at[3].multiply(jnp.exp2(theta[CONTRAST]))


def prepare_stage(theta, knots, design):
    curve = prepare(theta, knots[0], design)
    color = b02_color.prepare(theta, curve, design.family, design.color, levels=design.saturation)
    color = color._replace(target=color.target.at[-1].set(design.regional_peak))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, design.family, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, color), inverse=inverse)

    return stage


def grade(theta, scene, *, design, display=False, inverse=False):
    knots = alt_order_knots.knots(design.locations)
    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots,
                          stage=prepare_stage(theta, knots, design))


def output(theta, scene, *, design):
    return grade(theta, scene, design=design, display=True)


def predict(theta, scene, *, mode, design):
    if mode == "xyz":
        return control_model.score_rgb(grade(theta, scene, design=design), mode)
    if mode != "aces":
        raise ValueError("Unknown chart mode")
    display = b26_opendrt.display_linear(output(theta, scene, design=design))
    return display @ linear.REC709_TO_XYZ_D65.T, metric.ucs(display)


render = jax.jit(predict, static_argnames=("mode", "design"))
render_ap1 = jax.jit(output, static_argnames=("design",))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
