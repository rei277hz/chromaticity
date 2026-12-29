"""B01, the integrated Tone backend with independent continuous landmarks."""
from dataclasses import dataclass, replace
from functools import partial

import jax

from . import alt_order_knots, b01_tone, control_model, f9_model
from .a02_highlights import A02_1000
from .f9_model import decode, physical


FIXED = replace(A02_1000, ties=())
FIXED_CODE = "B01-Fixed"
CONTINUOUS_CODE = "B01-Continuous"


def prepare(theta, knots):
    return b01_tone.prepare(theta, knots[0])


def advance(token, theta, points, knots, design, choice=None, prepared=None, *, inverse=False):
    """Single-stage entry point for inverse checks on actual chart inputs."""
    if token == "T":
        if prepared is None:
            prepared = prepare(theta, knots)
        return b01_tone.apply(theta, points, prepared, inverse=inverse)
    return f9_model.advance(token, theta, points, knots, design, choice, inverse=inverse)


def grade(theta, scene, prepared=None, *, design, display=False, inverse=False, knots=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    if prepared is None:
        prepared = prepare(theta, knots)
    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots,
                          tone_stage=partial(b01_tone.apply, prepared=prepared))


def predict(theta, scene, *, mode, design, knots=None, prepared=None):
    result = grade(theta, scene, prepared, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(result, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class backend:
    PARENT: f9_model.Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
    grade = staticmethod(grade)
    advance = staticmethod(advance)
