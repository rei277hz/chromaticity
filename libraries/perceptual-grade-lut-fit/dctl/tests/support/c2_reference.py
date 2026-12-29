"""Evaluate the T17 Grade and C2 Output with physical Resolve slider values."""
from functools import partial

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import b24_model, linear
from . import fixed_reference
from .b15_reference import (
    GAMUTS, REC709, ROUNDTRIP_TOLERANCE, WHITE, XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT,
    mixed, tolerance, ui,
)


DESIGN = b24_model.design()
CODE = DESIGN.key
OUTPUT = ui(compression_strength=.72, compression_knee=.55, compression_density=.35, clip_negative=0)


parameters = partial(fixed_reference.parameters, design=DESIGN, output=b24_model.OUTPUT)


@partial(jax.jit, static_argnames=("mode",))
def _grade(theta, scene, mode):
    return b24_model.grade(theta, scene, design=DESIGN, inverse=mode == 1, display=mode in GAMUTS,
                           gamut=GAMUTS.get(mode, "ap1"))


def open_round_trip_errors(pixels, settings):
    theta = parameters(settings)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    recovered = np.asarray(_grade(theta, _grade(theta, scene, 0), 1))
    return np.max(np.abs(recovered - scene) / (1. + np.abs(scene)), axis=1)


apply = partial(fixed_reference.apply, grade=_grade, parameters=parameters)
