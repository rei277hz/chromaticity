"""Shared Shadow Slope Transition with the five settled Tone and Toning locations."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_landmarks as model
from .control_protection import Design, PARENT, render


STARTS = 64
FULL_FIT = {"solver": "scaled", "max_iterations": 600}
SHAPES = {"gentle": .5, "current": 1., "strong": 2.}
TONE_EV = (-9., -2.5)
TONING_EV = (-6.5, -3.5, -2.)
TONE = tuple(map(float, model.neutral(203. * np.exp2(TONE_EV))))
TONING = tuple(map(float, model.neutral(203. * np.exp2(TONING_EV))))


def design(shape, transition):
    return Design("current", float(transition), "rounded", TONE, TONING, SHAPES[shape])


BASELINE = design("current", 65.)
INITIAL = ((BASELINE,),)


if __name__ == "__main__":
    from . import control_convergence, control_slope, control_toning_search
    control_toning_search.main(control_slope, run_search=control_convergence.run_search)
