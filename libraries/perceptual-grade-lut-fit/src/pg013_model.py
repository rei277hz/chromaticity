"""PG 0.1.3 with fixed landmarks, flat Warp compensation and Relative Chroma Output."""
from functools import lru_cache

from . import pg012_chart as chart, pg013_spec as spec
from .pg012_chart import decode, grade
from .pg012_model import DENSITY, KNEE, STRENGTH, VIEW, calibration_sha256, capacity, compress, enter, leave


@lru_cache(maxsize=1)
def design():
    return chart.design("pg013", spec.POSITIONS)


def prepare_stage(theta, design):
    return chart.prepare_stage(design, theta)


def controls(d, theta, mode):
    values = chart.controls(d, theta, mode)
    output = {name: values.pop(name) for name in spec.OUTPUT_NAMES} if mode == "aces" else None
    return dict(grade=values, output=output)
