"""Load the accepted B26 layout independently of the placement and rounding solvers."""
from dataclasses import replace

from . import b25_model, b26_model, b26_spec


def design():
    base = b26_model.design_from(b25_model.design(), b26_spec.LAW)
    return replace(base, locations=b26_spec.LOCATIONS, saturation=b26_spec.SATURATION,
                   regional_peak=b26_spec.REGIONAL_PEAK)
