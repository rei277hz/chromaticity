"""Full Grade fit with Exponential saturation compression."""
from . import full

WARP = full.WARP
EFFECTS = full.EFFECTS
NAMES = full.NAMES
DEFAULTS = full.DEFAULTS
BLACK_INDEX = full.BLACK_INDEX
FIXED_SETTINGS = full.FIXED_SETTINGS

from_unit = full.from_unit
to_unit = full.to_unit
warp_from_unit = full.warp_from_unit
warp_certified_unit = full.warp_certified_unit


def guarded_ap1(graded_ap1, theta, black_j=None, *, limit_to_gamut=True):
    return full.guarded_ap1(
        graded_ap1, theta, black_j, saturation_curve="exponential",
        limit_to_gamut=limit_to_gamut)


def reference_guarded_ap1(graded_ap1, theta, *, limit_to_gamut=True):
    return full.reference_guarded_ap1(
        graded_ap1, theta, saturation_curve="exponential",
        limit_to_gamut=limit_to_gamut)
