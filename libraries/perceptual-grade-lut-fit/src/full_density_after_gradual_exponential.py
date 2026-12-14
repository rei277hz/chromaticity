"""Full Grade fit with gradual After density and an exponential shoulder."""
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


def guarded_ap1(graded_ap1, theta, black_j=None):
    return full.guarded_ap1(
        graded_ap1, theta, black_j, density_gradual=True, saturation_curve="exponential",
        hk_repair=False, ap1_limit=False)


def reference_guarded_ap1(graded_ap1, theta):
    return full.reference_guarded_ap1(
        graded_ap1, theta, density_gradual=True, saturation_curve="exponential",
        hk_repair=False, ap1_limit=False)
