"""PG 0.1.4 shares the complete open PG 0.1.3 Grade and replaces forward Output."""
from . import pg013_spec as opened
from .pg013_spec import (
    AB_TO_RESPONSE, BLACK_ENDPOINT, BLACK_START, CB_SCALE, CONES_TO_XYZ_D65, CR_SCALE,
    DENSITY_MAX, DENSITY_MIN, DESTINATIONS, FL, GAMMA, GRADE_NAMES, HUES, HUE_ANGLES,
    MAX_BLACK, MIN_HUE_GAP, MIN_SLOPE, MIN_TONE_GAP, OPPONENT_GAIN, ORDER, POSITIONS,
    REC709_LUMA, REFERENCE, REGIONAL_PEAK, REGIONAL_PEAK_NITS, SATURATION, SATURATION_PIVOT,
    SOURCE_LIMITS, TONE_J, TONE_NITS, TONE_SLIDER_ORDER, TONING_J, TONING_NAMES, TONING_NITS,
    TO_AP1, TO_CONES, WARP_FIELDS, WARP_HK, WHITE_RESPONSE, XYZ_D65_TO_CONES, black_endpoint,
    linear_axes, neutral, nits, warp_name,
)


MODEL = "PG 0.1.4"
REPAIR_POWER = 1.2
REACH_SCALE = .2
PROTECTION_MAX = .99


def controls():
    grade = [c for c in opened.controls() if c["stage"] != "Output"]
    return grade + [
        dict(stage="Output", name="protection", default=.85, min=0., max=PROTECTION_MAX, step=.001),
        dict(stage="Output", name="repair_through", default=1., min=0., max=1., step=.001),
        dict(stage="Output", name="compression_density", default=0., min=DENSITY_MIN, max=DENSITY_MAX, step=.001),
    ]


DEFAULTS = {c["name"]: c["default"] for c in controls()}
CONTROL_NAMES = tuple(DEFAULTS)
LIMITS = {c["name"]: (c["min"], c["max"]) for c in controls()}
OUTPUT_NAMES = tuple(c["name"] for c in controls() if c["stage"] == "Output")
