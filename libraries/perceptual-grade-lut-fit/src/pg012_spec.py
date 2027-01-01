"""Physical control contract for PG 0.1.2."""
import math

from . import jmh_contract
from .jmh_legacy_output import KNEE_MAX, output_controls
from .jmh_contract import (
    AB_TO_RESPONSE, CB_SCALE, CONES_TO_XYZ_D65, CR_SCALE, DENSITY_MAX, DENSITY_MIN, FL,
    GAMMA, HUES, HUE_ANGLES, MIN_HUE_GAP, MIN_SLOPE, MIN_TONE_GAP, OPPONENT_GAIN,
    ORDER, REC709_LUMA, REFERENCE, SOURCE_LIMITS, TONING_NAMES, TO_AP1, TO_CONES,
    WARP_FIELDS, WHITE_RESPONSE, XYZ_D65_TO_CONES, linear_axes, neutral, nits, warp_name,
)


MODEL = "PG 0.1.2"
TONE_NITS = (REFERENCE * 2.**-13.25, REFERENCE * .18, 1000.)
DESTINATIONS = dict(zip(SOURCE_LIMITS, TONE_NITS, strict=True))
TONING_NITS = (REFERENCE * 2.**-8.5, REFERENCE * 2.**-5, REFERENCE * 2.**-1.75, REFERENCE, 1000.)
BLACK_START = 36.
BLACK_ENDPOINT = 45.
MAX_BLACK = BLACK_ENDPOINT * (1. - math.sqrt(MIN_SLOPE))
# Contrast crosses identity at this native JMh saturation M/|J|.
SATURATION_PIVOT = .59
SATURATION = (.1, .175, .375, .525, 1.)
REGIONAL_PEAK_NITS = 1000.


def black_endpoint(level):
    return BLACK_START + (BLACK_ENDPOINT - BLACK_START) * level / MAX_BLACK


TONE_J = tuple(map(neutral, TONE_NITS))
TONING_J = tuple(map(neutral, TONING_NITS))
REGIONAL_PEAK = neutral(REGIONAL_PEAK_NITS)



def controls():
    return jmh_contract.grade_controls(DESTINATIONS, MAX_BLACK) + output_controls()


DEFAULTS = {c["name"]: c["default"] for c in controls()}
CONTROL_NAMES = tuple(DEFAULTS)
LIMITS = {c["name"]: (c["min"], c["max"]) for c in controls()}
GRADE_NAMES = tuple(c["name"] for c in controls() if c["stage"] != "Output")
OUTPUT_NAMES = tuple(c["name"] for c in controls() if c["stage"] == "Output")
