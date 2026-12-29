"""Frozen B26-003 photographic landmarks for the T17 Grade with B22 Output."""
from .a02_spec import REFERENCE, neutral
from .b16_spec import LOCATIONS as _LEGACY


MODEL = "B26-003"
LAW = "precision"
TONE_NITS = (REFERENCE * 2.**(-8.5), REFERENCE * 2.**(-2.0), REFERENCE * 2.**(0.5))
TONING_NITS = (REFERENCE * 2.**(-9.5), REFERENCE * 2.**(-4.25),
               REFERENCE * 2.**(-1.0), REFERENCE * 2.**(2.5))
BLACK_ENDPOINT = 55.0
PIVOT = 0.45
SATURATION = (0.075, 0.325, 0.525, 0.7, 1.0)
REGIONAL_PEAK_NITS = 1000.
REGIONAL_PEAK = neutral(REGIONAL_PEAK_NITS)

# The numerical kernel retains the original T17 knot-vector order.
_tone = tuple(map(neutral, TONE_NITS))
_toning = tuple(map(neutral, TONING_NITS))
LOCATIONS = (*_tone[:2], *_toning[:3], _LEGACY[5], BLACK_ENDPOINT, _tone[2], _toning[3], 0., PIVOT)
