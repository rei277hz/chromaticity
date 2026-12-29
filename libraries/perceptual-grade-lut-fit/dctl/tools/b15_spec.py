"""Resolve controls and derived constants for each frozen T17 layout."""
import math

from color_tools.perceptual_grade_lut_fit import b22_spec
from color_tools.perceptual_grade_lut_fit.a02_spec import (
    AW, FL, GAMMA, HK, HUES, MIN_HUE_GAP, MIN_SLOPE, REFERENCE, TONING_NAMES,
    WARP_FIELDS as BASE_WARP_FIELDS, controls as a02_controls, neutral, warp_name,
)
from color_tools.perceptual_grade_lut_fit import b16_spec


B22_VARIANTS = ("b22", "b22-pivot")
SOURCE_LIMITS = {"low_midtones": (.00125, 50.), "midtones": (.1, 202.4), "highlights": (203.6, 10000.)}
WARP_FIELDS = BASE_WARP_FIELDS | {"exposure_stops": (-2., 2., .01)}


def nits(j):
    response = (j / 100.)**(1. / GAMMA) * AW / (3.05 * 400.)
    return REFERENCE / FL * (27.13 * response / (1. - response))**(1. / .42)


class Layout:
    FL, AW, GAMMA, HK, REFERENCE = FL, AW, GAMMA, HK, REFERENCE
    MIN_HUE_GAP, HUES, WARP_FIELDS, TONING_NAMES = MIN_HUE_GAP, HUES, WARP_FIELDS, TONING_NAMES
    warp_name = staticmethod(warp_name)
    nits = staticmethod(nits)

    def __init__(self, locations, saturation, regional_peak, *, white_contrast=False):
        self.white_contrast = white_contrast
        self.BLACK_ENDPOINT = locations[6]
        self.MAX_BLACK = self.BLACK_ENDPOINT * (1. - math.sqrt(MIN_SLOPE))
        self.PIVOT = locations[10]
        self.TONE_J = (*locations[:2], locations[7])
        self.TONING_J = (*locations[2:5], 100., locations[8])
        self.SATURATION = saturation
        self.REGIONAL_PEAK = regional_peak
        self.DESTINATIONS = dict(zip(SOURCE_LIMITS, map(nits, self.TONE_J), strict=True))
        self.TONING_NITS = tuple(map(nits, self.TONING_J))
        items = self.controls()
        self.DEFAULTS = {c["name"]: c["default"] for c in items}
        self.LIMITS = {c["name"]: (c["min"], c["max"]) for c in items}

    def controls(self, output="b17"):
        return _controls(self, output)


def _controls(layout, output):
    if output not in ("b16", "b17", "b18", *B22_VARIANTS):
        raise ValueError(f"Unknown T17 Output {output}")
    result = [c for c in a02_controls() if c["stage"] == "Linear"]

    def add(stage, name, default, low, high, step=.01):
        result.append(dict(stage=stage, name=name, default=default, min=low, max=high, step=step))

    for name, dest in layout.DESTINATIONS.items():
        add("Tone", "input_" + name + "_ev", 0., *(math.log2(x / dest) for x in SOURCE_LIMITS[name]))
    add("Tone", "midtone_contrast", 0., -3., 3.)
    add("Tone", "shadow_contrast", 0., -3., 3.)
    if layout.white_contrast:
        add("Tone", "white_contrast", 0., -3., 3.)
    add("Black Level", "merged_black_level", 0., 0., layout.MAX_BLACK)
    for tone in TONING_NAMES:
        for axis in "ab":
            add("Toning", f"toning_{tone}_{axis}", 0., -100., 100.)
    add("Appearance", "saturation_contrast", 1., .1, 4.)
    add("Appearance", "saturation_stops", 0., -3., 3.)
    add("Appearance", "shadow_saturation", 0., -1.6, 1.6)
    add("Appearance", "highlight_saturation", 0., -1.6, 1.6)
    for i in range(len(HUES)):
        for field, bounds in WARP_FIELDS.items():
            add("Warp", warp_name(field, i), 0., *bounds)
    add("Warp", "warp_neutral_protection", .25, .008, 1.5, .001)
    if output != "b17":
        add("Output", "compression_strength", 0., 0., 1., .001)
    else:
        add("Output", "enable_compression", 0, 0, 1, 1)
    # The narrowest fitted shoulder spans 0.00001 of the local gamut capacity.
    add("Output", "compression_knee", .65, 0., b22_spec.KNEE_MAX if output in B22_VARIANTS else .99999, .00001)
    if output == "b17":
        add("Output", "compression_edge", .25, .125, .99, .00001)
    if output in ("b17", "b18", "b22-pivot"):
        add("Output", "compression_shape", 0., -1., 1., .001)
    limits = (b22_spec.DENSITY_MIN, b22_spec.DENSITY_MAX) if output in B22_VARIANTS else (-1., 1.)
    add("Output", "compression_density", 0., *limits, .001)
    add("Output", "clip_negative", 0, 0, 1, 1)
    return result


ORIGINAL = Layout(b16_spec.LOCATIONS, b16_spec.SATURATION, 127.26203107128542)
DENSITY_ANCHOR = b16_spec.LOCATIONS[5]  # Only B16–B18 read this value.


def rounded():
    from color_tools.perceptual_grade_lut_fit import b25_spec

    return Layout(b25_spec.LOCATIONS, b25_spec.SATURATION, b25_spec.REGIONAL_PEAK)


def b26(index):
    """Apply the anchor study's changes to the frozen B26-003 landmarks."""
    from color_tools.perceptual_grade_lut_fit import b26_spec

    locations = list(b26_spec.LOCATIONS)
    if index == 0:
        locations[3] = neutral(REFERENCE * 2.**-4.5)  # Toning Low Midtones
    elif index == 28:
        locations[7] = locations[8] = neutral(1000.)  # Tone and Toning Highlights
    else:
        raise ValueError(f"Unknown B26 preview layout {index}")
    return Layout(locations, b26_spec.SATURATION, b26_spec.REGIONAL_PEAK, white_contrast=index == 28)
