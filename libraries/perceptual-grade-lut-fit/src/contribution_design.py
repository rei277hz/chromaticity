"""Native control families and the matched comparisons in the Kodak study."""
from dataclasses import dataclass

from . import stages


def _warp(field):
    return tuple(f"warp_{field}_{angle}" for angle in range(30, 360, 60))


EXPOSURE = "Global Exposure"
WHITE = "Source White"
SPREAD = "Linear Spread"
OUTPUT = "Output compression"
RADIAL = "Warp Radial Spread"
NITS = "Tone Input Landmarks"
STAGES = {
    "Linear": {
        EXPOSURE: ("exposure",), WHITE: ("source_x", "source_y"),
        "Linear Balance": ("cr_balance", "yb_balance"), SPREAD: ("cr_spread", "yb_spread"),
        "Linear Heading": ("cr_heading", "yb_heading"),
    },
    "Warp": {
        "Warp Exposure": (*_warp("exposure_stops"), "warp_neutral_protection"),
        RADIAL: _warp("radial_spread"), "Warp Radial Offset": _warp("radial_hue_offset"),
        "Warp Perpendicular Spread": _warp("perpendicular_spread"),
        "Warp Perpendicular Offset": _warp("perpendicular_hue_offset"),
    },
    "Tone": {
        NITS: tuple(f"input_{level}_nits" for level in ("shadows", "midtones", "highlights")),
        "Black Compression": ("black_compression_nits",), "Remap Fit": ("remap_fit",),
    },
    "Adaptance": {
        f"Adaptance {level.title()}": (f"adaptance_{level}_a", f"adaptance_{level}_b")
        for level in ("shadows", "midtones", "white", "highlights")
    },
    "Appearance": {
        "Saturation Contrast": ("saturation_contrast", "saturation_pivot"),
        "Tonal Chroma": ("shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width"),
        "Rational Chroma Slope": stages.SHOULDER_NAMES,
    },
    "Output": {OUTPUT: stages.OUTPUT_NAMES},
}
FAMILIES = {family: names for stage in STAGES.values() for family, names in stage.items()}
ALL = frozenset(FAMILIES)
STARTS = ("reset", "warm", "local", "broad")


@dataclass(frozen=True)
class Configuration:
    families: frozenset = ALL
    fixed_tone_scale: bool = False

    @property
    def key(self):
        bits = sum(1 << i for i, name in enumerate(FAMILIES) if name in self.families)
        return f"{bits:06x}" + ("-scale" if self.fixed_tone_scale else "")

    @property
    def degrees(self):
        return sum(len(FAMILIES[f]) for f in self.families) - self.fixed_tone_scale

    def contains(self, other):
        """Whether every mapping in the other configuration is available here."""
        if not self.families.issuperset(other.families):
            return False
        return not (self.fixed_tone_scale and NITS in other.families and not other.fixed_tone_scale)


def coalitions(groups):
    """Yield a bit mask and the union of the selected groups in display order."""
    for bits in range(1 << len(groups)):
        yield bits, frozenset().union(*(group for i, group in enumerate(groups) if bits & (1 << i)))


def experiments():
    stages = {bits: Configuration(active) for bits, active in coalitions(list(STAGES.values()))}
    knockouts = {family: Configuration(ALL - {family}) for family in FAMILIES}
    comparisons = {}

    def compare(name, labels, groups, *, scale=False):
        rows = {}
        for bits, enabled in coalitions(groups):
            families = (ALL - frozenset().union(*groups)) | enabled
            # The three adjustable landmarks can change shape at fixed geometric mean.
            fix_scale = scale and NITS not in enabled
            if fix_scale:
                families |= {NITS}
            rows[bits] = Configuration(families, fix_scale)
        comparisons[name] = (labels, rows)

    compare("Saturation", (SPREAD, RADIAL), [{SPREAD}, {RADIAL}])
    for scale in (False, True):
        compare("Exposure and tone" + (" (common scale)" if scale else ""),
                (EXPOSURE, "Non-White landmark scale" if scale else NITS), [{EXPOSURE}, {NITS}], scale=scale)
    compare("Source white and Adaptance", (WHITE, "Adaptance"),
            [{WHITE}, frozenset(STAGES["Adaptance"])])
    return stages, knockouts, comparisons


def configurations():
    stages, knockouts, comparisons = experiments()
    return list(dict.fromkeys([*stages.values(), *knockouts.values(),
                               *(c for _, rows in comparisons.values() for c in rows.values())]))
