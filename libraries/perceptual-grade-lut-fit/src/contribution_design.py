"""Native control families and the matched comparisons in the Kodak study."""
from dataclasses import dataclass


def _warp(field):
    return tuple(f"warp_{field}_{angle}" for angle in range(30, 360, 60))


EXPOSURE = "Global Exposure"
WHITE = "Source White"
SPREAD = "Linear Spread"
WARP_EV = "Warp Exposure"
RADIAL = "Warp Radial Spread"
NITS = "Tone Input Landmarks"
SLOPE = "Chroma Slope"
GATE = "Adaptance Half-Influence"
STAGES = {
    "Linear": {
        EXPOSURE: ("exposure",), WHITE: ("source_x", "source_y"),
        "Linear Balance": ("cr_balance", "yb_balance"), SPREAD: ("cr_spread", "yb_spread"),
        "Linear Heading": ("cr_heading", "yb_heading"),
    },
    "Warp": {
        WARP_EV: (*_warp("exposure_stops"), "warp_half_influence_saturation"),
        RADIAL: _warp("radial_spread"), "Warp Radial Offset": _warp("radial_hue_offset"),
        "Warp Perpendicular Spread": _warp("perpendicular_spread"),
        "Warp Perpendicular Offset": _warp("perpendicular_hue_offset"),
    },
    "Tone": {
        NITS: tuple(f"input_{level}_nits" for level in ("shadows", "midtones", "highlights")),
        "Black Compression": ("black_compression_nits",), "Remap Fit": ("remap_fit",),
    },
    "Adaptance": {
        **{f"Adaptance {level.title()}": (f"adaptance_{level}_a", f"adaptance_{level}_b")
           for level in ("shadows", "midtones", "white", "highlights")},
        GATE: ("adaptance_half_influence_saturation",),
    },
    "Appearance": {
        "Saturation Contrast": ("saturation_contrast", "saturation_pivot"),
        "Tonal Chroma": ("shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width"),
    },
    "XYZ Output": {
        SLOPE: ("slope", "slope_shadow_ja", "slope_highlight_ja"),
        "Chroma Shoulder": ("saturation_knee", "chroma_compression_strength", "gamut_softness"),
    },
}
FAMILIES = {family: names for stage in STAGES.values() for family, names in stage.items()}
ALL = frozenset(FAMILIES)
TINTS = frozenset(STAGES["Adaptance"]) - {GATE}
STARTS = ("reset", "warm", "local", "broad")


@dataclass(frozen=True)
class Configuration:
    families: frozenset = ALL
    tied_exposure: bool = False
    fixed_tone_scale: bool = False
    high_gate: bool = False

    @property
    def key(self):
        bits = sum(1 << i for i, name in enumerate(FAMILIES) if name in self.families)
        return (f"{bits:06x}" + ("-tied" if self.tied_exposure else "")
                + ("-scale" if self.fixed_tone_scale else "") + ("-high" if self.high_gate else ""))

    @property
    def degrees(self):
        return (sum(len(FAMILIES[f]) for f in self.families)
                - 5 * self.tied_exposure - self.fixed_tone_scale)

    def contains(self, other):
        """Whether every mapping in the other configuration is available here."""
        if not self.families.issuperset(other.families):
            return False
        if self.tied_exposure and WARP_EV in other.families and not other.tied_exposure:
            return False
        if self.fixed_tone_scale and NITS in other.families and not other.fixed_tone_scale:
            return False
        return GATE in self.families or self.high_gate == other.high_gate or not (other.families & TINTS)


def coalitions(groups):
    """Yield a bit mask and the union of the selected groups in display order."""
    for bits in range(1 << len(groups)):
        yield bits, frozenset().union(*(group for i, group in enumerate(groups) if bits & (1 << i)))


def experiments():
    stages = {bits: Configuration(active) for bits, active in coalitions(list(STAGES.values()))}
    knockouts = {family: Configuration(ALL - {family}) for family in FAMILIES}
    comparisons = {}

    def compare(name, labels, groups, *, tied=False, scale=False, gate=None):
        rows = {}
        for bits, enabled in coalitions(groups):
            families = (ALL - frozenset().union(*groups)) | enabled
            # The three adjustable landmarks can change shape at fixed geometric mean.
            fix_scale = scale and NITS not in enabled
            if fix_scale:
                families |= {NITS}
            if gate is not None:
                families -= {GATE}
            rows[bits] = Configuration(families, tied and WARP_EV in enabled, fix_scale,
                                       gate == 1.0 and bool(TINTS & enabled))
        comparisons[name] = (labels, rows)

    compare("Saturation", (SPREAD, RADIAL), [{SPREAD}, {RADIAL}])
    for tied in (False, True):
        compare("Hue exposure and slope" + (" (tied exposures)" if tied else ""),
                (WARP_EV, SLOPE), [{WARP_EV}, {SLOPE}], tied=tied)
    for scale in (False, True):
        compare("Exposure and tone" + (" (common scale)" if scale else ""),
                (EXPOSURE, "Non-White landmark scale" if scale else NITS), [{EXPOSURE}, {NITS}], scale=scale)
    for gate in (None, .25, 1.0):
        compare("Source white and Adaptance" + ("" if gate is None else f" (gate {gate:g})"),
                (WHITE, "Adaptance"), [{WHITE}, frozenset(STAGES["Adaptance"])], gate=gate)
    return stages, knockouts, comparisons


def configurations():
    stages, knockouts, comparisons = experiments()
    return list(dict.fromkeys([*stages.values(), *knockouts.values(),
                               *(c for _, rows in comparisons.values() for c in rows.values())]))
