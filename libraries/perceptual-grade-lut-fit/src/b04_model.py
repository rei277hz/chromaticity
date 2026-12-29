"""B04 continuous Tone, saturation geometry and response comparisons."""
from dataclasses import dataclass
import numpy as np

from . import b02_model, b03_model, control_appearance, control_model, control_warp_tone
from .b02_model import decode


REFERENCES = (b03_model.REFERENCE, "B03-T9-C8-early", "B03-T4-C6-early", "B03-T10-C8-early")
FAMILIES = (9, 3, 11, 12, 13, 14)
GAPS = (.01, .02, .05, .08, .10, .01, .01, .01, .01, .01)
BUDGET = (2, 60)
HUE_GAP = control_warp_tone._MIN_GAP


def code(family, geometry, response, hue_gap=HUE_GAP):
    suffix = f"-H{hue_gap:g}" if hue_gap != HUE_GAP else ""
    return f"B04-T{family}-G{geometry}-R{response}{suffix}"


@dataclass(frozen=True)
class Design(b03_model.Design):
    color: int = 8
    saturation: tuple = (0., .25, .5, .75, 1.)
    geometry: int = 0
    response: int = 0
    skew: float = 0.
    hue_gap: float = HUE_GAP

    def __post_init__(self):
        if (self.family not in FAMILIES or self.geometry not in range(10) or self.response not in range(7)
                or self.color != (7 if self.response == 2 else 8) or not -1. <= self.skew <= 1.
                or self.response != 6 and self.skew != {4: 1., 5: -1.}.get(self.response, 0.)
                or self.hue_gap not in (HUE_GAP, .001, .01)):
            raise ValueError("Invalid B04 model")
        self._validate()
        v = np.asarray(self.saturation)
        if (np.min(np.diff(v)) < self.gap - 1.e-12 or self.fixed_ends and (v[0] != 0. or v[4] != 1.)
                or self.centered and np.max(np.abs(v[1::2] - .5 * (v[:3:2] + v[2::2]))) > 1.e-12):
            raise ValueError("B04 geometry constraints violated")

    @property
    def gap(self):
        return GAPS[self.geometry]

    @property
    def centered(self):
        return self.geometry in (6, 7)

    @property
    def fixed_ends(self):
        return self.geometry in (5, 7)

    @property
    def limit(self):
        return .97 if self.response == 3 else .9

    @property
    def key(self):
        return code(self.family, self.geometry, self.response, self.hue_gap)

    def fields(self):
        return dict(super().fields(), geometry=self.geometry, response=self.response, skew=self.skew,
                    hue_gap=self.hue_gap)

    def mask(self, mode):
        active = super().mask(mode)
        if self.response == 1:
            active[control_appearance.PIVOT] = False
        return active

    def certified(self, values, *, widths=60.):
        if not super().certified(values, widths=widths):
            return False
        angles = values[2:-1:5]
        return bool(np.min(np.mod(widths + np.roll(angles, -1) - angles, 360.)) >= self.hue_gap)


def entry(selection, index):
    row = selection["next"][index]
    if row["code"] in REFERENCES:
        return b03_model.entry(selection, index)
    design = Design.read(row["design"])
    if row["code"] != design.key:
        raise ValueError("Mismatched B04 selection")
    return design.key, design, b02_model


def predict(theta, scene, *, mode, design, knots, shapes):
    """F9 joint placement passes three shapes, five saturation heights and signed skew."""
    prepared = b02_model.prepare(theta, knots, design, saturation=shapes[3:8])
    result = b02_model.grade(theta, scene, prepared, design=design, display=mode == "aces",
                             knots=knots, skew=shapes[8])
    return control_model.score_rgb(result, mode)
