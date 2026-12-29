"""B05. Two regional controls with a shared neutral point or a fitted neutral interval."""
from dataclasses import dataclass

import numpy as np

from . import b02_model, b03_model, b04_model, control_model
from .b02_model import decode


RAMPS = (0, 8, 9)
SPACINGS = (1, 2, 5, 8, 10)
BUDGET = b04_model.BUDGET
LANES = 6
HALVES = ("shadow_outer", "shadow_inner", "highlight_inner", "highlight_outer")


def code(geometry, response, spacing, targeted=False):
    # Keep ramp and spacing independent. L means only the lower bend-to-neutral gap varies.
    return f"B05-T12-G{geometry}-{'L' if targeted else 'U'}{spacing}-R{response}"


@dataclass(frozen=True)
class Design(b03_model.Design):
    color: int = 7
    geometry: int = 0
    response: int = 2
    spacing: int = 1
    targeted: bool = False

    hue_gap = b04_model.HUE_GAP
    skew = 0.

    def __post_init__(self):
        if (self.family != 12 or self.color != 7 or self.stage != "early"
                or self.geometry not in RAMPS or self.response not in (2, 7)
                or type(self.spacing) is not int or self.spacing not in SPACINGS
                or type(self.targeted) is not bool or self.targeted and (self.geometry or self.spacing == 1)
                or self.shapes != b02_model.A02_1000.shapes or tuple(self.locations) != self.base.locations):
            raise ValueError("Invalid B05 model")
        heights = tuple(map(float, self.saturation))
        if (len(heights) != (5 if self.response == 2 else 6)
                or not np.isfinite(heights).all() or heights[0] < 0. or heights[-1] > 1.
                or heights[2] > heights[-3] or np.any(widths(heights) < np.asarray(self.gaps) - 1.e-12)):
            raise ValueError("Invalid B05 saturation spacing")
        object.__setattr__(self, "locations", self.base.locations)
        object.__setattr__(self, "saturation", heights)

    @property
    def gaps(self):
        floor = self.spacing / 100.
        return (.01, floor, .01, .01) if self.targeted else (floor,) * 4

    @property
    def key(self):
        return code(self.geometry, self.response, self.spacing, self.targeted)

    def fields(self):
        return dict(super().fields(), geometry=self.geometry, response=self.response,
                    spacing=self.spacing, targeted=self.targeted)


def widths(heights):
    """Only the four active ramp halves have a spacing floor."""
    return np.r_[np.diff(heights[:3]), np.diff(heights[-3:])]


def entry(selection, index):
    row = selection["next"][index]
    design = Design.read(row["design"])
    if row["code"] != design.key:
        raise ValueError("Mismatched B05 selection")
    return design.key, design, b02_model


def predict(theta, scene, *, mode, design, knots, shapes):
    prepared = b02_model.prepare(theta, knots, design, saturation=shapes[3:])
    result = b02_model.grade(theta, scene, prepared, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(result, mode)
