"""B03. Fit a separate saturation profile in normalized plot coordinates."""
from dataclasses import dataclass

import numpy as np

from . import b02_model, control_model
from .a02_highlights import CODE as REFERENCE
from .b02_model import decode


REFERENCES = (REFERENCE, "B02-T4-C4-early", "B02-T4-C5-early", "B02-T3-C6-early")
FAMILIES = (1, 3, 4, 5, 9, 10)
COLORS = (5, 6, 7, 8)
BUDGET = (4, 150)
LANES = len(REFERENCES) + len(FAMILIES) * len(COLORS)
GAP = .01
SATURATION_NAMES = ("saturation_low", "saturation_lower_bend", "saturation_mid",
                    "saturation_upper_bend", "saturation_high")


@dataclass(frozen=True)
class Design(b02_model.Design):
    stage: str = "early"
    saturation: tuple = (.04, .25, .5, .75, .96)

    def __post_init__(self):
        if self.family not in FAMILIES or self.color not in COLORS:
            raise ValueError("Invalid B03 design")
        self._validate()

    def _validate(self):
        if (self.stage != "early"
                or self.shapes != b02_model.A02_1000.shapes or tuple(self.locations) != self.base.locations):
            raise ValueError("Invalid B03 design")
        levels = tuple(map(float, self.saturation))
        if (len(levels) != 5 or not np.isfinite(levels).all() or levels[0] < 0. or levels[-1] > 1.
                or min(np.diff(levels)) < GAP - 1.e-12):
            raise ValueError("Expected five ordered B03 saturation landmarks with 1% gaps")
        object.__setattr__(self, "locations", self.base.locations)
        object.__setattr__(self, "saturation", levels)

    @property
    def key(self):
        return f"B03-T{self.family}-C{self.color}-{self.stage}"

    def fields(self):
        return dict(super().fields(), saturation=list(self.saturation))

    @classmethod
    def read(cls, fields):
        design = cls(**fields)
        if design.fields() != fields:
            raise ValueError("Incomplete B03 design")
        return design


def candidates():
    return [Design(f, c) for f in FAMILIES for c in COLORS]


def entry(selection, index):
    row = selection["next"][index]
    if row["code"] in REFERENCES:
        return b02_model.entry(selection, index)
    design = Design.read(row["design"])
    if design.key != row["code"]:
        raise ValueError("B03 model does not match frozen code")
    return design.key, design, b02_model


def predict(theta, scene, *, mode, design, knots, shapes):
    """Joint placement only. The three fixed shapes precede the five trainable heights."""
    prepared = b02_model.prepare(theta, knots, design, saturation=shapes[3:])
    result = b02_model.grade(theta, scene, prepared, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(result, mode)
