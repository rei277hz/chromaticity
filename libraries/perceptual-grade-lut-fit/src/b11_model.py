"""B10-008 controls on a fixed photographic grid, with a study-specific inverse tolerance."""
from dataclasses import dataclass
import sys

from . import b10_model
from .b10_model import backend, controls, decode, grade, physical, predict, render, settings


@dataclass(frozen=True)
class Design(b10_model.Design):
    inverse_tolerance = 1.e-6
    response_reserve = True

    @property
    def key(self):
        return f"B11-{self.seed:03d}"


def entry(selection, index):
    row = selection["next"][index]
    d = Design.read(row["design"])
    if row["code"] != d.key or row["penalty"] != .008:
        raise ValueError("Mismatched B11 selection")
    return d.key, d, sys.modules[__name__]
