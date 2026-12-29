"""B08 continuous S3 variants with independent regional laws and optional crossover."""
from dataclasses import dataclass
import sys

import jax.numpy as jnp
import numpy as np

from . import b02_model, b07_model
from .b07_model import advance, controls, edit, grade, physical, predict, prepare, render, settings
from .b08_appearance import ODDS_LIMIT, crossover_span, effective_levels, midpoint, regional_response


BUDGET = (2, 60)


def budget(starts):
    return {2: BUDGET, 4: (4, 200)}[starts]


@dataclass(frozen=True)
class Design(b07_model.Design):
    shadow_id: str = "detail"
    geometry_values: tuple = (.5, 1.)
    beta: float = 4.
    smooth: bool = True
    ending: str = "legacy"
    centered: bool = False
    full_span: bool = False
    odds: tuple = (False, False)
    crossover: bool = False
    room: float = 0.
    reverse: bool = False

    max_beta = 6.
    effective_levels = effective_levels
    regional_response = regional_response

    def __post_init__(self):
        super().__post_init__()
        flags = (self.centered, self.full_span, self.crossover, self.reverse, *self.odds)
        if (self.shadow_id != "detail" or not self.smooth or self.beta not in (0., 2., 4., 6.)
                or self.ending not in ("legacy", "peak", "plateau")
                or not 0. <= self.room <= 12. or len(self.odds) != 2 or any(type(x) is not bool for x in flags)):
            raise ValueError("Invalid B08 model")
        object.__setattr__(self, "odds", tuple(self.odds))

    @property
    def key(self):
        laws = "".join("O" if x else "Q" for x in self.odds)
        bend = "C" if self.centered else "A"
        span = "F" if self.full_span else "V"
        extra = "X" if self.crossover else ""
        order = "R" if self.reverse else ""
        return f"B08-{self.ending}-{bend}{span}-{laws}{extra}-b{self.beta:g}-r{self.room:g}{order}-{self.seed:02d}"

    @property
    def regional_indices(self):
        return b02_model._COLOR[:3 if self.crossover else 2]

    def fields(self):
        return dict(super().fields(), ending=self.ending, centered=self.centered, full_span=self.full_span,
                    odds=list(self.odds), crossover=self.crossover, room=self.room, reverse=self.reverse)

    def mask(self, mode):
        active = super().mask(mode)
        active[-1] = self.crossover
        return active

    def names(self):
        names = list(super().names())
        if self.crossover:
            names[-1] = "tonal_crossover"
        return tuple(names)

    def transport(self, unit, mode):
        """Preserve midpoint displacement when mapping B07 controls into odds coordinates."""
        z = super().transport(unit, mode)
        for i, odds in zip(self.regional_indices[:2], self.odds, strict=True):
            if odds:
                d = self.limit * (2. * z[i] - 1.)
                z[i] = np.clip(.5 + .5 * np.log2((2. + d) / (2. - d)) / ODDS_LIMIT, 0., 1.)
        return z


def decode(z, active, design):
    theta = b07_model.decode(z, active, design)
    for i, odds in zip(design.regional_indices[:2], design.odds, strict=True):
        if odds:
            theta = theta.at[i].set(jnp.where(active[i], ODDS_LIMIT * (2. * z[i] - 1.), 0.))
    if design.crossover:
        theta = theta.at[-1].set(jnp.where(active[-1], 2. * z[-1] - 1., 0.))
    return theta


class backend(b07_model.backend):
    decode = staticmethod(decode)


def entry(selection, index):
    row = selection["next"][index]
    design = Design.read(row["design"])
    if row["code"] != design.key:
        raise ValueError("Mismatched B08 selection")
    return design.key, design, sys.modules[__name__]
