"""Fit five independent saturation heights alongside the ten F9 locations."""
from dataclasses import replace
import numpy as np

from . import f9_layout
from .b03_model import GAP, SATURATION_NAMES


class Domain:
    # Place the center first, then each bend, then the outer endpoints.
    # The two sides can expand independently and either tail may vanish.
    def __init__(self, design, *, expanded=True, continuous_shapes=False, gap=GAP):
        self.gap = gap
        if continuous_shapes:
            raise ValueError("B03 fits locations only")
        self.inner = f9_layout.Domain(design, expanded=expanded)
        self.base = np.r_[self.inner.base, design.saturation]

    def valid(self, values):
        v = values[-5:]
        return (self.inner.valid(values[:-5]) and 0. <= v[0] and v[4] <= 1.
                and np.min(np.diff(v)) >= self.gap - 1.e-12)

    def unit(self):
        v = self.base[-5:]

        def ratio(offset, width):
            return np.clip(offset / width, 0., 1.) if width > 1.e-14 else .5

        return np.r_[self.inner.unit(), ratio(v[0], v[1] - self.gap), ratio(v[1] - self.gap, v[2] - 2. * self.gap),
                     ratio(v[2] - 2. * self.gap, 1. - 4. * self.gap), ratio(1. - self.gap - v[3], 1. - 2. * self.gap - v[2]),
                     ratio(1. - v[4], 1. - self.gap - v[3])]

    def unpack(self, unit):
        native, jac = self.inner.unpack(unit[:-5])
        u = unit[-5:]
        v = np.empty(5)
        full = np.zeros((len(native) + 5, len(unit)))
        full[:-5, :-5] = jac
        j = full[-5:, -5:]
        j[2, 2] = 1. - 4. * self.gap
        v[2] = 2. * self.gap + u[2] * j[2, 2]
        for i, parent, start, gap in ((1, 2, self.gap, -self.gap), (0, 1, 0., -self.gap),
                                      (3, 2, 1. - self.gap, self.gap), (4, 3, 1., self.gap)):
            j[i] = u[i] * j[parent]
            j[i, i] = v[parent] + gap - start
            v[i] = start + u[i] * j[i, i]
        return np.r_[native, v], full


def updated(design, values):
    return replace(f9_layout.updated(design, values[:-5]), saturation=tuple(values[-5:]))


def boundaries(design, **kwargs):
    domain = Domain(design, **kwargs)
    v = domain.base[-5:]
    gaps = np.r_[v[0], np.diff(v) - GAP, 1. - v[-1]]
    return domain.inner.hits() + [name for i, name in enumerate(SATURATION_NAMES)
                                  if min(gaps[i:i+2]) <= f9_layout.EPS]
