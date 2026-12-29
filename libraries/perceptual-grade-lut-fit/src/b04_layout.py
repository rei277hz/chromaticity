"""Independent B04 landmarks, eliminating fixed and dependent coordinates."""
from dataclasses import replace
import numpy as np

from . import b03_layout, b03_model, f9_layout


class Domain:
    def __init__(self, design, **kwargs):
        self.inner = b03_layout.Domain(design, gap=design.gap, **kwargs)
        self.design = design
        self.base = np.r_[self.inner.base, design.skew]
        self.free = np.ones(len(self.inner.unit()), bool)
        if design.fixed_ends or design.centered:
            self.free[[-5, -1]] = False
        if design.fixed_ends and design.centered:
            self.free[[-4, -2]] = False

    def valid(self, values):
        d = self.design
        v = values[-6:-1]
        return (self.inner.valid(values[:-1]) and -1. <= values[-1] <= 1.
                and (d.response == 6 or values[-1] == d.skew)
                and (not d.fixed_ends or v[0] == 0. and v[4] == 1.)
                and (not d.centered or np.max(np.abs(v[1::2] - .5 * (v[:3:2] + v[2::2]))) <= 1.e-12))

    def unit(self):
        d = self.design
        unit = self.inner.unit()
        if d.centered and not d.fixed_ends:
            lo, _, mid, _, hi = d.saturation
            unit[-4] = lo / max(mid - 2. * d.gap, 1.e-14)
            unit[-2] = (1. - hi) / max(1. - mid - 2. * d.gap, 1.e-14)
        u = np.clip(unit[self.free], 0., 1.)
        return np.r_[u, .5 * (d.skew + 1.)] if d.response == 6 else u

    def unpack(self, unit):
        d = self.design
        full = np.zeros(len(self.free))
        if d.centered and not d.fixed_ends:
            # Use the two bend slots to locate the outer endpoints directly.
            full[[-5, -1]] = 1.
        full[self.free] = unit[:-1] if d.response == 6 else unit
        native, jac = self.inner.unpack(full)
        if d.centered:
            for i in (-4, -2):
                native[i] = .5 * (native[i-1] + native[i+1])
                jac[i] = .5 * (jac[i-1] + jac[i+1])
        result = np.zeros((len(native) + 1, len(unit)))
        result[:-1, :self.free.sum()] = jac[:, self.free]
        skew = d.skew
        if d.response == 6:
            result[-1, -1] = 2.
            skew = 2. * unit[-1] - 1.
        return np.r_[native, skew], result


def updated(design, values):
    return replace(design, locations=tuple(values[:11]), saturation=tuple(values[-6:-1]), skew=float(values[-1]))


def boundaries(design, **kwargs):
    v = np.asarray(design.saturation)
    gaps = np.r_[v[0], np.diff(v) - design.gap, 1. - v[-1]]
    if design.fixed_ends:
        gaps[[0, -1]] = np.inf
    hits = [name for i, name in enumerate(b03_model.SATURATION_NAMES)
            if min(gaps[i:i+2]) <= f9_layout.EPS]
    if design.response == 6 and abs(design.skew) >= 1. - f9_layout.EPS:
        hits.append("skew")
    return f9_layout.boundaries(design, **kwargs) + hits
