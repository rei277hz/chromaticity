"""B05 continuous, independent placements on the normalized output-lightness axis."""
from dataclasses import replace

import numpy as np

from . import b05_model, f9_layout


class Domain:
    def __init__(self, design, *, expanded=True, continuous_shapes=False):
        if continuous_shapes:
            raise ValueError("B05 fits landmarks only")
        self.inner = f9_layout.Domain(design, expanded=expanded)
        self.base = np.r_[self.inner.base, design.saturation]
        self.n = len(design.saturation)
        self.gaps = design.gaps
        self.free = 1. - sum(self.gaps)

    def valid(self, values):
        v = values[-self.n:]
        return (len(values) == len(self.base) and self.inner.valid(values[:-self.n])
                and 0. <= v[0] and v[-1] <= 1. and v[2] <= v[-3]
                and np.all(b05_model.widths(v) >= np.asarray(self.gaps) - 1.e-12))

    def unit(self):
        def ratio(x, span):
            return x / span if span > 1.e-14 else .5

        a, b, c, d = self.gaps
        v = self.base[-self.n:]
        band = v[-3] - v[2]
        u = np.empty(self.n)
        if self.n == 6:
            u[3] = band / self.free
        u[2] = ratio(v[2] - (a + b), self.free - band)
        u[1] = ratio(v[1] - a, v[2] - b - a)
        u[0] = ratio(v[0], v[1] - a)
        u[-2] = ratio(1. - d - v[-2], 1. - d - c - v[-3])
        u[-1] = ratio(1. - v[-1], 1. - d - v[-2])
        return np.r_[self.inner.unit(), np.clip(u, 0., 1.)]

    def unpack(self, unit):
        native, jac = self.inner.unpack(unit[:-self.n])
        u = unit[-self.n:]
        full = np.zeros((len(self.base), len(unit)))
        full[:-self.n, :-self.n] = jac
        j = full[-self.n:, -self.n:]
        a, b, c, d = self.gaps
        v = np.empty(self.n)
        # Choose the neutral width, then place the interval in the remaining room.
        # R2 is exactly the zero-width case, without a redundant coordinate.
        band = self.free * u[3] if self.n == 6 else 0.
        j[2, 2] = self.free - band
        v[2] = a + b + u[2] * j[2, 2]
        if self.n == 6:
            v[3] = v[2] + band
            j[2, 3] = -self.free * u[2]
            j[3] = j[2]
            j[3, 3] += self.free
        # Place each bend and then its outer endpoint, working outwards.
        for i, parent, start, gap in ((1, 2, a, -b), (0, 1, 0., -a),
                                      (-2, -3, 1. - d, c), (-1, -2, 1., d)):
            j[i] = u[i] * j[parent]
            j[i, i] = v[parent] + gap - start
            v[i] = start + u[i] * j[i, i]
        # Floating-point cancellation at a fully packed corner can put an endpoint an ulp outside.
        v[0], v[-1] = max(0., v[0]), min(1., v[-1])
        return np.r_[native, v], full


def updated(design, values):
    return replace(f9_layout.updated(design, values[:-len(design.saturation)]),
                   saturation=tuple(values[-len(design.saturation):]))


def boundaries(design, **kwargs):
    v = design.saturation
    slack = b05_model.widths(v) - design.gaps
    limits = dict(zip(b05_model.HALVES, slack, strict=True), low=v[0], high=1. - v[-1])
    if design.response == 7:
        limits["neutral_band"] = v[-3] - v[2]
    return f9_layout.boundaries(design, **kwargs) + [k for k, s in limits.items() if s <= f9_layout.EPS]
