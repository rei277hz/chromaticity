"""B09 source travel and curvature on the full saturation and lightness domain."""
import numpy as np

from . import b04_replay, b05_replay, b08_layout, control_toning
from .b08_layout import updated


def headroom(design):
    return float(np.log2(control_toning.nits(design.locations[0]) / design.source_floor))


class Domain:
    """Parameterize the two highlight halves independently of the input range."""
    def __init__(self, design, **kwargs):
        self.design = design
        self.inner = b08_layout.Domain(design, **kwargs)
        self.base = self.inner.base
        self.active = self.inner.active
        self.legacy = design.ending == "legacy"
        self.fade = design.fade
        if not self.legacy and design.ending != "peak":
            raise ValueError("B09 uses the actual peak for the regional high endpoint")

    def valid(self, v):
        return self.inner.valid(v) and (self.legacy or np.min(np.diff(v[16:19])) >= self.fade - 1.e-12)

    def unit(self):
        z = self.inner.unit()
        if self.legacy:
            return z
        c, d = self.base[16:18]
        z[self.active.index(16)] = (c - .1) / (.9 - 2. * self.fade)
        if 17 in self.active:
            span = 1. - c - 2. * self.fade
            z[self.active.index(17)] = (d - c - self.fade) / span if span > 1.e-14 else .5
        return np.clip(z, 0., 1.)

    def unpack(self, unit):
        if self.legacy:
            return self.inner.unpack(unit)
        u = unit.copy()
        col = self.active.index(16)
        scale = (.9 - 2. * self.fade) / .8
        u[col] *= scale
        v, jac = self.inner.unpack(u)
        jac[:, col] *= scale
        if 17 in self.active:
            j = self.active.index(17)
            span = 1. - v[16] - 2. * self.fade
            v[17] = v[16] + self.fade + unit[j] * span
            jac[17] = (1. - unit[j]) * jac[16]
            jac[17, j] = span
        return v, jac


def boundaries(design, **kwargs):
    names = b08_layout.boundaries(design, **kwargs)
    if design.ending == "peak":
        for name, width in zip(("highlight_inner", "highlight_outer"), np.diff(design.saturation[2:]), strict=True):
            if width <= design.fade + 1.e-6:
                names.append(name)
    return names


def maximum_shifts(design):
    # Maximize |d| u(1-u)/(1+k(2u-1)) on [0,1]. Both signs give the same maximum.
    if hasattr(design, "kappa"):
        d = np.asarray(design.authority)
        k = d * np.asarray(design.kappa)
        return d / (2. * (1. + np.sqrt(1. - k**2)))
    return np.where(design.odds, np.tanh(.25 * np.log(.725 / .275)), .225)


def peaks(design):
    # For G = 2t³-t⁴ the curvature envelope over displacement increases
    # with the maximum permitted displacement. At an interior optimal
    # rate r=1/(sqrt(2)G'), the envelope is proportional to G''/G',
    # strictly decreasing up to 1/2. Its maximum meets the rate bound.
    levels = np.asarray(design.saturation)
    ramp = b04_replay._ramp(design)
    rates = maximum_shifts(design) / np.diff(levels[::2])
    peak = [b05_replay._extrema(ramp.deriv(), ramp.deriv(2), r)[0] for r in rates]
    return np.repeat(peak, 2) / np.diff(levels)


def costs(design, v, *, target=15.):
    # Fast grid for the placement gradient only. Final gates use roots above.
    levels = v[:, 14:19]
    rates = maximum_shifts(design) / np.diff(levels[:, ::2], axis=1)
    t = b08_layout.GRID
    speed = rates[..., None] * (2. * t**2 * (3. - 2. * t))
    bend = rates[..., None] * (12. * t * (1. - t)) / (1. + speed**2)**1.5
    k = np.repeat(bend.max(axis=-1), 2, axis=1) / np.diff(levels, axis=1)
    travel = np.log2(control_toning.nits(v[:, 0]) / design.source_floor)
    return .025 * np.sum(np.maximum(k / target - 1., 0.)**2, axis=1) + .035 * np.maximum(3. - travel, 0.)**2


def regularizer(design, v):
    cols = [0, 14, 15, 16, 17, 18]
    delta = np.eye(len(v))[cols] * 1.e-6
    values = costs(design, np.vstack([v, v + delta, v - delta]))
    grad = np.zeros_like(v)
    grad[cols] = (values[1:7] - values[7:]) / 2.e-6
    return float(values[0]), grad
