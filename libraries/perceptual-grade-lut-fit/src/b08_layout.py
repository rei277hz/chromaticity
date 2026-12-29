"""B08. Explicit endpoint ownership and continuous, curvature-aware placement."""
from dataclasses import replace

import numpy as np

from . import b05_layout, b07_model, control_toning, f9_layout, tone


GAP = .05
GRID = np.linspace(0., .5, 33)
NAMES = (*f9_layout.NAMES, "saturation_low", "saturation_lower_bend", "saturation_mid",
         "saturation_upper_bend", "saturation_high", "shadow_pivot", "shadow_width")


class Domain:
    """The endpoint is placed before the bend, freeing it from that bend's Jacobian."""
    def __init__(self, design, **kwargs):
        self.design = design
        self.old = b07_model.Domain(design, **kwargs)
        self.base = self.old.base
        self.inner = self.old.inner.inner
        self.forward = design.ending == "legacy" and not design.reverse and not self.structural
        self.active = (*self.inner.active, *[i for i in range(14, 21) if i not in self.structural])
        self.structural_mask = np.array([i in self.structural for i in range(14, 21)])

    @property
    def structural(self):
        d = self.design
        return {i for i, fixed in ((17, d.centered), (18, d.ending == "peak"), (20, d.full_span)) if fixed}

    def valid(self, v):
        return (self.old.valid(v) and (18 not in self.structural or v[18] == 1.)
                and (17 not in self.structural or abs(2. * v[17] - v[16] - v[18]) < 1.e-12)
                and (20 not in self.structural or v[20] == 1.))

    def unit(self):
        if self.forward:
            return self.old.unit()
        a, b, c, d, e, pivot, width = self.base[14:]

        def part(x, lo, hi):
            return (x - lo) / (hi - lo) if hi > lo + 1.e-14 else .5

        u = np.array([part(a, 0., c - 2 * GAP), part(b, a + GAP, c - GAP),
                      part(c, 2 * GAP, 1. - 2 * GAP), part(d, c + GAP, e - GAP),
                      part(e, c + 2 * GAP, 1.), part(pivot, .1, .9), part(width, .35, 1.)])
        return np.r_[self.inner.unit(), np.clip(u[~self.structural_mask], 0., 1.)]

    def unpack(self, unit):
        if self.forward:
            return self.old.unpack(unit)
        n = len(self.inner.active)
        base, inner = self.inner.unpack(unit[:n])
        v = self.base.copy()
        v[:14] = base
        jac = np.zeros((len(v), len(unit)))
        jac[:14, :n] = inner
        for i, lo, hi, left, right in (
            (16, 2 * GAP, 1. - 2 * GAP, None, None),
            (14, 0., -2 * GAP, None, 16),
            (15, GAP, -GAP, 14, 16),
            (18, 2 * GAP, 1., 16, None),
            (17, GAP, -GAP, 16, 18),
            (19, .1, .9, None, None),
            (20, .35, 1., None, None),
        ):
            if left is not None:
                lo += v[left]
            if right is not None:
                hi += v[right]
            if i in self.structural:
                u = .5 if i == 17 else 1.
            else:
                col = self.active.index(i)
                u = unit[col]
                jac[i, col] = hi - lo
            if left is not None:
                jac[i] += (1. - u) * jac[left]
            if right is not None:
                jac[i] += u * jac[right]
            v[i] = np.clip(lo + (hi - lo) * u, lo, hi)
        return v, jac


def updated(design, values):
    return replace(b05_layout.updated(design, values[:-2]), geometry_values=tuple(values[-2:]))


def boundaries(design, **kwargs):
    hidden = {"high"} if design.ending == "peak" else set()
    if design.full_span:
        hidden.add("shadow_geometry_1")
    return [name for name in b07_model.boundaries(design, **kwargs) if name not in hidden]


def headroom(j):
    return np.log2(control_toning.nits(j) / tone.LOWER[0])


def peaks(levels):
    """Standardized full-strength G0 curvature for each half, independent of slider use."""
    a, b, c, d, e = np.moveaxis(np.asarray(levels), -1, 0)
    t = GRID
    rates = .225 / np.stack((c - a, e - c), axis=-1)
    x = rates[..., None]
    first, second = 2. * t**2 * (3. - 2. * t), 12. * t * (1. - t)
    top = np.max(second * x / (1. + (first * x)**2)**1.5, axis=-1)
    return np.repeat(top, 2, axis=-1) / np.diff(levels, axis=-1)


def costs(design, values):
    """Soft targets leave the physical bounds unchanged. No score corrections in replay."""
    travel = headroom(values[..., 0])
    levels = values[..., 14:19]
    curve = peaks(levels)
    penalty = .035 * np.maximum(0., design.room - travel)**2
    penalty += .025 * np.sum(np.maximum(0., curve / (12. if design.crossover else 15.) - 1.)**2, axis=-1)
    # Preserve a real plateau and a finite independent adjustment around the initial crossover.
    if design.ending == "plateau":
        penalty += .03 * np.maximum(0., 1. - (1. - levels[..., 4]) / .065)**2
    penalty += .01 * np.maximum(0., 1. - levels[..., 0] / .06)**2
    if design.crossover:
        gaps = np.diff(levels, axis=-1)
        spans = levels[..., 2::2] - levels[..., 0:3:2]
        travel = np.min(spans * (1. - GAP / np.minimum(gaps[..., ::2], gaps[..., 1::2])), axis=-1)
        penalty += .025 * np.maximum(0., 1. - travel / .12)**2
    return penalty


def regularizer(design, v):
    # Differentiate just the small host-side geometry function, never the pixel path.
    cols = [0, 14, 15, 16, 17, 18]
    delta = np.eye(len(v))[cols] * 1.e-6
    values = costs(design, np.vstack([v, v + delta, v - delta]))
    grad = np.zeros_like(v)
    grad[cols] = (values[1:7] - values[7:]) / 2.e-6
    return float(values[0]), grad
