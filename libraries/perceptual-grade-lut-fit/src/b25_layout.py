"""Fourteen independent T17 landmarks in the shared placement solver."""
from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from . import b09_layout, b25_model, control_landmarks, f9_layout, tone


# The knot adapter keeps two unused slots for the historical Density
# transition and Black fraction. Neither has an optimizer coordinate.
NAMES = ("tone_low_midtones", *f9_layout.NAMES[1:11], "saturation_low", "saturation_lower_bend",
         "saturation_mid", "saturation_upper_bend", "regional_peak")
ACTIVE = (0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15)
EV = (*f9_layout.EV, 15)
PEAK = (b25_model.MIN_REGIONAL_PEAK, control_landmarks.neutral(10000.))


class Domain:
    active = ACTIVE

    def __init__(self, design, *, continuous_shapes=False, expanded=True):
        if continuous_shapes or design.ties:
            raise ValueError("B25 fits independent landmarks with fixed curve shapes")
        self.base = np.array([*design.locations, *design.saturation[:4], design.regional_peak])
        # Allow the entire neutral-reset range. The old -6 EV placement
        # floor trapped Low Midtones despite ample physical slider travel.
        d = self.knots = f9_layout.Domain(design, expanded=True)
        d.lo[0] = control_landmarks.neutral(tone.LOWER[0])
        d.hi[1] = min(d.hi[1], 100. - control_landmarks.GAP)
        d.active = ACTIVE[:9]
        d.index = {i: k for k, i in enumerate(d.active)}

    def valid(self, values):
        v = np.asarray(values)
        if v.shape != (16,) or not np.array_equal(v[[5, 9]], self.base[[5, 9]]):
            return False
        return (self.knots.valid(np.r_[v[:11], self.knots.base[11:]]) and v[11] >= 0.
                and np.all(np.diff(np.r_[v[11:15], 1.]) >= np.array([.05, .05, .10, .10]) - 1.e-12)
                and PEAK[0] <= v[15] <= PEAK[1])

    def interior(self, values):
        if not self.valid(values):
            return False
        v = np.asarray(values)
        for i in self.knots.active:
            lo, hi, *_ = self.knots._interval(v, i, conditional=True)
            if min(v[i] - lo, hi - v[i]) <= f9_layout.EPS * (hi - lo) + 1.e-13:
                return False
        return (v[11] > f9_layout.EPS
                and np.all(np.diff(np.r_[v[11:15], 1.]) > np.array([.05, .05, .10, .10]) + f9_layout.EPS)
                and min(v[15] - PEAK[0], PEAK[1] - v[15]) > f9_layout.EPS * (PEAK[1] - PEAK[0]))

    def unit(self):
        a, b, c, d, peak = self.base[11:]

        def relative(x, lo, hi):
            return (x - lo) / (hi - lo) if hi > lo + 1.e-14 else .5

        return np.clip(np.r_[self.knots.unit(), relative(a, 0., c - .1), relative(b, a + .05, c - .05),
                             relative(c, .1, .8), relative(d, c + .1, .9), relative(peak, *PEAK)], 0., 1.)

    def unpack(self, unit):
        """Return native positions and their Jacobian with respect to 14 unit coordinates."""
        v, jac = self.base.copy(), np.zeros((len(NAMES), len(ACTIVE)))
        values, partial = self.knots.unpack(unit[:9])
        v[:11], jac[:11, :9] = values[:11], partial[:11]
        # Place the shared neutral position c, then the shadow plateau a
        # and finally the two independent bends, reserving both half-widths.
        a, b, c, d, peak = unit[9:]
        v[13] = .1 + .7 * c
        jac[13, 11] = .7
        v[11] = a * (v[13] - .1)
        jac[11] = a * jac[13]
        jac[11, 9] = v[13] - .1
        v[12] = v[11] + .05 + b * (v[13] - v[11] - .1)
        jac[12] = (1. - b) * jac[11] + b * jac[13]
        jac[12, 10] = v[13] - v[11] - .1
        v[14] = v[13] + .1 + d * (.8 - v[13])
        jac[14] = (1. - d) * jac[13]
        jac[14, 12] = .8 - v[13]
        jac[15, 13] = PEAK[1] - PEAK[0]
        v[15] = PEAK[0] + peak * jac[15, 13]
        return v, jac


def updated(design, values):
    return replace(design, locations=tuple(map(float, values[:11])),
                   saturation=(*map(float, values[11:15]), 1.), regional_peak=float(values[15]))


def boundaries(design, **kwargs):
    domain = Domain(design, **kwargs)
    if not domain.valid(domain.base):
        raise ValueError("Invalid B25 placement")
    hits = domain.knots.hits()
    names = [NAMES[f9_layout.NAMES.index(name)] for name in hits]
    for i, u in zip(ACTIVE[9:], domain.unit()[9:], strict=True):
        if min(u, 1. - u) <= f9_layout.EPS:
            names.append(NAMES[i])
    for i, width, minimum in zip(range(11, 15), np.diff(design.saturation), (.05, .05, .1, .1), strict=True):
        if width <= minimum + f9_layout.EPS:
            names.extend(NAMES[j] for j in (i, i + 1) if j < 15 and NAMES[j] not in names)
    return names


def regularizer(design, v):
    """Use B09's soft curvature target, with its original native slot order."""
    cost, grad = b09_layout.regularizer(design, np.r_[v[:11], design.shapes, v[11:15], 1.])
    return cost, np.r_[grad[:11], grad[14:18], 0.]


def seed(design, index):
    """Original B22 placement, two local offsets and one wider Sobol draw."""
    if index not in range(4):
        raise ValueError("Expected one of four B25 placement seeds")
    if index == 0:
        return design
    domain = Domain(design)
    sample = qmc.Sobol(len(ACTIVE), scramble=True, seed=944).random_base2(2)[index]
    weight = .125 if index < 3 else .4
    values, _ = domain.unpack((1. - weight) * domain.unit() + weight * sample)
    return updated(design, values)
