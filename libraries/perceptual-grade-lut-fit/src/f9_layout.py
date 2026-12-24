"""Shared F9 locations in neutral J, with ordered continuous and half-stop grids."""

from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.stats import qmc

from . import control_landmarks as anchors, control_toning, tone


NAMES = (
    "tone_shadows", "tone_midtones", "toning_shadows", "toning_low_midtones", "toning_midtones",
    "shadow_transition", "black_endpoint", "tone_peak", "toning_highlights", "black_fraction",
    "saturation_pivot", "toning_exponent", "tangent_exponent", "compression_shape",
)
# A fade linked to both midtones needs just one of the two fade tags.
TIES = tuple(tuple(sorted(x for x in combination if x))
             for combination in product(("", "midtones"), ("", "fade-tone", "fade-toning"), ("", "highlights"))
             if combination[:2] != ("midtones", "fade-toning"))
SHAPES = ((.5, 1., 1.5, 2.), (1., 2., 3., 4.), (.25, .5, 1., 2., 4.))
EV = (0, 1, 2, 3, 4, 7, 8)
STEPS = (.5, .5, .5, .5, .5, 5., 5., .5, .5, .125, .05)
EPS = 1.e-6
_GAP = anchors.GAP
# Define both Shadows before Midtones, then choose Lower Midtones between
# the two Toning locations. All users of the layout share this ordering.
_ORDER = (0, 2, 1, 4, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13)


def _ev(j):
    return np.log2(control_toning.nits(j) / tone.INPUT_WHITE_NITS)


def _native(i, value):
    return anchors.neutral(tone.INPUT_WHITE_NITS * np.exp2(value)) if i in EV else value


def grid_values(design):
    """Report seven neutral positions in stops and the other four in native units."""
    values = np.asarray(design.locations, dtype=float).copy()
    values[list(EV)] = _ev(values[list(EV)])
    return values.tolist()


class Domain:
    """One independent coordinate for each distinct fitted constant.

    All positions have a known interval once their predecessors in _ORDER
    are fixed. Carry the Jacobian of this small triangular map on the host.
    The large compiled pixel programs only see native numeric parameters.
    """

    def __init__(self, design, *, continuous_shapes=False, expanded=False):
        ties = tuple(sorted(design.ties))
        if ties not in TIES:
            raise ValueError("Incompatible shared F9 locations")
        self.owner = np.arange(len(NAMES))
        if "midtones" in ties:
            self.owner[4] = 1
        if "fade-tone" in ties or "fade-toning" in ties:
            self.owner[6] = 1 if "fade-tone" in ties else 4
        if "highlights" in ties:
            self.owner[8] = 7
        self.active = tuple(i for i in range(len(NAMES) if continuous_shapes else 11)
                            if self.owner[i] == i and (i != 9 or design.black == "current"))
        self.base = np.array([*design.locations, *design.shapes], dtype=float)
        if design.black != "current":
            self.base[9] = 0.
        low, high = anchors.LOW, anchors.HIGH
        self.lo = np.array([*low, low[0], 2 * _GAP, low[1], 1., 35., anchors.neutral(500.), 105.,
                            0., .01, .5, 1., .25])
        self.hi = np.array([*high, high[0], 100. - 2 * _GAP, high[1], 100., 80., anchors.neutral(2500.),
                            300., .875, .99, 2., 4., 4.])
        if expanded:
            # Tone has to admit an identity reset at the chosen destinations.
            # Toning has no source-nits controls. White and its ordering stay fixed.
            peak = 40000. if "highlights" in design.ranges else tone.UPPER[2]
            self.lo[2:5] = _GAP * np.arange(1, 4)
            self.hi[2:5] = 100. - _GAP * np.arange(3, 0, -1)
            self.lo[6:11] = [1., anchors.neutral(tone.LOWER[2]), 100. + _GAP, 0., .001]
            self.hi[6:] = [160., anchors.neutral(peak), 450., .9375, .999, 4., 8., 8.]
            self.lo[13] = .125
        for j, i in enumerate(self.owner):
            self.lo[i] = max(self.lo[j], self.lo[i])
            self.hi[i] = min(self.hi[j], self.hi[i])
        # The edges reserve all necessary gaps even while the intervening
        # Lower Midtones knot is still unset.
        m = self.owner[4]
        self.edges = ((0, 1, _GAP), (2, m, 2 * _GAP), (2, 3, _GAP), (3, m, _GAP))
        self.hi[0] = min(self.hi[0], self.hi[1] - _GAP)
        self.hi[2] = min(self.hi[2], self.hi[m] - 2 * _GAP)
        self.hi[3] = min(self.hi[3], self.hi[m] - _GAP)
        self.index = {i: k for k, i in enumerate(self.active)}

    def _interval(self, v, i, *, conditional=False):
        lo, hi = self.lo[i], self.hi[i]
        left = right = None
        for j, k, gap in self.edges:
            if k == i and (conditional or j != 3) and v[j] + gap > lo:
                lo, left = v[j] + gap, j
            if j == i and (conditional or k == self.owner[4] and i == 3) and v[k] - gap < hi:
                hi, right = v[k] - gap, k
        return lo, hi, left, right

    def unit(self):
        v = self.base.copy()
        start = np.empty(len(self.active))
        for i in _ORDER:
            if i in self.index:
                lo, hi, _, _ = self._interval(v, i)
                v[i] = np.clip(v[i], lo, hi)
                start[self.index[i]] = (v[i] - lo) / (hi - lo) if hi > lo else .5
        return start

    def unpack(self, unit):
        """Return [11 native constants, 3 shapes] and its Jacobian."""
        v = self.base.copy()
        jac = np.zeros((len(v), len(self.active)))
        for i in _ORDER:
            if i in self.index:
                lo, hi, left, right = self._interval(v, i)
                k = self.index[i]
                u = unit[k]
                v[i] = lo + (hi - lo) * u
                jac[i, k] = hi - lo
                if left is not None:
                    jac[i] += (1. - u) * jac[left]
                if right is not None:
                    jac[i] += u * jac[right]
        return v[self.owner], jac[self.owner]

    def valid(self, values):
        if not np.isfinite(values).all() or not np.array_equal(values[self.owner], values):
            return False
        for i in self.active:
            lo, hi, _, _ = self._interval(values, i, conditional=True)
            if not lo - 1.e-10 <= values[i] <= hi + 1.e-10:
                return False
        return True

    def hits(self):
        """Distance on both the search box and actual one-coordinate slices."""
        v = self.base
        if not self.valid(v):
            raise ValueError("Invalid shared F9 layout for the selected domain")
        names = []
        for i in self.active:
            for conditional in (False, True):
                lo, hi, _, _ = self._interval(v, i, conditional=conditional)
                if min(v[i] - lo, hi - v[i]) <= EPS * (hi - lo) + 1.e-13:
                    names.append(NAMES[i])
                    break
        return names


def independent(design):
    return Domain(design).active


def boundaries(design, *, continuous_shapes=False, expanded=False):
    return Domain(design, continuous_shapes=continuous_shapes, expanded=expanded).hits()


def updated(design, values):
    return replace(design, locations=tuple(map(float, values[:11])), shapes=tuple(map(float, values[11:])))


@lru_cache(maxsize=1)
def _draws():
    return qmc.Sobol(len(NAMES), scramble=True, seed=944).random_base2(3)


def seed(design, index=0, *, continuous_shapes=False, expanded=False):
    """Use the supplied placement followed by local and wider Sobol draws."""
    if not 0 <= index < 8:
        raise ValueError("Expected one of eight F9 placement seeds")
    domain = Domain(design, continuous_shapes=continuous_shapes, expanded=expanded)
    if index == 0 and domain.valid(domain.base):
        return updated(design, domain.base)
    start = domain.unit()
    if index:
        weight = .125 if index < 4 else .4
        start = (1. - weight) * start + weight * _draws()[index, list(domain.active)]
    return updated(design, domain.unpack(start)[0])


def _choices(domain, i):
    lo, hi = domain.lo[i], domain.hi[i]
    if i in EV:
        lo, hi = _ev(np.array([lo, hi]))
    s = STEPS[i]
    ticks = np.arange(np.ceil(lo / s - 1.e-10), np.floor(hi / s + 1.e-10) + 1.) * s
    return ticks, _native(i, ticks)


def snap(design, *, expanded=False):
    """Minimize summed squared grid distances subject to ordering and ties."""
    domain = Domain(design, expanded=expanded)
    desired = grid_values(design)
    ticks = {i: _choices(domain, i) for i in domain.active}
    cost = {i: ((steps - desired[i]) / STEPS[i])**2 for i, (steps, _) in ticks.items()}
    v = domain.base.copy()
    for i, (_, choices) in ticks.items():
        v[i] = choices[np.argmin(cost[i])]
    if not domain.valid(v[domain.owner]):
        # Condition on each possible Midtones choice. Its two preceding
        # Toning levels and preceding Tone source can then be chosen separately.
        m = domain.owner[4]
        a, b, c = (ticks[i][1] for i in (0, 2, 3))
        tint_cost = np.where(b[:, None] + _GAP <= c, cost[2][:, None] + cost[3], np.inf)
        for i in sorted({1, m}):
            best = np.inf
            for n, value in enumerate(ticks[i][1]):
                total = cost[i][n]
                proposal = v.copy()
                proposal[i] = value
                if i == 1:
                    left = np.where(a + _GAP <= value, cost[0], np.inf)
                    proposal[0] = a[left.argmin()]
                    total += left.min()
                if i == m:
                    left = np.where(c + _GAP <= value, tint_cost, np.inf)
                    k, j = np.unravel_index(left.argmin(), left.shape)
                    proposal[2], proposal[3] = b[k], c[j]
                    total += left[k, j]
                if total < best:
                    best, selected = total, proposal
            if not np.isfinite(best):
                raise ValueError("No feasible ordered F9 rounding")
            v = selected
    if not domain.valid(v[domain.owner]):
        raise ValueError("Rounded F9 layout violates the selected domain")
    return updated(design, v[domain.owner])


def neighbors(design, index, *, expanded=False):
    """Step exactly one grid tick in either direction without moving other parameters."""
    domain = Domain(design, expanded=expanded)
    if index not in domain.active:
        return None, None
    step = STEPS[index]
    center = grid_values(design)[index] / step
    if not np.isclose(center, np.rint(center), rtol=0., atol=1.e-8):
        raise ValueError("Expected a rounded shared F9 layout")
    pair = []
    for offset in (-1, 1):
        v = domain.base.copy()
        v[index] = _native(index, step * (np.rint(center) + offset))
        v = v[domain.owner]
        pair.append(updated(design, v) if domain.valid(v) else None)
    return tuple(pair)
