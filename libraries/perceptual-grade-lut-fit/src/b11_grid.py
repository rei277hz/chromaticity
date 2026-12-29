"""Photographic grids for the independent B10-008 constants."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import floor, log2

import numpy as np

from . import b08_layout, b09_layout, b11_model, control_landmarks, f9_layout, tone

INDICES = (*range(9), 10, 14, 15, 16, 17, 19)
NAMES = tuple(b08_layout.NAMES[i] for i in INDICES)
AXES = tuple(range(len(INDICES)))
WHITE = tone.INPUT_WHITE_NITS
EV = f9_layout.EV
SPECIAL = {1: .18 * WHITE, 4: .18 * WHITE, 7: 1000., 8: 1000.}
ANCHORS = {i: log2(nits / WHITE) for i, nits in SPECIAL.items()}
GROUPS = (("tone", (0, 1, 7)), ("toning", (2, 3, 4, 8)), ("regional", (10, 11, 12, 13)),
          ("black-transition", (5, 6)), ("pivots", (9, 14)))


def steps(fine):
    return tuple((.25 if fine else .5) if i in EV else 5. if i in (5, 6) else
                 (.025 if fine else .05) for i in AXES)


def tick(n, step):
    return round(n * step, 6)


def snap(value, step):
    return tick(floor(value / step + .5), step)


def record(point):
    grid = dict(zip(NAMES, point, strict=True))
    special = [NAMES[i] for i, ev in ANCHORS.items() if point[i] == ev]
    for (name, v), step in zip(grid.items(), steps(True), strict=True):
        if name not in special and snap(v, step) != v:
            raise ValueError(f"Off-grid B11 coordinate {name}")
    fine = [name for (name, v), step in zip(grid.items(), steps(False), strict=True)
            if name not in special and snap(v, step) != v]
    return dict(grid=grid, fine=fine, special=special)


def shifted(point, cols, values):
    result = list(point)
    for i, value in zip(cols, values, strict=True):
        result[i] = value
    return tuple(result)


class Grid:
    def __init__(self, source):
        self.design = b11_model.Design.read(source.fields())
        self.domain = b09_layout.Domain(self.design, expanded=True)
        if self.domain.active != INDICES or self.design.ties:
            raise ValueError("Expected 15 independent B11 constants")
        values = self.domain.base.copy()
        values[:11] = f9_layout.grid_values(self.design)
        self.source = tuple(float(values[i]) for i in INDICES)

    def direct(self, fine):
        return tuple(snap(x, step) for x, step in zip(self.source, steps(fine), strict=True))

    def native(self, point):
        values = self.domain.base.copy()
        for i, k in enumerate(INDICES):
            v = point[i]
            if i in EV:
                nits = SPECIAL[i] if v == ANCHORS.get(i) else WHITE * 2.**v
                v = control_landmarks.neutral(nits)
            values[k] = v
        return values

    def model(self, point):
        v = self.native(point)
        if not self.domain.valid(v):
            raise ValueError("Infeasible B11 grid")
        return b09_layout.updated(self.design, v)

    @lru_cache(maxsize=1024)
    def peak(self, levels):
        return float(max(b09_layout.peaks(replace(self.design, saturation=(*levels, 1.)))))

    def legal(self, point):
        if not self.domain.valid(self.native(point)):
            return False
        return (WHITE * 2.**point[0] >= 8. * self.design.source_floor - 1.e-12
                and 1. - point[13] >= .10 - 1.e-12 and self.peak(point[10:14]) <= 15. + 1.e-12)

    def moves(self, point, cols, fine):
        options = []
        for i in cols:
            step = steps(fine)[i]
            center = floor(point[i] / step + .5)
            values = {tick(center + j, step) for j in (-1, 0, 1)}
            if i in ANCHORS:
                values.add(ANCHORS[i])
            options.append(sorted(values))
        for values in product(*options):
            other = shifted(point, cols, values)
            if self.legal(other):
                yield other

    def nearest_legal(self, fine):
        direct = self.direct(fine)
        # With the current independent layout, only the four regional locations
        # can conflict after nearest rounding. Minimize distance jointly.
        candidates = self.moves(direct, (10, 11, 12, 13), fine)
        return min(candidates, key=lambda p: (sum((p[i] - self.source[i])**2 for i in range(10, 14)), p))

    def supported(self, point):
        """A trial is usable only if both independent directions can be measured."""
        for i, step in enumerate(steps(True)):
            for sign in (-1, 1):
                value = tick(sign * (floor(sign * point[i] / step + 1.e-9) + 1), step)
                if not self.domain.valid(self.native(shifted(point, [i], [value]))):
                    return False
        return True

    def neighbors(self, point, score):
        # One tick on the axis's own grid, or the finer tick if the coarse
        # neighbor falls outside the physical domain. Do not hide shape failures.
        results = {}
        fine_axes = record(point)["fine"]
        for i, name in enumerate(NAMES):
            pairs = {}
            for side, sign in (("lower", -1), ("upper", 1)):
                x = point[i]
                for fine in (name in fine_axes, True):
                    step = steps(fine)[i]
                    v = tick(sign * (floor(sign * x / step + 1.e-9) + 1), step)
                    neighbor = shifted(point, [i], [v])
                    if self.domain.valid(self.native(neighbor)):
                        break
                else:
                    raise ValueError(f"No {side} neighbor for {name}")
                pairs[side] = dict(value=v, ratio=score(neighbor), legal=self.legal(neighbor))
            results[name] = pairs
        return results
