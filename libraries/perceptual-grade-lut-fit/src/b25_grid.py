"""Training-only photographic rounding of the fourteen independent B25 landmarks."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import ceil, floor, log2

import numpy as np

from . import b09_layout, b25_layout as layout, control_landmarks, control_toning, tone


WHITE = tone.INPUT_WHITE_NITS
WIDTH = 8
GROUPS = (("tone", (0, 1, 7)), ("toning", (2, 3, 4, 8)), ("regional", (11, 12, 13, 14)),
          ("regional_peak", (15,)), ("black_and_pivot", (6, 10)))
SPECIAL = {i: .18 * WHITE if i in (0, 1, 2, 3, 4) else 1000. for i in layout.EV}
ANCHORS = {i: log2(nits / WHITE) for i, nits in SPECIAL.items()}


def step(i, level):
    if i in layout.EV:
        return (.5, .25, .125)[level]
    if i == 6:
        return (5., 5., 2.5)[level]
    return (.05, .025, .0125)[level]


def _tick(n, stride):
    return round(n * stride, 6)


def _snap(value, stride):
    return _tick(floor(value / stride + .5), stride)


def _shift(point, cols, values):
    result = list(point)
    for i, value in zip(cols, values, strict=True):
        result[i] = value
    return tuple(result)


def _record(point, level):
    grid, special, fine, refined = {}, [], [], []
    for i in layout.ACTIVE:
        name, value = layout.NAMES[i], point[i]
        grid[name] = value
        if value == ANCHORS.get(i):
            special.append(name)
        elif value != _snap(value, step(i, level)):
            raise ValueError(f"Off-grid B25 coordinate {name}")
        elif value != _snap(value, step(i, 0)):
            fine.append(name)
            if value != _snap(value, step(i, 1)):
                refined.append(name)
    return dict(grid=grid, fine=fine, refined=refined, special=special)


@lru_cache(maxsize=512)
def _neutral(i, ev):
    return float(control_landmarks.neutral(SPECIAL[i] if ev == ANCHORS[i] else WHITE * 2.**ev))


class Grid:
    def __init__(self, design, level, *, domain=None):
        if level not in (0, 1, 2):
            raise ValueError("Invalid B25 grid level")
        self.design = design
        self.level = level
        self.domain = layout.Domain(design) if domain is None else domain
        self.peak_limits = layout.PEAK if domain is None else domain.peak_limits
        v = self.domain.base.copy()
        if not self.domain.valid(v):
            raise ValueError("Invalid unrounded placement")
        ev = list(layout.EV)
        v[ev] = np.log2(control_toning.nits(v[ev]) / WHITE)
        # Keep exact grey or 1000 nits when refining a shortlisted layout.
        for i in ev:
            if abs(v[i] - ANCHORS[i]) <= 1.e-12:
                v[i] = ANCHORS[i]
        self.source = tuple(map(float, v))
        self._widths = lru_cache(maxsize=4096)(self._minimum_widths)

    def native(self, point):
        v = np.array(point)
        for i in layout.EV:
            v[i] = _neutral(i, point[i])
        return v

    def direct(self):
        point = list(self.source)
        for i in layout.ACTIVE:
            if point[i] != ANCHORS.get(i):
                point[i] = _snap(point[i], step(i, self.level))
        return tuple(point)

    def _minimum_widths(self, low, mid):
        # For fixed endpoints the peak curvature of each half scales as
        # 1/width. Evaluate both ramps once, then solve for feasible bends.
        levels = low, (low + mid) / 2., mid, (mid + 1.) / 2., 1.
        peaks = b09_layout.peaks(replace(self.design, saturation=levels))
        return (max(.05 + 2.e-6, peaks[0] * (mid - low) / 30.),
                max(.10 + 2.e-6, peaks[2] * (1. - mid) / 30.))

    def legal(self, point):
        if not self.domain.interior(self.native(point)):
            return False
        a, b, c, d = point[11:15]
        left, right = self._widths(a, c)
        return bool(min(b - a, c - b) >= left - 1.e-12 and min(d - c, 1. - d) >= right - 1.e-12)

    def _nearest_levels(self):
        # The continuous solution may be far outside the curvature gate.
        # Enumerate endpoint pairs and project each bend independently.
        stride = step(11, self.level)
        low, lower, mid, upper = self.source[11:15]
        pairs = []
        gap = round(.10 / stride)
        for j in range(gap, round(.80 / stride) + 1):
            for i in range(1, j - gap + 1):
                a, c = _tick(i, stride), _tick(j, stride)
                pairs.append(((a - low)**2 + (c - mid)**2, a, c))
        best = float("inf")
        levels = None
        for distance, a, c in sorted(pairs):
            if distance > best:
                break
            left, right = self._widths(a, c)
            lo = _tick(ceil((left - 1.e-12) / stride), stride)
            hi = _tick(ceil((right - 1.e-12) / stride), stride)
            if c - a < 2. * lo - 1.e-12 or 1. - c < 2. * hi - 1.e-12:
                continue
            b = _snap(min(max(lower, a + lo), c - lo), stride)
            d = _snap(min(max(upper, c + hi), 1. - hi), stride)
            total = distance + (lower - b)**2 + (upper - d)**2
            if total < best:
                best, levels = total, (a, b, c, d)
        if levels is None:
            raise ValueError("No regional grid meets the curvature cap")
        return levels

    def nearest(self):
        direct = self.direct()
        if self.legal(direct):
            return direct
        point = _shift(self.source, (11, 12, 13, 14), self._nearest_levels())
        # Repair rounding collisions independently in each ordered group.
        for group in ((15,), (0, 1), (2, 3, 4), (6,), (7,), (8,), (10,)):
            options = []
            for i in group:
                stride = step(i, self.level)
                ticks = {_snap(direct[i] + j * stride, stride) for j in range(-3, 4)}
                options.append(sorted(ticks | {direct[i]}))
            proposals = (_shift(point, group, values) for values in product(*options))
            distance = lambda p: sum((p[i] - self.source[i])**2 for i in group)
            # Other groups still contain the continuous layout and may
            # themselves require an inward tick. Repair this group first.
            bounds = self.domain.knots
            def interior_group(candidate):
                native = self.native(candidate)
                for i in group:
                    lo, hi = self.peak_limits if i == 15 else bounds._interval(native, i, conditional=True)[:2]
                    if min(native[i] - lo, hi - native[i]) <= 1.e-6 * (hi - lo) + 1.e-13:
                        return False
                return True
            point = next(p for p in sorted(proposals, key=distance) if interior_group(p))
        if not self.legal(point):
            raise ValueError("No interior photographic grid near the placement")
        return point

    def moves(self, point, cols):
        options = []
        for i in cols:
            stride = step(i, self.level)
            center = floor(point[i] / stride + .5)
            values = {_tick(center + j, stride) for j in (-1, 0, 1)}
            values.add(point[i])
            if i in ANCHORS and abs(point[i] - ANCHORS[i]) <= stride:
                values.add(ANCHORS[i])
            options.append(sorted(values))
        for values in product(*options):
            other = _shift(point, cols, values)
            if self.legal(other):
                yield other


def search(d, level, screen, *, domain=None):
    """Two sweeps of eight retained layouts, using only sampled training scores."""
    grid = Grid(d, level, domain=domain)
    direct, nearest = grid.direct(), grid.nearest()
    seeds = {nearest}
    if level != 2:
        for i, ev in ANCHORS.items():
            point = _shift(nearest, (i,), (ev,))
            if grid.legal(point):
                seeds.add(point)
    scores, adjusted = {}, {}

    def shortlist(proposals):
        points = sorted(proposals)
        if points:
            ratios = screen.scores([grid.native(p) for p in points])
            scores.update((p, float(r)) for p, r in zip(points, ratios, strict=True))
        return sorted(points, key=lambda p: (scores[p], p))

    def rank(p):
        if p not in adjusted:
            adjusted[p] = float(screen.adjust(grid.native(p)))
        return adjusted[p], p

    frontier = sorted(shortlist(seeds), key=rank)[:WIDTH]
    history = []
    for sweep in (1, 2):
        for name, cols in GROUPS:
            proposals = {p for current in frontier for p in grid.moves(current, cols) if p not in scores}
            trials = shortlist(proposals)[:WIDTH]
            frontier = sorted(set(frontier + trials), key=rank)[:WIDTH]
            history.append(dict(sweep=sweep, group=name, proposals=len(proposals), adjusted=len(trials),
                                best=_record(frontier[0], level)["grid"], ratio=adjusted[frontier[0]]))
    if not np.isfinite([*scores.values(), *adjusted.values()]).all():
        raise ValueError("Nonfinite rounding score")
    # Retain an infeasible direct snap for diagnosis without ever rendering it.
    candidates = [dict(**_record(p, level), level=level, direct=p == direct, nearest=p == nearest,
                       legal=grid.legal(p), v=grid.native(p).tolist(), ratio=scores.get(p),
                       adjusted_ratio=adjusted.get(p)) for p in sorted(set(adjusted) | {direct})]
    return dict(level=level, source=grid.domain.base.tolist(), history=history, candidates=candidates)


def choose(studies, limit=6):
    """Keep distinct training finalists, including exact photographic alternatives."""
    if not studies or not 1 <= limit <= 6:
        raise ValueError("Expected B25 grids and one to six finalists")
    refine = studies[0]["level"] == 2
    if any((s["level"] == 2) != refine or (not refine and s["source"] != studies[0]["source"])
           for s in studies):
        raise ValueError("Mismatched B25 grid studies")
    pool = sorted((r for s in studies for r in s["candidates"] if r["legal"] and
                   (not refine or r["refined"])), key=lambda r: (r["adjusted_ratio"], r["v"]))
    picks = []

    def take(label, choices):
        for r in choices:
            if len(picks) < limit and all(other["v"] != r["v"] for other in picks):
                picks.append(dict(r, label=label))
                break

    if not refine:
        for level, name in enumerate(("coarse", "fine")):
            take("Nearest " + name, (r for r in pool if r["level"] == level and r["nearest"]))
            take("Grouped " + name, (r for r in pool if r["level"] == level))
        for label, nits in (("18% grey", .18 * WHITE), ("1,000 nits", 1000.)):
            names = {layout.NAMES[i] for i, value in SPECIAL.items() if value == nits}
            take(label, (r for r in pool if names.intersection(r["special"])))
    for r in pool:
        if len(picks) == limit:
            break
        take("Local refinement" if refine else "Training alternative", [r])
    return picks


def neighbors(d, candidate, screen, *, domain=None):
    """One-axis probes use the nearest finer tick if the physical domain blocks a side."""
    grid = Grid(d, candidate["level"], domain=domain)
    point = _shift(grid.source, layout.ACTIVE, (candidate["grid"][layout.NAMES[i]] for i in layout.ACTIVE))
    if not grid.legal(point) or grid.native(point).tolist() != candidate["v"]:
        raise ValueError("Mismatched B25 finalist")
    result = {}
    for i in layout.ACTIVE:
        name = layout.NAMES[i]
        sides = result[name] = {}
        for direction, sign in (("lower", -1), ("upper", 1)):
            for level in range(3):
                stride = step(i, level)
                if point[i] != ANCHORS.get(i) and _snap(point[i], stride) != point[i]:
                    continue
                value = _tick(sign * (floor(sign * point[i] / stride + 1.e-9) + 1), stride)
                p = _shift(point, (i,), (value,))
                native = grid.native(p)
                # B25 reports any physical neighbor, including a curvature
                # failure. New studies only measure fully eligible neighbors.
                eligible = grid.domain.valid(native) if domain is None else grid.legal(p)
                if eligible:
                    sides[direction] = dict(value=value, legal=grid.legal(p), ratio=float(screen.score(native)))
                    break
            else:
                sides[direction] = dict(value=None, legal=False, ratio=None)
    return result
