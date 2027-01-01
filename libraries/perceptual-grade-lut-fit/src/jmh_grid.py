"""Round eleven JMh positions using training data, with all three peaks fixed."""
from functools import lru_cache
from itertools import product
from math import ceil, floor, log, log2

import numpy as np

from . import b02_color, ok_model, ok_place, pg01_spec as spec


WHITE = spec.REFERENCE
GREY = log2(.18)
PEAK = log2(1000. / WHITE)
FIXED = (2, 6, 13)
EV = (0, 1, 3, 4, 5)
ACTIVE = (*EV, 7, 8, 9, 10, 11, 12)
WIDTH = 8
# Within each block the conditional interval must depend only on earlier positions.
GROUPS = (("tone", (0, 1)), ("toning", (3, 4, 5)),
          ("regional", (11, 9, 10, 12)), ("black_and_pivot", (7, 8)))


def step(i, level):
    if i in EV:
        return (.5, .25, .125)[level]
    if i == 7:
        return (5., 5., 2.5)[level]
    if i == 8:
        return (.05, .01, .005)[level]
    if 9 <= i <= 12:
        return (.05, .025, .0125)[level]
    raise ValueError("Fixed peaks have no grid step")


@lru_cache(maxsize=512)
def _height(ev):
    nits = 1000. if ev == PEAK else .18 * WHITE if ev == GREY else WHITE * 2.**ev
    return float(ok_model.neutral(nits, "jmh"))


@lru_cache(maxsize=512)
def _ev(height):
    value = log2(float(ok_model.nits(height, "jmh")) / WHITE)
    # Preserve exact anchors and ordinary ticks across the J to nits round trip.
    for anchor in (PEAK, GREY, round(8. * value) / 8.):
        if abs(value - anchor) < 1.e-12:
            return anchor
    return value


@lru_cache(maxsize=8)
def _domain(expansion):
    if float(b02_color._axis(_height(PEAK))[1]) != 1.:
        raise ValueError("The JMh regional peak would require a blended lightness axis")
    return ok_place.Domain(ok_model.design("jmh"), expansion=expansion)


def _inside(i, native, domain):
    lo, hi, _, _ = domain.interval(i, native)
    x = native[i]
    if i == 8:
        if x <= 0.:
            return False
        lo, x, hi = log(lo), log(x), log(hi)
    return min(x - lo, hi - x) > ok_place.GUARD * (hi - lo) + 1.e-13


def legal(layout, expansion=0):
    """Use conditional interior limits, including the log-scaled raw saturation pivot."""
    domain = _domain(expansion)
    return (domain.valid(layout) and all(abs(layout[i] - _height(PEAK)) < 1.e-11 for i in FIXED)
            and all(_inside(i, layout, domain) for i in ACTIVE))


def _point(layout):
    return tuple(_ev(v) if i in EV or i in FIXED else float(v) for i, v in enumerate(layout))


def _native(point):
    return [_height(v) if i in EV or i in FIXED else v for i, v in enumerate(point)]


def _move(point, indices, values):
    result = list(point)
    for i, value in zip(indices, values, strict=True):
        result[i] = value
    return tuple(result)


def _tick(n, stride):
    return round(n * stride, 6)


def _snap(value, stride):
    return _tick(floor(value / stride + .5), stride)


def _direct(source, level):
    return _move(source, ACTIVE, (GREY if i in EV and source[i] == GREY
                                  else _snap(source[i], step(i, level)) for i in ACTIVE))


def _nearest(source, level, domain, minimum_black):
    """Project each ordered block onto the closest interior grid in squared tick distance."""
    native = _native(source)
    for _, block in GROUPS:
        best = None

        def visit(k, cost, prefix):
            nonlocal best
            if k == len(block):
                best = cost, prefix
                return
            i = block[k]
            lo, hi, _, _ = domain.interval(i, native)
            if i == 7:
                lo = max(lo, minimum_black)
            if i in EV:
                lo, hi = _ev(lo), _ev(hi)
            stride = step(i, level)
            values = [_tick(n, stride) for n in range(ceil(lo / stride), floor(hi / stride) + 1)]
            if i in EV and source[i] == GREY:
                values.append(GREY)
            for v in sorted(values, key=lambda x: abs(x - source[i])):
                distance = cost + ((v - source[i]) / stride)**2
                if best is not None and distance >= best[0]:
                    break
                native[i] = _height(v) if i in EV else v
                if _inside(i, native, domain):
                    visit(k + 1, distance, (*prefix, v))

        visit(0, 0., ())
        if best is None:
            raise ValueError("No interior rounded JMh positions")
        source = _move(source, block, best[1])
        native = _native(source)
    return source


def _moves(point, block, level, expansion):
    choices = []
    for i in block:
        stride = step(i, level)
        center = floor(point[i] / stride + .5)
        values = {_tick(center + j, stride) for j in (-1, 0, 1)}
        if i in EV and abs(point[i] - GREY) <= stride:
            values.add(GREY)
        choices.append(sorted(values))
    for values in product(*choices):
        candidate = _move(point, block, values)
        if legal(_native(candidate), expansion):
            yield candidate


def _curvature(point):
    # Each half is a scaled 2t³−t⁴. The peak second derivative is 3
    # before the two width factors and the full ±2-stop edit.
    a, b, c, d = point[9:13]
    return 6. / min((c - a) * min(b - a, c - b), (1. - c) * min(d - c, 1. - d))


def _record(point, level):
    fine, refined, special = [], [], []
    grid = dict(zip(ok_place.NAMES, point, strict=True))
    for i, name in enumerate(ok_place.NAMES):
        value = point[i]
        if i in FIXED and value == PEAK or i in EV and value == GREY:
            special.append(name)
        elif i in FIXED or _snap(value, step(i, level)) != value:
            raise ValueError(f"Off-grid JMh landmark {name}")
        elif _snap(value, step(i, 0)) != value:
            fine.append(name)
            if _snap(value, step(i, 1)) != value:
                refined.append(name)
    return dict(grid=grid, fine=fine, refined=refined, special=special, layout=_native(point),
                curvature=_curvature(point), level=level)


def search(layout, level, screen, expansion=0, *, minimum_black=0.):
    """Two grouped sweeps. Invalid snaps never enter either training screen."""
    if level not in (0, 1, 2):
        raise ValueError("Invalid JMh grid level")
    domain = _domain(expansion)
    if not domain.valid(layout):
        raise ValueError("Invalid continuous JMh layout")
    source = _move(_point(layout), FIXED, (PEAK,) * len(FIXED))
    direct = _direct(source, level)
    direct_legal = direct[7] >= minimum_black and legal(_native(direct), expansion)
    nearest = direct if direct_legal else _nearest(source, level, domain, minimum_black)
    if not legal(_native(nearest), expansion):
        raise ValueError("No interior rounded JMh layout")
    seeds = {nearest}
    if level != 2:
        for i in EV:
            choice = _move(nearest, (i,), (GREY,))
            if legal(_native(choice), expansion):
                seeds.add(choice)
    scores, adjusted, history = {}, {}, []

    def shortlist(proposals):
        points = sorted(proposals)
        if not points:
            return []
        ratios = screen.scores([_native(p) for p in points])
        scores.update((p, float(r)) for p, r in zip(points, ratios, strict=True))
        trials = sorted(points, key=lambda p: (scores[p], _curvature(p), p))[:WIDTH]
        for p in trials:
            adjusted[p] = float(screen.adjust(_native(p)))
        return trials

    def rank(p):
        return adjusted[p], _curvature(p), p

    frontier = sorted(shortlist(seeds), key=rank)
    for sweep in (1, 2):
        for name, block in GROUPS:
            proposals = {p for current in frontier for p in _moves(current, block, level, expansion)
                         if p[7] >= minimum_black and p not in scores}
            trials = shortlist(proposals)
            frontier = sorted(frontier + trials, key=rank)[:WIDTH]
            history.append(dict(sweep=sweep, group=name, proposals=len(proposals), adjusted=len(trials),
                                best=_record(frontier[0], level)["grid"], ratio=adjusted[frontier[0]]))
    if not np.isfinite([*scores.values(), *adjusted.values()]).all():
        raise ValueError("Nonfinite JMh grid score")
    candidates = [dict(**_record(p, level), direct=p == direct, nearest=p == nearest,
                       legal=True, ratio=scores[p], adjusted_ratio=adjusted[p]) for p in sorted(adjusted)]
    return dict(level=level, source=list(map(float, layout)), expansion=expansion, direct_legal=direct_legal,
                minimum_black=minimum_black,
                history=history, candidates=candidates)


def choose(studies, limit=6):
    """Freeze distinct training finalists, retaining grey and a well-spaced regional ramp."""
    if not studies or not 1 <= limit <= 6:
        raise ValueError("Expected JMh grids and one to six finalists")
    refine = studies[0]["level"] == 2
    expansion = studies[0]["expansion"]
    if any((s["level"] == 2) != refine or s["expansion"] != expansion
           or (not refine and s["source"] != studies[0]["source"]) for s in studies):
        raise ValueError("Mismatched JMh grid studies")
    pool = []
    for study in studies:
        for r in study["candidates"]:
            if not r["legal"] or not legal(r["layout"], expansion):
                raise ValueError("Invalid JMh candidate")
            expected = _record(_point(r["layout"]), study["level"])
            if any(r[k] != v for k, v in expected.items()) or not np.isfinite(r["adjusted_ratio"]):
                raise ValueError("Mismatched JMh grid record")
            if not refine or r["refined"]:
                pool.append(r)
    pool.sort(key=lambda r: (r["adjusted_ratio"], r["curvature"], len(r["fine"]), r["layout"]))
    picks = []

    def take(label, options):
        for r in options:
            if len(picks) < limit and all(other["layout"] != r["layout"] for other in picks):
                picks.append(dict(r, label=label))
                break

    if not refine:
        for level, name in enumerate(("primary", "fine")):
            take("Nearest " + name, (r for r in pool if r["level"] == level and r["nearest"]))
            take("Grouped " + name, (r for r in pool if r["level"] == level))
        take("18% grey", (r for r in pool if len(r["special"]) > len(FIXED)))
        best = min((p["curvature"] for p in picks), default=np.inf)
        take("Wider ramps", sorted((r for r in pool if r["curvature"] < best), key=lambda r: r["curvature"]))
    for r in pool:
        if len(picks) >= limit:
            break
        take("Local refinement" if refine else "Training alternative", [r])
    return picks


def one_tick(layout, expansion=0, *, minimum_black=0.):
    """Try each side at the coarsest applicable step, using finer ticks if blocked."""
    if not legal(layout, expansion):
        raise ValueError("Expected an interior JMh finalist")
    point = _point(layout)
    _record(point, 2)
    for i in ACTIVE:
        for sign in (-1, 1):
            for level in range(3):
                stride = step(i, level)
                if point[i] != GREY and _snap(point[i], stride) != point[i]:
                    continue
                value = _tick(sign * (floor(sign * point[i] / stride + 1.e-9) + 1), stride)
                moved = list(layout)
                moved[i] = _height(value) if i in EV else value
                if moved[7] >= minimum_black and legal(moved, expansion):
                    yield i, sign, moved
                    break
