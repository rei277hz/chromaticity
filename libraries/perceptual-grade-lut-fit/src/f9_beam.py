"""Round a verified shared fit with grouped grid moves on training colors only.

Each group gets a beam of 16. A deterministic 1,024-color PPS sample per
distribution screens the moves, then readjusts the best proposals for up to
55 steps. The winning and directly rounded layouts and their full one-tick
neighborhoods each get 55 steps on *all* supported training colors.
"""

from functools import lru_cache
from itertools import product
import math

import numpy as np

from . import f9_layout as layout, f9_model as model, f9_place as place


WIDTH = 16
SWEEPS = 3
STEPS = 55
SAMPLES = 1024
GROUPS = (("tone", (0, 1, 7)), ("toning", (2, 3, 4, 8)), ("black-transition", (5, 6, 9)), ("pivot", (10,)))


def moves(d, group, expanded):
    """Simultaneous one-tick changes allow two adjacent ordered knots to move together."""
    domain = layout.Domain(d, expanded=expanded)
    active = [i for i in group if i in domain.active]
    grid = layout.grid_values(d)
    options = []
    for i in active:
        step = layout.STEPS[i]
        tick = round(grid[i] / step)
        options.append(layout._native(i, step * np.arange(tick - 1, tick + 2)))
    for values in product(*options):
        v = domain.base.copy()
        v[active] = values
        v = v[domain.owner]
        if domain.valid(v):
            candidate = layout.updated(d, v)
            if candidate != d:
                yield candidate


def _grouped(start, expanded, loss, history):
    """Freeze the same warm starts for each proposal independent of beam depth."""
    @lru_cache(maxsize=None)
    def blocked(d):
        hits = set(layout.boundaries(d, expanded=expanded))
        for i in layout.independent(d):
            if None in layout.neighbors(d, i, expanded=expanded):
                hits.add(layout.NAMES[i])
        return len(hits)

    def rank(d):
        return blocked(d), loss(d, "sample"), d.locations

    def preview(d):
        return blocked(d), loss(d, "preview"), d.locations

    frontier = [start]
    visited = {start}
    ranked = {start}
    for sweep in range(1, SWEEPS + 1):
        before = rank(frontier[0])
        for label, indices in GROUPS:
            proposals = {c for d in frontier for c in moves(d, indices, expanded)} - visited
            visited.update(proposals)
            trials = sorted(proposals, key=preview)[:WIDTH]
            # Keep parents in the competition. If a rounded seed touches a
            # boundary, the search can progress via an intermediate layout
            # until all remaining blocked directions are free.
            ranked.update(trials)
            frontier = sorted([*frontier, *trials], key=rank)[:WIDTH]
            count, score, _ = rank(frontier[0])
            history.append(dict(sweep=sweep, group=label, proposals=len(proposals), refits=len(trials),
                                retained=len(frontier), blocked=count, ratio=score if math.isfinite(score) else None,
                                grid=layout.grid_values(frontier[0])))
        if rank(frontier[0])[:2] >= before[:2]:
            break
    return [d for d in sorted(ranked, key=rank) if not blocked(d) and math.isfinite(loss(d, "sample"))]


def beam(rows, best, workers, *, nearest_only=False):
    """Return full-data training ratios for the best rounded and nearest layouts."""
    history, errors = [], []
    result = dict(best=None, nearest=None, history=history, errors=errors)
    if not best:
        errors.append(dict(reason="No continuous placement"))
        return result
    parent = model.Design.read(best["design"])
    placement = best["placement"]
    expanded = placement["expanded"]
    hits = set(placement["boundaries"]) | set(layout.boundaries(parent, expanded=expanded))
    if hits:
        errors.append(dict(reason="Continuous parent at search boundary", boundaries=sorted(hits)))
        return result
    if any(x not in allowed for x, allowed in zip(parent.shapes, layout.SHAPES, strict=True)):
        errors.append(dict(reason="Continuous shapes are diagnostic"))
        return result

    rows = list(rows)
    sampled = place.sample_rows(rows, SAMPLES)
    scales = {}
    cache = {}

    def loss(d, stage):
        key = (d, stage)
        if key in cache:
            return cache[key]["ratio"]
        # Always start from the same 18 witnesses. Remap the Black Level
        # coordinate to preserve the physical lift when the new cap permits.
        src = rows if stage == "full" else sampled
        warm = [(mode, model.remap(z, parent, d), data, reference)
                for (mode, _, data, reference), z in zip(src, best["units"], strict=True)]
        try:
            _, info = place.joint(warm, d, 0 if stage == "preview" else STEPS, fixed=True,
                                  expanded=expanded, workers=workers, scales=scales.get(stage))
            if "scales" in info:
                scales[stage] = info["scales"]
            if not math.isfinite(info["ratio"]) or info.get("fallback"):
                raise FloatingPointError("Invalid grid refit")
            cache[key] = {k: info[k] for k in ("ratio", "ratios", "iterations", "evaluations", "stop")}
        except FloatingPointError as exc:
            errors.append(dict(reason=str(exc), stage=stage, grid=layout.grid_values(d)))
            cache[key] = {"ratio": math.inf}
        return cache[key]["ratio"]

    def full(d):
        pairs = [(i, *layout.neighbors(d, i, expanded=expanded)) for i in layout.independent(d)]
        hits = layout.boundaries(d, expanded=expanded)
        missing = [layout.NAMES[i] for i, a, b in pairs if a is None or b is None]
        if hits or missing:
            errors.append(dict(reason="Rounded layout lacks interior support", grid=layout.grid_values(d),
                               boundaries=hits, missing=missing))
            return None
        if not math.isfinite(loss(d, "full")):
            return None
        neighbors = []
        for i, a, b in pairs:
            low, high = loss(a, "full"), loss(b, "full")
            if not (math.isfinite(low) and math.isfinite(high)):
                errors.append(dict(reason="Neighbor refit failed", grid=layout.grid_values(d), index=i))
                return None
            neighbors.append(dict(index=i, lower=low, upper=high))
        return dict(design=d.fields(), grid=layout.grid_values(d), neighbors=neighbors, **cache[d, "full"])

    nearest = layout.snap(parent, expanded=expanded)
    ranked = [] if nearest_only else _grouped(nearest, expanded, loss, history)
    result["nearest"] = full(nearest)
    if nearest_only:
        return result
    for candidate in ranked:
        chosen = result["nearest"] if candidate == nearest else full(candidate)
        if chosen is not None:
            result["best"] = chosen
            break
    if result["best"] is None:
        errors.append(dict(reason="No supported rounded candidate"))
    return result
