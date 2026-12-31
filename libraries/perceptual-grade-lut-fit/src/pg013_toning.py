"""Matched PG 0.1.3 Toning edits for the three Shadows placements."""
from functools import lru_cache
from itertools import combinations

import jax
import jax.numpy as jnp

from . import ok_jmh, pg012_chart as chart, pg012_spec as spec, pg013_reference


LABEL = "PG-Toning-001"
EV = (-7.5, -8.5, -9.5)
LAWS = tuple(f"{ev:g}" for ev in EV)
PAIRS = tuple(combinations(LAWS, 2))
BASELINE = LAWS[1]
GROUPS = ("Shadows", "Low Midtones", "Split")
VIEWS = ("ACES", "OpenDRT")
COHORTS = ("typical", "strong")
STRENGTHS = ((1.5, 2.), (4.5, 6.))


@lru_cache(maxsize=1)
def designs():
    positions = list(pg013_reference.design().positions)
    result = []
    for ev in EV:
        positions[3] = spec.neutral(spec.REFERENCE * 2.**ev)
        result.append(chart.design("pg013", positions))
    return tuple(result)


def edits():
    # Each cell covers both directions under both display transforms.
    # Opposite offsets across the join test spill into the adjacent region.
    for g, group in enumerate(GROUPS):
        for i in range(8):
            warm = i % 2 == 0
            direction = "increase" if warm else "decrease"
            tint, opposite = ("Warm", "cool") if warm else ("Cool", "warm")
            task = f"{tint} {group}" if group != "Split" else f"{tint} Shadows · {opposite} Low Midtones"
            settings = []
            for shadows, low in STRENGTHS:
                strengths = {"Shadows": (shadows, 0.), "Low Midtones": (0., low), "Split": (shadows, -low)}
                settings.append({
                    f"toning_{region}_{axis}": (1. if warm else -1.) * strength * component
                    for region, strength in zip(("shadows", "low_midtones"), strengths[group], strict=True)
                    for axis, component in (("a", .6), ("b", .8))
                })
            yield dict(slot=g*8+i, group=group, direction=direction, hue=tint, instruction=task,
                       settings=settings, cohort=COHORTS[int(i in (1, 2, 4, 7)) ^ (g % 2)],
                       look=VIEWS[int(i in (1, 3, 4, 6)) ^ (g % 2)])


@lru_cache(maxsize=48)
def parameters(slot, level):
    settings = tuple(edits())[slot]["settings"][level-1]
    return chart.parameters(designs()[0], settings)


@jax.jit
def isolated(pixels, theta):
    """The native Toning stage is the only non-neutral stage in these edits."""
    q = ok_jmh.enter(pixels)
    edits = [chart.prepare_stage(d, theta)("N", q) for d in designs()]
    return ok_jmh.leave(jnp.stack(edits))
