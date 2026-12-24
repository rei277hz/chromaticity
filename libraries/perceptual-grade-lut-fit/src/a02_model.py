"""Frozen A02 and R01 comparison grids and the six concluding search families."""
from dataclasses import replace

from . import f9_layout as layout, f9_model as model


FAMILIES = tuple(f"A02-{sharing}{limit}" for sharing in ("S", "I") for limit in (2, 3, 4))
_RANGES = {2: (), 3: ("tangent-3",), 4: ("tangent",)}


def tangent_limit(design):
    return 4 if "tangent" in design.ranges else 3 if "tangent-3" in design.ranges else 2


def with_limit(design, limit):
    return replace(design, ranges=_RANGES[limit])


def from_grid(grid, *, shared_midtones=True, shared_highlights=True, limit=4):
    """Specify independent values in EV, J_A and compressed saturation."""
    ties = ("midtones", "fade-tone") if shared_midtones else ()
    if shared_highlights:
        ties += ("highlights",)
    native = [layout._native(i, x) for i, x in enumerate(grid)]
    if shared_midtones:
        native[4] = native[6] = native[1]
    if shared_highlights:
        native[8] = native[7]
    return layout.snap(model.Design(locations=native, black="rational", shapes=(1., 1., 1.),
                                    ties=ties, ranges=_RANGES[limit]), expanded=True)


A02 = from_grid((-10., -2., -7., -3.5, -2., 80., 0., 2.5, 2.5, 0., .5))
R01 = from_grid((-10., -2., -7.5, -3.5, -2., 90., 60., 3., 1., 0., .5),
                shared_midtones=False, shared_highlights=False, limit=2)


def family(code):
    if code not in FAMILIES:
        raise ValueError("Unknown A02 family")
    design = with_limit(A02, int(code[-1]))
    return design if code[-2] == "S" else replace(design, ties=("midtones", "fade-tone"))

