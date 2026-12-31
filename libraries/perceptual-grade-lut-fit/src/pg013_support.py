"""Round Black support independently when Black and Toe edits overlap at exact grey."""
import argparse
from itertools import product
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, jmh_grid as ticks, pg012_chart as model, pg012_chart_grid as grid
from . import pg012_chart_place as place, pg012_spec as spec


def alternatives(screen, prior):
    if (screen["space"] != "pg013" or prior["space"] != "pg013" or prior["inputs"] != screen["inputs"]):
        raise ValueError("Mismatched support search")
    if prior["selected"] is not None:
        return []
    # Vary only the falloff. Cross two shorter supports at reset with the
    # previous and freshly rounded endpoints at maximum Black Level.
    domain = place.Domain(model.design("pg013"), screen["expansion"], True)
    step = grid.step(14, 0)
    starts = [step * (math.ceil(spec.BLACK_START / step) - i) for i in (1, 2)]
    grey = [(i, r) for i, r in enumerate(screen["next"])
            if abs(grid.point(r["positions"], spec)[1] - ticks.GREY) < 1.e-10]
    # Use the first refitted grey placement and the two prior Tone controls.
    base = [(i, r) for i, r in grey if "prior_shadow" not in r][:1]
    grey = base + [(i, r) for i, r in grey if r.get("prior_shadow") == "Tone and Black"]
    ends = sorted({spec.BLACK_ENDPOINT} | {r["positions"][7] for _, r in base})
    options = []
    known = {tuple(r["positions"]) for r in prior["models"].values()}
    for (i, row), end, start in product(grey, ends, starts):
        p = list(grid.point(row["positions"], spec))
        for j in ticks.EV:
            p[j] = ticks.GREY if abs(p[j] - ticks.GREY) < 1.e-10 else ticks._snap(p[j], grid.step(j, row["level"]))
        p[7], p[14] = end, start
        candidate = grid.record(p, row["level"], spec)
        v = candidate["positions"]
        if v not in known and grid.legal(v, domain, 0.):
            known.add(v)
            options.append(dict(candidate, support_origin=f"grid-{i}"))
    if len(options) > 12:
        raise ValueError("Too few confirmation slots for the Black support grid")
    return options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("grid", "prior", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 4)
    screen = run.read(args.grid)
    options = alternatives(screen, run.read(args.prior))
    run.save(args.output_dir, dict(space=screen["space"], inputs=screen["inputs"], next=options))
