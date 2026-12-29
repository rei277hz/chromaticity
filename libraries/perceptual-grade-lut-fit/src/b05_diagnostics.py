"""Measure all short screens and isolate the middle control on the frozen B04 winner."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_color, b02_model, b04_model
from . import b05_model, b05_replay, b05_screen, f9_replay, linear, optimizer, xyz


ORIGINAL = "B04-T12-G2-R0"


def envelope(rows):
    """Find each half's worst turn and acceleration over all grade/weight pairs."""
    halves = []
    for i, name in enumerate(b05_model.HALVES):
        entries = [(grade, w, metrics["halves"][i]) for grade, w, metrics in rows]
        peak = dict(name=name)
        for key, prefix in (("max_curvature", "curvature"), ("max_second_derivative", "second_derivative")):
            grade, w, row = max(entries, key=lambda item: item[2][key])
            peak[key] = row[key]
            peak[prefix + "_v"] = row[prefix + "_v"]
            peak[prefix + "_guide"] = row[prefix + "_guide"]
            peak[prefix + "_grade"] = grade
            peak[prefix + "_weight"] = w
        halves.append(peak)
    return dict(halves=halves, max_curvature=max(h["max_curvature"] for h in halves),
                max_second_derivative=max(h["max_second_derivative"] for h in halves))


@partial(jax.jit, static_argnames=("program",))
def bands(units, masks, locations, levels, *, program):
    """Sample each band's exact amplitude using the fitted pivot and global controls."""
    knots = alt_order_knots.knots(locations)
    heights = b02_color.height(levels[jnp.array([0, 2, -1])], locations[7])

    def evaluate(unit, mask):
        theta = b02_model.decode(unit, mask, program)
        _, color = b02_model.prepare(theta, knots, program, saturation=levels)
        return b02_color.guides(theta, knots, heights, color, geometry=program.geometry)

    return jax.vmap(evaluate)(units, masks)


def screens(geometry, chart, grades):
    pairs = [(grade, w) for grade in grades for w in run.OBJECTIVES]
    stats = {}
    for i in range(b05_screen.LANES):
        lane = run.read(geometry / f"{i}.json")
        if lane["chart"] != chart:
            raise ValueError("Unmatched training chart")
        program = b05_model.Design.read(lane["results"][0]["design"])
        masks = np.stack([program.mask(grades[g][0]) for g, _ in pairs])
        for row in lane["results"]:
            d = b05_model.Design.read(row["design"])
            if (d.key != row["code"] or d.key in stats
                    or (d.geometry, d.response) != (program.geometry, program.response)):
                raise ValueError("Inconsistent B05 training lane")
            values = bands(np.asarray(row["units"]), masks, np.asarray(d.locations),
                           np.asarray(d.saturation), program=program)
            metrics = [(g, w, b05_replay._peaks(d, x)) for (g, w), x in zip(pairs, np.asarray(values), strict=True)]
            stats[d.key] = dict(design=d.fields(), fitted=envelope(metrics), standardized=b05_replay.standardized(d))
    return stats


def fixed(archive, source, grades):
    """Replay the exact B04 R0 controls, changing only the middle coefficient to zero."""
    if archive["chart"] != source.digest or tuple(archive["budget"]) != b05_model.BUDGET:
        raise ValueError("Unmatched B04 controls")
    design = b04_model.Design.read(archive["models"][ORIGINAL]["design"])
    if design.key != ORIGINAL:
        raise ValueError("Unexpected B04 reference")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    results = {}
    for grade, (mode, target, keep, weights) in grades.items():
        row = archive["targets"][grade]
        if row["mode"] != mode:
            raise ValueError("Grade mode changed")
        pairs = results[grade] = {}
        take = source.holdout[keep]
        for w in run.OBJECTIVES:
            fit = row["orders"][ORIGINAL][w]
            theta = b02_model.decode(np.asarray(fit["unit"]), design.mask(mode), design)

            def score(settings):
                coords = b02_model.render(settings, scene, mode=mode, design=design)[1]
                return float(optimizer.replay_loss((np.asarray(coords)[keep] - target)[take], weights[w][keep][take]))

            before = score(theta)
            if not np.isclose(before, fit["holdout"][w]["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError("Archived B04 settings no longer reproduce holdout")
            neutral = theta.at[design.names().index("midtone_color")].set(0.)
            data = b05_replay.curves(design, neutral)
            profile = b05_replay.profile_check(design, data)
            if not profile["passed"]:
                raise ValueError("Invalid neutralized B04 guides")
            pairs[w] = dict(before=before, after=score(neutral), profile=profile, guides=data["guides"])
    return dict(design=design.fields(), targets=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir", "geometry"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    source = xyz.load_chart(args.chart)
    grades = f9_replay._grades(args, source)
    run.save(args.output_dir, dict(chart=source.digest, screen=screens(args.geometry, source.digest, grades),
                                   fixed=fixed(run.read(args.archive), source, grades)))


if __name__ == "__main__":
    main()
