"""Toning Shadows sweep with a transfer in each chart's native tint coordinates."""
import argparse
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "grade", "profile", "choice", "prior", "data", "grades", "baseline", "fresh"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--slot", type=int, default=0)
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, b22_fit, chart, jmh_shadow_select, linear, ok_train, pg01_reference
from . import pg01_solver, pg01_spec as spec, pg012_chart as model, pg012_chart_fit as study
from . import pg012_chart_select as selection


def positions(start, scale=spec):
    """Always include the exact rounded origin, then each higher absolute half stop."""
    ev = math.log2(scale.nits(start[3]) / spec.REFERENCE)
    low = math.log2(scale.nits(start[4]) / spec.REFERENCE)
    output = [list(start)]
    for step in range(math.floor(ev * 2. + 1.e-8) + 1, math.ceil(2. * low - 1.e-8)):
        v = list(start)
        v[3] = scale.neutral(spec.REFERENCE * 2.**(.5 * step))
        if v[4] - v[3] >= spec.MIN_TONE_GAP:
            output.append(v)
    return output


def compensate(values, old, new, space="cam"):
    if old[4] != new[4] or model.PG.base.shapes[0] != 1.:
        raise ValueError("Expected PG 0.1's linear lightness interpolation with stationary Low Midtones")
    names = [[f"toning_{anchor}_{axis}" for axis in "ab"] for anchor in ("shadows", "low_midtones")]
    pairs = jnp.array([[values[k] for k in group] for group in names])
    u, v = chart._opponent_scale(pairs, inverse=True) if space == "cam" else pairs
    tint = v + (u - v) * ((old[4] - new[3]) / (old[4] - old[3]))
    moved = np.asarray(chart._opponent_scale(tint, inverse=False) if space == "cam" else tint)
    return {k: float(value) for k, value in zip(names[0], moved, strict=True)}


def transfer(row, d):
    """Only the two Shadows optimizer units change. Restore the fitted AP1 matrix."""
    new = compensate(row["controls"], row["positions"], d.positions, d.space)
    unit = np.asarray(row["optimizer"]["fit"]["unit"])
    clipped = {}
    for key, value in new.items():
        lo, hi = d.sliders[key]
        if not lo <= value <= hi:
            clipped[key] = value
        unit[pg01_reference._INDEX[key]] = np.clip((value - lo) / (hi - lo), 0., 1.)
    theta = pg01_solver.physical(unit, d.mask(row["mode"]), d, evaluator=model)
    actual = model.controls(d, np.asarray(theta), row["mode"])
    for key, value in (row["controls"] | new).items():
        if not np.isclose(actual[key], np.clip(value, *d.sliders[key]), rtol=1.e-9, atol=1.e-9):
            raise ValueError("Transferred controls failed replay")
    return pg01_solver._replace(unit, np.asarray(linear.ap1_matrix(theta, d.linear_axes)) - np.eye(3)), clipped


def trial(args, item, prior):
    name = args.grade.stem
    original = item["fits"][name]
    mode = original["mode"]
    grid = positions(item["positions"], args.scale)
    indices = prior["isolated"] if prior else range(len(grid))
    indices = list(indices)[args.slot::args.groups]
    if not indices:
        return []
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, mode)
    if info != original["inputs"]:
        raise ValueError("Changed sweep inputs")
    data = b22_fit.inputs(args.chart, args.grade, args.profile, mode, "photo", 256)
    results = []
    for i in indices:
        d = model.design(args.space, grid[i])
        seeds = [original]
        if prior:
            seeds += [prior["rows"][k]["fits"][name] for k in (i - 1, i + 1)]
        transfers = [transfer(row, d) for row in seeds]
        initial = study.starts(d, mode) + [z for z, _ in transfers]
        fitted = study.fit(d, mode, rows, mse, info, data, 500, initial)
        results.append(dict(fitted, index=i, clipped=[c for _, c in transfers]))
        jax.clear_caches()
    return results


def passed(s):
    return s["mean"] <= 2. + 1.e-12 and s["worst"] <= 10. + 1.e-12


def crossing(stats):
    """An isolated failed step must be repeated from both neighboring solutions."""
    first = next((i for i, r in enumerate(stats) if not passed(r)), None)
    if first == 0:
        raise ValueError("Matched sweep baseline must pass")
    isolated = [i for i in range(1, len(stats) - 1) if not passed(stats[i]) and passed(stats[i + 1])]
    return (first - 1 if first is not None else len(stats) - 1), isolated


def collect(args, item, prior):
    grid = positions(item["positions"], args.scale)
    groups = [r["fits"] for r in prior["rows"]] if prior else [{} for _ in grid]
    updates = set()
    for path in sorted(args.data.glob("*.json")):
        for row in run.read(path):
            i, name = row["index"], row["grade"]
            if ((i, name) in updates or row["space"] != args.space or row["inputs"] != item["fits"][name]["inputs"]
                    or row["positions"] != grid[i] or row["steps"] != 500
                    or len(row["optimizer"]["fit"]["work"]) != (7 if prior else 5)):
                raise ValueError("Inconsistent Toning Shadows inputs")
            updates.add((i, name))
            groups[i][name] = row
    needed = prior["isolated"] if prior else range(len(grid))
    if updates != {(i, k) for i in needed for k in item["fits"]}:
        raise ValueError("Incomplete Toning Shadows sweep")
    rows = []
    for i, fits in enumerate(groups):
        change = jmh_shadow_select.summary(list(fits.values()), list(groups[0].values()))
        rows.append(dict(fits=fits, positions=grid[i], ev=math.log2(args.scale.nits(grid[i][3]) / 203.), change=change))
    last, isolated = crossing([r["change"] for r in rows])
    return dict(space=args.space, inputs=[r["inputs"] for r in groups[0].values()], rows=rows,
                recommended=last, isolated=isolated, next=[rows[last]] if last else [])


def finalize(args, item, prior):
    # The half-stop sweep has an extra transfer. Return to the same four fresh
    # starts as the other finalists before accepting any move.
    if not prior["recommended"]:
        return dict(space=args.space, final=item, sweep=prior, recheck=None)
    positions = prior["next"][0]["positions"]
    fits = selection.load_fits(args.fresh, prior["inputs"], args.space, positions)
    baseline = {f.stem: run.read(f) for f in args.baseline.glob("*.json")}
    updated = dict(item, positions=positions, fits=fits,
                   usability=selection.assess(model.design(args.space, positions), args, fits))
    updated["decision"] = selection.judge(updated, baseline)
    return dict(space=args.space, final=item if updated["decision"]["reasons"] else updated, sweep=prior, recheck=updated)


def main(args):
    choice = run.read(args.choice)
    args.space = choice["space"]
    args.scale = spec if args.space == "cam" else model.spec
    if choice["selected"] is None:
        return [] if args.grade else dict(final=None, sweep=None, next=[], space=args.space)
    item = choice["models"][choice["selected"]]
    prior = run.read(args.prior) if args.prior else None
    if args.grade:
        return trial(args, item, prior)
    if args.fresh:
        return finalize(args, item, prior)
    return collect(args, item, prior)


if __name__ == "__main__":
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    run.save(args.output_dir, main(args))
