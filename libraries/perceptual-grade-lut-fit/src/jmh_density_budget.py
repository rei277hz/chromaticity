"""Give every variant the same opportunity for the solver's conditional slider refit."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "grades", "validation", "validation-grades", "profile", "calibration", "fits"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    lanes = cpu.partitions(4, 4, cpus_per_worker=2)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_density as wd, jmh_density_fit as study, ok_score, ok_train
from . import pg01_matrix, pg01_solver, pg011_shadows_fit, pg012_fit


def constrained(args, d, record):
    mode = record["mode"]
    grade = record["grade"] + ".exr"
    path = args.grades / grade
    rows, mse, info = ok_train.training(args.chart, path, args.profile, mode)
    stamp = pg012_fit.provenance(d, info, mse)
    pg012_fit.winner(d, mode, record, stamp)
    fit = record["fit"]
    search = pg01_solver.Search(d, mode, rows, len(os.sched_getaffinity(0)), study.Objective(mse))
    # Follow solve_offsets with its original pilot scale and its two physical seeds.
    seeds = [np.asarray(fit["unit"]), pg01_solver.unit_for(record["linear"]["free"], warm=True)]
    best, _, work = search.run(seeds, record["fit_steps"], fit["penalty_weight"] * fit["normalizer"],
                               domain=pg01_matrix.PRODUCT, lane="refit")
    winner = min(best, key=lambda r: r["objective"])
    if winner["objective"] >= fit["objective"]:
        return dict(improved=False, work=work)
    selected = pg01_solver.snapshot(winner, pg01_matrix.PRODUCT)
    update = dict(provenance=stamp, linear=dict(selected=selected), fit=dict(unit=winner["point"]))
    controls, theta = pg012_fit.winner(d, mode, update, stamp)
    primary = b22_fit.inputs(args.chart, path, args.profile, mode, "photo", 256)
    external = b22_fit.inputs(args.validation, args.validation_grades / grade, args.profile, mode, "photo", 512)
    if external[-1] != record["validation"]:
        raise ValueError("Validation data changed")
    losses, inv, _ = ok_score.chart_scores(d, theta, mode, mse, primary, validation=False, render=study.render)
    if not np.isclose(losses["train"]["mix"], winner["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Slider refit did not replay")
    validation, back, _ = ok_score.chart_scores(d, theta, mode, mse, external, validation=True, render=study.render)
    return dict(improved=True, work=work, controls=controls, losses=losses | validation,
                hits=pg011_shadows_fit.hits(controls["grade"] | (controls["output"] or {})),
                inverse=dict(primary=inv, validation=back))


def check(args):
    design = wd.design(run.read(args.calibration), args.variant)
    results = {}
    for path in sorted((args.fits / args.variant).glob("*.json")):
        group = {k: run.read(args.fits / k / path.name) for k in wd.VARIANTS}
        needed = {k for k, v in group.items() if v["linear"]["fallback"] is not None}
        if needed and args.variant not in needed:
            results[path.stem] = constrained(args, design, group[args.variant])
    return results


if __name__ == "__main__":
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    run.save(args.output_dir, check(args))
