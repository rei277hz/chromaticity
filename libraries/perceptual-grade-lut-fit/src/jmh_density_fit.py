"""Two matched starts for each Warp design and grade. Replay both charts independently."""
import argparse
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "grade", "validation", "validation-grade", "profile", "calibration"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_density as wd, linear, ok_score, ok_train
from . import pg01_solver, pg011_shadows_fit, pg012_fit as fit


@dataclass(frozen=True)
class Objective:
    mse: tuple
    decode = staticmethod(wd.model.decode)

    def predict(self, theta, scene, *, mode, design):
        output = wd.grade(theta, scene, design=design, display=mode == "aces")
        xyz = ok_train.viewed(output, mode)
        return xyz, ok_train.normalized(ok_train.features(xyz), self.mse)


@partial(jax.jit, static_argnames=("design", "mode"))
def render(theta, scene, *, design, mode):
    opened = wd.grade(theta, scene, design=design)
    recovered = wd.grade(theta, opened, design=design, inverse=True)
    output = opened if mode == "xyz" else wd.grade(theta, scene, design=design, display=True)
    return ok_train.features(ok_train.viewed(output, mode)), opened, recovered


def trial(args):
    calibration = run.read(args.calibration)
    d = wd.design(calibration, args.variant)
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    if any(info[k] != calibration["profile"][k] for k in ("chart_sha256", "weights_sha256")):
        raise ValueError("Calibration and grade must use the same chart and profile")
    starts = [d.origin.copy(), d.origin.copy()]
    starts[1][0] += .25 / (linear.UPPER[0] - linear.LOWER[0])
    if args.mode == "aces":
        starts[1][wd.model.STRENGTH] = .55
    record = pg01_solver.solve(d, args.mode, rows, len(os.sched_getaffinity(0)), 60, starts,
                               b22_fit.PILOT_STEPS, b22_fit.TRAVEL_WEIGHT, evaluator=Objective(mse))
    stamp = fit.provenance(d, info, mse)
    record.update(provenance=stamp, training_pixels=len(rows[0]))
    controls, theta = fit.winner(d, args.mode, record, stamp)
    values = controls["grade"] | (controls["output"] or {})
    primary = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    external = b22_fit.inputs(args.validation, args.validation_grade, args.profile, args.mode, "photo", 512)
    if external[-1]["grade"] != info["grade"] or external[-1]["chart_sha256"] == info["chart_sha256"]:
        raise ValueError("Expected an independent validation chart for the same grade")
    losses, inverse, _ = ok_score.chart_scores(d, theta, args.mode, mse, primary, validation=False, render=render)
    if not np.isclose(losses["train"]["mix"], record["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Training objective did not replay from the exported sliders")
    scores, back, _ = ok_score.chart_scores(d, theta, args.mode, mse, external, validation=True, render=render)
    return dict(record, variant=args.variant, grade=info["grade"], mode=args.mode,
                controls=controls, hits=pg011_shadows_fit.hits(values), losses=losses | scores,
                validation=external[-1], inverse=dict(primary=inverse, validation=back))


if __name__ == "__main__":
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    run.save(args.output_dir, trial(args))
