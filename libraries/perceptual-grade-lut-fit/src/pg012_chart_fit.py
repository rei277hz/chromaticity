"""Matched training and 256 holdout replay for the two PG 0.1.2 charts."""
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
    for key in ("output-dir", "chart", "grade", "profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--space", required=True)
    parser.add_argument("--standard", action="store_true", help="Use the adopted PG 0.1.3 landmarks")
    parser.add_argument("--confirm", action="store_true", help="Confirm an existing layout with four fresh starts")
    parser.add_argument("--mode", choices=["xyz", "aces"], required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--slot", type=int, default=0)
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_decide, jmh_train, ok_score, ok_train
from . import pg01_matrix, pg01_solver, pg01_spec, pg012_chart as model


@dataclass(frozen=True)
class Objective:
    mse: tuple
    decode = staticmethod(model.decode)

    def predict(self, theta, scene, *, mode, design):
        rgb = model.grade(theta, scene, design=design, display=mode == "aces")
        xyz = ok_train.viewed(rgb, mode)
        return xyz, ok_train.normalized(ok_train.features(xyz), self.mse)


@partial(jax.jit, static_argnames=("design", "mode"))
def render(theta, scene, *, design, mode):
    opened = model.grade(theta, scene, design=design)
    recovered = model.grade(theta, opened, design=design, inverse=True)
    rgb = opened if mode == "xyz" else model.grade(theta, scene, design=design, display=True)
    return ok_train.features(ok_train.viewed(rgb, mode)), opened, recovered


def travel(d, values, theta):
    old = dict(values)
    old[model.LOW] = -old.pop(model.TOE)
    table = jmh_decide.physical_travel(d, old, theta, pg01_spec.DEFAULTS)
    table[model.TOE] = table.pop(model.LOW)
    table[model.TOE]["room"].reverse()
    return table


def fit(d, mode, rows, mse, info, data, steps, initial):
    result = pg01_solver.solve_offsets(d, mode, rows, len(os.sched_getaffinity(0)), steps, initial,
                                       b22_fit.PILOT_STEPS, b22_fit.TRAVEL_WEIGHT,
                                       evaluator=Objective(mse), always_refit=True)
    unit = np.asarray(result["fit"]["unit"])
    active = d.mask(mode)
    theta = np.asarray(pg01_solver.physical(unit, active, d, evaluator=model))
    values = model.controls(d, theta, mode)
    physical = model.parameters(d, values)
    recovered = pg01_matrix.matrix_from_values(physical[:9])
    if (not np.allclose(theta[active], physical[active], rtol=1.e-9, atol=1.e-10)
            or not np.allclose(recovered, result["linear"]["selected"]["matrix"], rtol=1.e-8, atol=1.e-10)):
        raise ValueError("Unreconstructable physical settings")
    losses, inverse, _ = ok_score.chart_scores(d, physical, mode, mse, data, validation=False, render=render)
    if not np.isclose(losses["train"]["mix"], result["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Exported Grade did not replay")
    return dict(grade=info["grade"], mode=mode, inputs=info, space=d.variant, positions=d.positions,
                warp_hk=model.WARP_HK if d.compensated_warp else None,
                ungraded_mse=mse, optimizer=result, steps=steps, controls=values, losses=losses,
                inverse=inverse, travel_status=travel(d, values, physical))


def starts(d, mode):
    return [pg01_solver._replace(z, (2.**exposure - 1.) * np.eye(3))
            for z, (exposure, _, _) in zip(jmh_train.starts(d, mode), jmh_train.STARTS, strict=True)]


def train(args):
    selection = run.read(args.selection) if args.selection else None
    if selection and args.slot >= len(selection["next"]):
        return dict(unused=True)
    d = model.design(args.space, selection["next"][args.slot]["positions"] if selection else None)
    if args.standard:
        if args.space != "pg013" or selection:
            raise ValueError("The standard model has fixed positions")
        d = model.design(args.space, model.pg013_spec.POSITIONS)
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    if selection and (selection["space"] != d.variant or info not in selection["inputs"]):
        raise ValueError("Unmatched placement or changed training inputs")
    data = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    seeds = starts(d, args.mode)
    confirm = selection or args.confirm or args.standard
    return fit(d, args.mode, rows, mse, info, data, 500 if confirm else 250, seeds if confirm else seeds[:2])


if __name__ == "__main__":
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    run.save(args.output_dir, train(args))
