"""Fit the same nine-dimensional color residual in every working space."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, b22_fit, b26_opendrt, linear, metric
from . import ok_jmh, ok_model, ok_space, pg01_matrix, pg01_model, pg01_solver

SPACES = ("cam", *ok_space.SPACES)
METRICS = ("cam", "oklch", "oklch-plus")
BUDGETS = (25, 100)
FORMAT = "pg01-oklch-v1"
REFITS = "pg01-jmh-v1"
REFIT_SPACES = ("cam", "oklch", "jmh")
REFIT_STEPS = 250


def study_options(parser):
    parser.add_argument("--study", choices=(FORMAT, REFITS), default=FORMAT)
    parser.add_argument("--space", choices=sorted(set(SPACES + REFIT_SPACES)), required=True)


def budgets(study, space):
    if study == REFITS and space in REFIT_SPACES:
        return (REFIT_STEPS,)
    if study == FORMAT and space in SPACES:
        return BUDGETS
    raise ValueError(f"Unexpected space {space} for {study}")


@jax.jit
def features(xyz):
    """Keep published metric coordinates separate from calibrated working charts."""
    return jnp.concatenate((metric.xyz_ucs(xyz), *(ok_space.coordinates(xyz, s)
                            for s in METRICS[1:])), axis=-1)


def normalized(features, mse):
    return features / jnp.repeat(jnp.sqrt(3. * jnp.asarray(mse)), 3)


def viewed(scene, mode):
    if mode == "xyz":
        return scene @ linear.AP1_TO_XYZ_D65.T
    if mode == "aces":
        return b26_opendrt.display_linear(scene) @ linear.REC709_TO_XYZ_D65.T
    raise ValueError("Unknown chart mode")


def predict(theta, scene, mode, design, layout=None):
    result = ok_model.grade(theta, scene, design=design, display=mode == "aces", layout=layout)
    return viewed(result, mode)


@dataclass(frozen=True)
class Objective:
    mse: tuple
    decode = staticmethod(ok_model.decode)

    def predict(self, theta, scene, *, mode, design):
        xyz = predict(theta, scene, mode, design)
        return xyz, normalized(features(xyz), self.mse)


def normalization(reference, target, weights):
    residual = np.asarray(features(reference) - features(target)).reshape(-1, 3, 3)
    mse = np.average(np.sum(residual**2, axis=2), axis=0, weights=weights)
    if not np.all(np.isfinite(mse) & (mse > 0.)):
        raise ValueError("Expected a positive ungraded training error for each metric")
    return tuple(mse.tolist())


def training(chart, grade, profile, mode):
    source, target, mass, info = b22_fit.inputs(chart, grade, profile, mode, "photo", 256)
    keep = ~source.holdout & (mass > 0.)
    scene = source.pixels[keep] @ linear.XYZ_D65_TO_AP1.T
    reference = viewed(jnp.asarray(scene), mode)
    mse = normalization(reference, target[keep], mass[keep])
    coords = np.asarray(normalized(features(target[keep]), mse))
    return (scene, coords, mass[keep]), mse, info


def stamp(d, info, mse, refit, study=FORMAT):
    if d.space == "jmh":
        calibration = ok_jmh.calibration()
    else:
        calibration = ok_space.calibration(d.space) if d.space != "cam" else None
    return dict(format=study, space=d.space, layout=list(d.layout), refit=refit, inputs=info,
                solver=pg01_solver.SOLVER, view=pg01_model.VIEW if info["mode"] == "aces" else None,
                calibration=calibration, ungraded_mse=list(mse), budgets=list(budgets(study, d.space)),
                travel_weight=b22_fit.TRAVEL_WEIGHT, pilot_steps=b22_fit.PILOT_STEPS, metrics=list(METRICS))


def check_settings(d, mode, record):
    unit = np.asarray(record["fit"]["unit"])
    if (unit.shape != d.origin.shape or not np.all((0. <= unit) & (unit <= 1.))
            or not d.certified(d.warp_values(unit))):
        raise ValueError("Invalid controls or Warp certificate")
    theta = pg01_solver.physical(unit, d.mask(mode), d, evaluator=ok_model)
    selected = record["linear"]["selected"]
    transform = pg01_matrix.matrix_from_values(np.asarray(theta[:9]))
    if (not pg01_matrix.safe(transform) or not np.allclose(transform, selected["matrix"], rtol=1.e-8, atol=1.e-10)
            or not np.array_equal(unit[9:], selected["nonlinear"])):
        raise ValueError("Unreconstructable fitted matrix or nonlinear controls")
    sliders = ok_model.controls(d, theta, mode)
    controls = sliders["grade"] | (sliders["output"] or {})
    exported = ok_model.parameters(d, controls)
    mask = d.mask(mode)
    if not np.allclose(np.asarray(exported)[mask], np.asarray(theta)[mask], rtol=1.e-9, atol=1.e-10):
        raise ValueError("Failed physical slider recovery")
    return controls, exported


def checked_design(args, info):
    if args.selection is None:
        return ok_model.design(args.space)
    selection = run.read(args.selection)
    if (selection["format"] != args.study or selection["space"] != args.space or info not in selection["inputs"]
            or selection["best"]["artificial"]):
        raise ValueError("Incompatible landmark selection")
    return ok_model.design(args.space, tuple(selection["best"]["layout"]))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    study_options(p)
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--selection", type=Path)
    return p


def fit(args):
    workers = run.pin(args.lane, 9)
    rows, mse, info = training(args.chart, args.grade, args.profile, args.mode)
    d = checked_design(args, info)
    objective = Objective(mse)
    starts = [d.origin.copy(), d.origin.copy()]
    starts[1][0] += .25 / (linear.UPPER[0] - linear.LOWER[0])
    if args.mode == "aces":
        starts[1][pg01_model.STRENGTH] = .55
    results = []
    for steps in budgets(args.study, d.space):
        record = pg01_solver.solve(d, args.mode, rows, workers, steps, starts, b22_fit.PILOT_STEPS,
                                   b22_fit.TRAVEL_WEIGHT, evaluator=objective)
        record["controls"], _ = check_settings(d, args.mode, record)
        results.append(record)
    return dict(provenance=stamp(d, info, mse, args.selection is not None, args.study), training_pixels=len(rows[0]),
                results=results)


if __name__ == "__main__":
    args = parser().parse_args()
    run.save(args.output_dir, fit(args))
