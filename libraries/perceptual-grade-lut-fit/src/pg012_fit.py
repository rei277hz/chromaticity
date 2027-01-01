"""Train or replay a fixed JMh Grade with three normalized metrics."""
import argparse
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, linear, ok_jmh, ok_score, ok_train, pg01_matrix, pg01_solver
from . import pg012_reference, pg013_reference, pg014_reference


REFERENCES = {"pg012": pg012_reference, "pg013": pg013_reference, "pg014": pg014_reference}


def reference(d):
    for ref in REFERENCES.values():
        if d == ref.DESIGN:
            return ref
    raise ValueError("Expected an adopted JMh model with fixed positions")


@dataclass(frozen=True)
class Objective:
    mse: tuple

    def decode(self, point, active, design):
        return reference(design).model.decode(point, active, design)

    def predict(self, theta, scene, *, mode, design):
        rgb = reference(design).model.grade(theta, scene, design=design, display=mode == "aces")
        xyz = ok_train.viewed(rgb, mode)
        return xyz, ok_train.normalized(ok_train.features(xyz), self.mse)


def provenance(d, info, mse):
    ref = reference(d)
    spec, model = ref.spec, ref.model
    fields = d.fields()
    if ref is not pg012_reference:
        fields.update(warp_hk=spec.WARP_HK)
    if ref is pg014_reference:
        output = dict(format_version=9, output_law="scene-compression-relative-chroma",
                      power=spec.COMPRESSION_POWER, reach_scale=spec.REACH_SCALE,
                      protection_max=spec.PROTECTION_MAX, compression_coordinate="coefficient",
                      output_reset={k: spec.DEFAULTS[k] for k in spec.OUTPUT_NAMES})
    else:
        output = dict(format_version=7, output_law="relative-chroma", knee_max=spec.KNEE_MAX)
    return dict(**output, code=d.key, inputs=info, design=fields,
                calibration=ok_jmh.calibration(), black_start=spec.BLACK_START,
                toe_law="lift", control_names=list(spec.CONTROL_NAMES),
                cone_sha256=model.calibration_sha256(),
                density_range=[spec.DENSITY_MIN, spec.DENSITY_MAX],
                linear_references="rec709-red-blue", solver=pg01_solver.SOLVER,
                linear_units="independent-polygon", linear_travel_penalty=False,
                view=model.VIEW if info["mode"] == "aces" else None,
                metrics=list(ok_train.METRICS), ungraded_mse=list(mse),
                travel_weight=b22_fit.TRAVEL_WEIGHT, pilot_steps=b22_fit.PILOT_STEPS)


def winner(d, mode, record, expected):
    """Require both the physical controls and the selected AP1 matrix to replay."""
    ref = reference(d)
    model = ref.model
    if record["provenance"] != expected or expected["code"] != d.key:
        raise ValueError("Model, grade, chart, profile or training normalization changed")
    unit = np.asarray(record["fit"]["unit"])
    if (unit.shape != d.origin.shape or not np.all((unit >= 0.) & (unit <= 1.))
            or not d.certified(d.warp_values(unit))):
        raise ValueError("Invalid fitted controls or Warp certificate")
    mask = d.mask(mode)
    theta = np.asarray(pg01_solver.physical(unit, mask, d, evaluator=model))
    selected = record["linear"]["selected"]
    transform = pg01_matrix.matrix_from_values(theta[:9])
    if (not pg01_matrix.safe(transform) or not np.allclose(transform, selected["matrix"], rtol=1.e-8, atol=1.e-10)
            or not np.array_equal(unit[9:], selected["nonlinear"])):
        raise ValueError("Fitted controls do not replay the selected matrix or Grade")
    controls = model.controls(d, theta, mode)
    if "controls" in record and record["controls"] != controls:
        raise ValueError("Exported controls differ from fitted settings")
    export = ref.parameters(controls["grade"] | (controls["output"] or {}))
    if not np.allclose(theta[mask], export[mask], rtol=1.e-9, atol=1.e-10):
        raise ValueError("Physical sliders failed to round trip")
    return controls, export


@partial(jax.jit, static_argnames=("design", "mode"))
def render(theta, scene, *, design, mode):
    model = reference(design).model
    opened = model.grade(theta, scene, design=design)
    recovered = model.grade(theta, opened, design=design, inverse=True)
    output = opened if mode == "xyz" else model.grade(theta, scene, design=design, display=True)
    return ok_train.features(ok_train.viewed(output, mode)), opened, recovered


def score(args, d, stamp, mse):
    record = run.read(args.result)
    controls, theta = winner(d, args.mode, record, stamp)
    if controls != record["controls"]:
        raise ValueError("Unmatched export")
    primary = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    external = b22_fit.inputs(args.validation, args.validation_grade, args.profile, args.mode, "photo", 512)
    validation = external[-1]
    if (validation["grade"] != primary[-1]["grade"]
            or validation["chart_sha256"] == primary[-1]["chart_sha256"]):
        raise ValueError("Mismatched independent validation grade")
    losses, inverse, _ = ok_score.chart_scores(d, theta, args.mode, mse, primary, validation=False, render=render)
    if not np.isclose(losses["train"]["mix"], record["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Winning training loss does not replay")
    checked, back, _ = ok_score.chart_scores(d, theta, args.mode, mse, external, validation=True, render=render)
    return dict(provenance=stamp, validation=validation, losses=losses | checked,
                inverse=dict(primary=inverse, validation=back), controls=controls,
                fit_sha256=sha256(args.result.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=REFERENCES, required=True)
    for key in ("chart", "grade", "profile"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    p.add_argument("--lane", type=int, required=True)
    commands = p.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--steps", type=int, default=b22_fit.FIT_STEPS)
    replay = commands.add_parser("score")
    for key in ("result", "validation", "validation-grade"):
        replay.add_argument("--" + key, type=Path, required=True)
    for task in (train, replay):
        task.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    workers = run.pin(args.lane, 9)
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    model = REFERENCES[args.model].model
    d = model.design()
    stamp = provenance(d, info, mse)
    if args.command == "fit":
        if args.steps < 1:
            p.error("Expected a positive number of steps")
        starts = [d.origin.copy(), d.origin.copy()]
        starts[1][0] += .25 / (linear.UPPER[0] - linear.LOWER[0])
        if args.mode == "aces":
            if args.model == "pg014":
                starts[1][model.COEFFICIENT] = model.coefficient(d.reset[model.PROTECTION], .55)
            else:
                starts[1][model.STRENGTH] = .55
        result = pg01_solver.solve(d, args.mode, rows, workers, args.steps, starts, b22_fit.PILOT_STEPS,
                                   b22_fit.TRAVEL_WEIGHT, evaluator=Objective(mse))
        result.update(provenance=stamp, training_pixels=len(rows[0]))
        result["controls"], _ = winner(d, args.mode, result, stamp)
    else:
        result = score(args, d, stamp, mse)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
