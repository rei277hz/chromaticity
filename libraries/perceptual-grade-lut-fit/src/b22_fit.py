"""Train one Grade on the current corpus, then replay its frozen winner."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_dataset, alt_order_run as run, b10_fit, b22_model, b22_spec
from . import b22_weights, chart_fit, chart_weights, linear, optimizer, pg01_matrix, pg01_model, pg01_solver, xyz


PILOT_STEPS = 12
FIT_STEPS = 25
TRAVEL_WEIGHT = .008


def evaluator(d):
    if type(d) is b22_model.Design:
        return b22_model
    if type(d) is pg01_model.Design:
        return pg01_model
    # C2 subclasses the B22 design but uses its own Output and table.
    from . import b24_model
    if type(d) is b24_model.Design:
        return b24_model
    raise ValueError("Unknown T17 Output model")


def weights(source, graded, mode, photo, objective):
    """Apply the display mask to graded pixels, then normalize each chart half."""
    if mode not in chart_fit.MODES or objective not in run.OBJECTIVES:
        raise ValueError("Unknown scoring mode or objective")
    keep = alt_dataset.rec709_mask(graded) if mode == "aces" else np.ones(len(graded), bool)
    mass = photo * keep if objective == "photo" else keep
    return chart_weights._normalize(mass, source)


def inputs(chart, grade, profile, mode, objective, size):
    source = xyz.load_chart(chart)
    if source.size != size:
        raise ValueError(f"Expected a {size} chart")
    photo, metadata = b22_weights.load_profile(profile, source)
    target = xyz.read_image(grade, size)
    mass = weights(source, target, mode, photo, objective)
    info = {k: metadata[k] for k in ("recipe", "photo_count", "weights_sha256", "corpus_sha256", "chart_sha256")}
    info.update(grade=grade.stem, grade_sha256=sha256(grade.read_bytes()).hexdigest(),
                mode=mode, objective=objective)
    return source, target, mass, info


def pilot_starts(d, mode):
    # Both modes have a second exposure start. Moving Strength away from
    # bypass also gives the ACES solver immediate access to Knee and Density.
    second = d.origin.copy()
    second[0] += .25 / (linear.UPPER[0] - linear.LOWER[0])
    if mode == "aces":
        second[evaluator(d).STRENGTH] = .55
    return [d.origin.copy(), second]


def _direct(d, slider):
    return type(d) is pg01_model.Design and d.linear_law == pg01_model.LINEAR_LAW and not slider


def solve(d, mode, rows, workers, steps, *, slider=False):
    """Calibrate Grade travel on training loss from this grade and objective only."""
    if _direct(d, slider):
        return pg01_solver.solve(d, mode, rows, workers, steps, pilot_starts(d, mode), PILOT_STEPS, TRAVEL_WEIGHT)

    def search(initial, iterations, weight, denominator):
        jobs = [(d, i, unit) for i, unit in enumerate(initial)]
        return b10_fit.solve(
            d, mode, {mode: (rows, denominator)}, workers, (len(jobs), iterations), weight,
            lambda *_: jobs, backend_factory=evaluator(d).Backend, reserve_factory=b10_fit.grade_reserve,
        )[mode]

    pilot = search(pilot_starts(d, mode), PILOT_STEPS, 0., 1.)
    normalizer = pilot["loss"]
    if not np.isfinite(normalizer) or normalizer <= 0.:
        raise ValueError("Expected a positive finite training pilot loss")
    initial = [np.asarray(start["best_unit"]) for start in pilot["starts"]]
    fit = search(initial, steps, TRAVEL_WEIGHT, normalizer)
    return dict(pilot_steps=PILOT_STEPS, pilot=pilot, fit_steps=steps, fit=fit)


def provenance(d, info, *, slider=False):
    model = evaluator(d)
    limits = b22_spec if model is b22_model else model
    stamp = dict(format_version=1, code=d.key, design=d.fields(), inputs=info,
                 density_range=[limits.DENSITY_MIN, limits.DENSITY_MAX],
                 knee_max=limits.KNEE_MAX)
    if model is pg01_model:
        if d.linear_law == "xy-quarter":
            # Preserve the exact record schema used to choose the raw saturation pivot.
            del stamp["design"]["linear_law"]
            stamp.update(format_version=4, axis_reference_displacement=.25)
        else:
            stamp.update(format_version=5, linear_references="rec709-red-blue",
                         chroma_luma=list(model.spec.REC709_LUMA))
            if _direct(d, slider):
                stamp.update(format_version=6, solver=pg01_solver.SOLVER,
                             linear_units="independent-polygon", linear_travel_penalty=False)
        stamp.update(saturation_pivot=d.saturation_pivot, regional_law=model.REGIONAL_LAW,
                     regional_stops=list(model.spec.LIMITS["shadow_saturation"]),
                     output_law=model.OUTPUT_LAW, cone_sha256=model.calibration_sha256())
        stamp["view"] = model.VIEW if info["mode"] == "aces" else None
    else:
        stamp["ray_steps"] = limits.RAY_STEPS
    return stamp


def winner(d, mode, fit, expected):
    if fit["provenance"] != expected or expected["code"] != d.key:
        raise ValueError("Model, grade, objective, chart or photo profile changed")
    unit = np.asarray(fit["fit"]["unit"])
    if (unit.shape != d.origin.shape or not np.all((0. <= unit) & (unit <= 1.))
            or not d.certified(d.warp_values(unit))):
        raise ValueError("Invalid fitted controls")
    if expected["format_version"] == 6:
        theta = pg01_solver.physical(unit, d.mask(mode), d)
        transform = np.asarray(linear.linear_matrix(theta[:9], d.linear_axes))
        if not pg01_matrix.safe(transform):
            raise ValueError("Unsafe Linear inverse")
        selected = fit["linear"]["selected"]
        if (not np.allclose(transform, selected["matrix"], rtol=1.e-8, atol=1.e-10)
                or not np.array_equal(unit[9:], selected["nonlinear"])):
            raise ValueError("Fitted controls do not replay the selected matrix or Grade")
        return theta
    return evaluator(d).decode(unit, d.mask(mode), d)


def score(d, mode, theta, source, target, mass, *, validation=False):
    """The travel cost and pilot normalization never enter the reported errors."""
    keep = mass > 0.
    scene = source.pixels[keep] @ linear.XYZ_D65_TO_AP1.T
    expected = chart_fit.target_coordinates(target[keep], mode)
    _, coords = evaluator(d).render(theta, scene, mode=mode, design=d)
    residual = np.asarray(coords) - expected
    if not np.isfinite(residual).all():
        raise ValueError("Nonfinite replay")
    if validation:
        return dict(validation=optimizer.replay_loss(residual, mass[keep]))
    return {name: optimizer.replay_loss(residual[part[keep]], mass[part & keep])
            for name, part in zip(("fit", "holdout"), source.halves(), strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--model", choices=("b22", "b24", "pg01", "pg01-xy", "pg01-slider"), default="pg01")
    parser.add_argument("--objective", choices=run.OBJECTIVES, default="photo")
    parser.add_argument("--lane", type=int, default=0)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--steps", type=int, default=FIT_STEPS)
    replay = commands.add_parser("score")
    for key in ("result", "validation", "validation-grade"):
        replay.add_argument("--" + key, type=Path, required=True)
    for task in (train, replay):
        # The Buck generate rule appends --output-dir to the command line.
        task.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    workers = run.pin(args.lane, 9)
    model = pg01_model
    if args.model == "b24":
        from . import b24_model as model
    elif args.model == "b22":
        model = b22_model
    d = model.pivot_study_design(pivot=.36) if args.model == "pg01-xy" else model.design()
    source, target, mass, info = inputs(args.chart, args.grade, args.profile, args.mode, args.objective, 256)
    slider = args.model == "pg01-slider"
    stamp = provenance(d, info, slider=slider)
    if args.command == "fit":
        if args.steps < 1:
            parser.error("Expected a positive iteration budget")
        rows = chart_fit.training_inputs(source, target, mass, args.mode)
        result = solve(d, args.mode, rows, workers, args.steps, slider=slider)
        result.update(provenance=stamp, training_pixels=len(rows[0]))
        theta = winner(d, args.mode, result, stamp)
        result["controls"] = model.controls(d, theta, args.mode)
        if stamp["format_version"] == 6:
            from . import pg01_reference
            sliders = result["controls"]
            exported = pg01_reference.parameters(sliders["grade"] | (sliders["output"] or {}))
            if not np.allclose(exported[d.mask(args.mode)], np.asarray(theta)[d.mask(args.mode)],
                               rtol=1.e-9, atol=1.e-10):
                raise ValueError("PG 0.1 physical sliders failed to round trip")
    else:
        fit = run.read(args.result)
        theta = winner(d, args.mode, fit, stamp)
        losses = score(d, args.mode, theta, source, target, mass)
        if not np.isclose(losses["fit"], fit["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Winning loss does not replay")
        external, graded, weights_512, validation = inputs(
            args.validation, args.validation_grade, args.profile, args.mode, args.objective, 512)
        if validation["grade"] != info["grade"] or validation["chart_sha256"] == info["chart_sha256"]:
            raise ValueError("Mismatched independent grade")
        losses.update(score(d, args.mode, theta, external, graded, weights_512, validation=True))
        result = dict(provenance=stamp, validation=validation, losses=losses,
                      fit_sha256=sha256(args.result.read_bytes()).hexdigest(),
                      controls=model.controls(d, theta, args.mode))
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
