"""Replay exported PG study sliders on independent charts. No optimization here."""
from functools import partial
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, b22_fit, linear, ok_model, ok_space, ok_train, pg01_spec


def losses(residual, mass, mse):
    if not np.isfinite(residual).all() or not np.sum(mass) > 0.:
        raise ValueError("Invalid study replay")
    scaled = np.average(residual, axis=0, weights=mass) / np.asarray(mse)
    return dict(zip(ok_train.METRICS, scaled.tolist(), strict=True), mix=float(scaled.mean()))


@partial(jax.jit, static_argnames=("design", "mode"))
def _render(theta, scene, *, design, mode):
    opened = ok_model.grade(theta, scene, design=design)
    recovered = ok_model.grade(theta, opened, design=design, inverse=True)
    final = opened if mode == "xyz" else ok_model.grade(theta, scene, design=design, display=True)
    xyz = ok_train.viewed(final, mode)
    return ok_train.features(xyz), opened, recovered


def inverse_probes(scene, recovered, mass):
    """Keep the all-source gate independent of the photographic scoring mask."""
    error = np.abs(recovered - scene) / (1. + np.abs(scene))
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite inverse")
    i, j = np.unravel_index(error.argmax(), error.shape)
    missed = np.any(error > 2.e-8, axis=1)
    return dict(error=float(error[i, j]), failures=int(missed.sum()), samples=len(scene),
                nonnegative_failures=int(np.sum(missed & np.all(scene >= 0., axis=1))),
                supported_failures=int(np.sum(missed & (mass > 0.))),
                photo_fraction=float(np.average(missed, weights=mass)),
                index=int(i), source=scene[i].tolist(), recovered=recovered[i].tolist())


def chart_scores(d, theta, mode, mse, data, *, validation, render=_render):
    chart, target, mass, _ = data
    uniform = b22_fit.weights(chart, target, mode, mass, "uniform")
    scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
    predicted, opened, recovered = render(theta, scene, design=d, mode=mode)
    residual = np.asarray(predicted - ok_train.features(target)).reshape(-1, 3, 3)
    squared = np.sum(residual**2, axis=-1)
    inverse = inverse_probes(scene, np.asarray(recovered), mass)
    if not validation:
        train, holdout = chart.halves()
        scores = dict(train=losses(squared[train], mass[train], mse),
                      holdout=losses(squared[holdout], mass[holdout], mse),
                      uniform_holdout=losses(squared[holdout], uniform[holdout], mse))
        return scores, inverse, None
    scores = dict(validation=losses(squared, mass, mse), uniform_validation=losses(squared, uniform, mse))
    tail = None
    if d.space == "oklch-plus":
        tail = {}
        for name, rgb in (("input", scene), ("graded", opened)):
            lab = np.asarray(ok_space.enter(rgb, d.space))
            use = np.linalg.norm(lab[:, 1:], axis=1) > .5 * ok_space.calibration(d.space)["chroma_scale"]
            tail[name] = float(np.average(use, weights=uniform))
            tail[name + "_photo"] = float(np.average(use, weights=mass))
    return scores, inverse, tail


def remaining(d, controls):
    """Fraction of physical travel, conditioning adjacent source and hue controls."""
    bounds = dict(d.limits)
    low, mid = ("input_low_midtones_ev", "input_midtones_ev")
    levels = d.reset[9:11] * np.exp2([controls[low], controls[mid]])
    a, b = ok_model.neutral(jnp.array(levels), d.space)
    x = float(ok_model.nits(b - pg01_spec.MIN_TONE_GAP, d.space))
    y = float(ok_model.nits(a + pg01_spec.MIN_TONE_GAP, d.space))
    bounds[low] = bounds[low][0], min(bounds[low][1], np.log2(x / d.reset[9]))
    bounds[mid] = max(bounds[mid][0], np.log2(y / d.reset[10])), bounds[mid][1]
    travel = {}
    for k, v in controls.items():
        lo, hi = bounds[k]
        span = d.limits[k][1] - d.limits[k][0]
        travel[k] = [max(0., float((v - lo) / span)), max(0., float((hi - v) / span))]
    names = ["warp_radial_hue_offset_" + h for h in pg01_spec.HUES]
    angles = np.array([controls[k] for k in names])
    gaps = np.mod(60. + np.roll(angles, -1) - angles, 360.) - pg01_spec.MIN_HUE_GAP
    for i, k in enumerate(names):
        travel[k] = np.minimum(travel[k], np.maximum([gaps[i - 1], gaps[i]], 0.) / 360.).tolist()
    return travel


def replay(args):
    run.pin(args.lane, 9)
    _, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    d = ok_train.checked_design(args, info)
    record = run.read(args.fit)
    expected = ok_train.stamp(d, info, mse, args.selection is not None, args.study)
    if (record["provenance"] != expected or
            [r["fit_steps"] for r in record["results"]] != expected["budgets"]):
        raise ValueError("Wrong study identity, budgets, training colors or calibration")
    primary = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    external = b22_fit.inputs(args.validation, args.validation_grade, args.profile, args.mode, "photo", 512)
    check = external[-1]
    if (check["grade"] != info["grade"] or check["chart_sha256"] == info["chart_sha256"]
            or check["corpus_sha256"] != info["corpus_sha256"]):
        raise ValueError("Expected the same grade and photo corpus on an independent chart")
    results = []
    for fit in record["results"]:
        controls, theta = ok_train.check_settings(d, args.mode, fit)
        if fit["controls"] != controls:
            raise ValueError("Fitted physical settings changed")
        scores, first, _ = chart_scores(d, theta, args.mode, mse, primary, validation=False)
        if not np.isclose(scores["train"]["mix"], fit["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Training loss does not replay from physical controls")
        validation, second, tail = chart_scores(d, theta, args.mode, mse, external, validation=True)
        travel = remaining(d, controls)
        hits = [k for k, t in travel.items() if min(t) <= 1.e-6 and
                abs(controls[k] - pg01_spec.DEFAULTS[k]) > 1.e-9]
        error = max(first["error"], second["error"])
        results.append(dict(grade=info["grade"], mode=args.mode, steps=fit["fit_steps"], controls=controls,
                            hits=hits, travel=travel, inverse_error=error, inverse=[first, second],
                            losses=scores | validation, tail_fraction=tail, optimizer=fit))
    return dict(provenance=expected, validation=check, fits=results, fit_sha256=sha256(args.fit.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ok_train.parser()
    for key in ("validation", "validation-grade", "fit"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, replay(args))
