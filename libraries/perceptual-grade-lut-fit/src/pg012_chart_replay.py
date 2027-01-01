"""Independent diagnostics. Warm starts and landmark selection cannot read these results."""
import argparse
import os
from pathlib import Path
import warnings

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_scenes, jmh_trio_scenes, linear, ok_pair, ok_score, ok_train
from . import pg012_chart as model, pg012_chart_probe as probe, pg012_chart_select as selection


def reserve(frames, output):
    """One original pixel per stratified cell, with equal mass per photograph."""
    names, samples = [], []
    for source, digest, cohort in frames:
        rgb = jmh_trio_scenes.load(source, digest, cohort)
        samples.append(jmh_scenes.sample(rgb).reshape(-1, 3))
        names.append(Path(source).name)
    if len(names) != 18 or set(names) != jmh_scenes.reserved():
        raise ValueError("The complete photographic reserve is required")
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "reserve.npz", frames=np.asarray(names), scene=np.concatenate(samples))


def compile_grades(d, count, single):
    # Index constants cached by a previous 64-bit trace must be recreated in float32.
    jax.clear_caches()
    dtype = np.float32 if single else np.float64
    params, scene = np.empty_like(d.reset, dtype=dtype), np.empty((count, 3), dtype=dtype)
    with jax.enable_x64(not single), warnings.catch_warnings():
        if single:
            warnings.filterwarnings("ignore", message=".*float64.*truncated to dtype float32.*", category=UserWarning)
        kernels = tuple(model._render.lower(params, scene, design=d, display=False, inverse=inv, gamut="ap1").compile()
                     for inv in (False, True))
    jax.clear_caches()
    return kernels


def precision(d, fits, scene, weights):
    """Materialize AP1 and quantize controls separately in each precision."""
    cases = {g: model.parameters(d, r["controls"]) for g, r in fits.items()}
    results = {}
    for single in (False, True):
        kernel = compile_grades(d, len(scene), single)
        dtype = np.float32 if single else np.float64
        table = {}
        for name, theta in cases.items():
            _, error, worst = ok_pair._roundtrip((*kernel, None), theta.astype(dtype), scene.astype(dtype), False)
            stats = ok_pair.precision_stats(error, weights[name], np.any(scene < 0., axis=1),
                                            double=not single, breakdown=True)
            table[name] = dict(stats, worst=worst)
        results[np.dtype(dtype).name] = table
    return results


def available(d, fits):
    """A placement at the low input stop can make the mixed look unrepresentable."""
    for name, (values, display) in probe.looks(fits).items():
        if name == "mixed" and values[model.TOE] > d.sliders[model.TOE][1]:
            yield name, None, display
        else:
            yield name, values, display


def controls(d, fits, scene, weights):
    rows, unavailable = {}, []
    for name, values, display in available(d, fits):
        if values is None:
            unavailable.append(name)
            continue
        grade = {"reset": "ev0-rgc-5219", "mixed": "ev0-2383fix"}.get(name, name)
        rows[name] = probe.measure(d, values, display, scene, {"independent": weights[grade]})
    result = probe.summarize(rows)
    result["failures"].extend(k + " exceeds Toe Lift travel" for k in unavailable)
    return result


def replay(args):
    choice = run.read(args.choice) if args.choice else None
    if args.standard:
        d = model.design("pg013", model.pg013_spec.POSITIONS)
        inputs = [run.read(p)["inputs"] for p in sorted(args.fits.glob("*.json"))]
        fits = selection.load_fits(args.fits, inputs, d.variant, d.positions)
        if any(row["warp_hk"] != model.WARP_HK for row in fits.values()):
            raise ValueError("Warp compensation changed since fitting")
    elif args.reference:
        d = model.design(args.reference)
        fits = selection.load_fits(args.fits, choice["inputs"], d.variant, d.positions)
    elif args.fits:
        positions = choice["next"][0]["positions"]
        fits = selection.load_fits(args.fits, choice["inputs"], choice["space"], positions)
        d = model.design(choice["space"], positions)
    else:
        if choice["final"] is None:
            return None
        fits = choice["final"]["fits"]
        d = model.design(choice["space"], choice["final"]["positions"])
    scores, diagnostics = {}, {}
    for size, source, folder in ((256, args.chart, args.grades), (512, args.validation, args.validation_grades)):
        weights = {}
        for name, row in fits.items():
            mode, mse = row["mode"], row["ungraded_mse"]
            data = b22_fit.inputs(source, folder / (name + ".exr"), args.profile, mode, "photo", size)
            chart, target, mass, info = data
            if (row["positions"] != list(d.positions) or row["space"] != d.variant or
                    info["corpus_sha256"] != row["inputs"]["corpus_sha256"] or
                    (size == 256 and info != row["inputs"]) or
                    (size == 512 and info["chart_sha256"] == row["inputs"]["chart_sha256"])):
                raise ValueError("Unmatched chart, model or photo profile")
            scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
            weights[name] = mass
            theta = model.parameters(d, row["controls"])
            rgb = model._render(theta, scene, design=d, display=mode == "aces", inverse=False, gamut="ap1")
            residual = ok_train.features(ok_train.viewed(rgb, mode)) - ok_train.features(target)
            error = np.sum(np.asarray(residual).reshape(-1, 3, 3)**2, axis=-1)
            if size == 256:
                holdout = ok_score.losses(error[chart.holdout], mass[chart.holdout], mse)
                if not np.isclose(holdout["mix"], row["losses"]["holdout"]["mix"], rtol=1.e-7):
                    raise ValueError("Physical controls failed holdout replay")
                scores[name] = dict(row["losses"])
            else:
                uniform = b22_fit.weights(chart, target, mode, mass, "uniform")
                scores[name].update(validation=ok_score.losses(error, mass, mse),
                                    uniform_validation=ok_score.losses(error, uniform, mse), external=info)
        diagnostics[str(size)] = dict(precision=precision(d, fits, scene, weights))
        if size == 512:
            diagnostics["512"]["shadow"] = controls(d, fits, scene, weights)
    with np.load(args.reserve, allow_pickle=False) as archive:
        scene = archive["scene"]
        names = archive["frames"].tolist()
    # Exclude letterbox black from independence only. Keep it in round trips.
    content = np.any(scene != 0., axis=1).reshape(len(names), -1)
    weights = (content / content.sum(axis=1, keepdims=True)).ravel()
    diagnostics["reserve"] = dict(frames=names, samples=len(scene),
        precision=precision(d, fits, scene, dict.fromkeys(fits, np.ones(len(scene)))),
        shadow=controls(d, fits, scene, dict.fromkeys(fits, weights)))
    return dict(code=d.key, positions=d.positions, fits=fits, scores=scores, diagnostics=diagnostics,
                cone_sha256=(model.cam if d.space == "cam" else model.jmh).calibration_sha256(),
                placement=choice if args.fits and not args.reference else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "choice", "fits", "chart", "grades", "validation", "validation-grades",
                "profile", "reserve"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--standard", action="store_true")
    parser.add_argument("--reference", choices=("jmh", "pg013"))
    parser.add_argument("--frame", nargs=3, action="append")
    args = parser.parse_args()
    run.pin(args.lane, 8)
    if args.frame:
        reserve(args.frame, args.output_dir)
    else:
        run.save(args.output_dir, replay(args))
