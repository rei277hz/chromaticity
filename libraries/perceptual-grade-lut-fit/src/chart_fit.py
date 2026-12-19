"""Fit one externally graded XYZ chart and evaluate its untouched holdout colors."""
import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.grading_image_study.chart_io import write_xyz
from . import chart_weights, cli, color_regions, cpu, full, full_search, linear, metric, objective
from . import optimizer, oracle, tone, xyz

MODES = ("xyz", "aces")


def target_coordinates(pixels, mode):
    """The EXR is already in the comparison domain, scene or display linear XYZ."""
    if mode not in MODES:
        raise ValueError(f"Unknown EXR scoring mode {mode}")
    return xyz.reference_ucs(pixels)


def training_inputs(chart, target, weights, mode):
    # Restrict all worker inputs before either transform. Zero-mass rows have
    # no effect on the objective and still participate in the final diagnostics.
    supported = ~chart.holdout & (weights > 0.)
    scene = chart.pixels[supported] @ linear.XYZ_D65_TO_AP1.T
    return scene, target_coordinates(target[supported], mode), weights[supported]


def replay(theta, scene, mode):
    """Return the exact linear XYZ signal to export and its UCS coordinates."""
    graded = oracle.scene(theta, scene, variant="full", limit_to_gamut=mode == "aces")
    if mode == "aces":
        pixels = oracle.display_linear(graded) @ linear.REC709_TO_XYZ_D65.T
    else:
        pixels = graded @ linear.AP1_TO_XYZ_D65.T
    return pixels, target_coordinates(pixels, mode)


_RESET_OUTPUT = full.to_unit(full.DEFAULTS)[full.OUTPUT]


def _decode_open(z):
    # The seven disabled Output coordinates never enter the solver's unit box.
    return full.from_unit(jnp.concatenate((z, jnp.asarray(_RESET_OUTPUT))))


def _open_loss(z, scene, targets, weights):
    graded = objective.scene(_decode_open(z), scene, limit_to_gamut=False,
                             black_j=tone.black_from_unit(z[full.BLACK_INDEX]))
    residual = metric.xyz_ucs(graded @ linear.AP1_TO_XYZ_D65.T) - targets
    return jnp.average(jnp.sum(residual * residual, axis=-1), weights=weights)


_open_gradient = jax.jit(jax.value_and_grad(_open_loss))


def prepare_worker(scene, targets, weights, mode, starts, *, max_iterations=None):
    """Compile once per pinned worker and replay each fit on the same training rows."""
    points = full_search.initial_points(chart_mode=mode, count=starts)
    inputs, reference, mass = map(jnp.asarray, (scene, targets, weights))
    before = perf_counter()
    if mode == "xyz":
        decode = _decode_open
        gradient = _open_gradient.lower(points[0], inputs, reference, mass).compile()

        def compiled(point, ap1, target):
            return gradient(point, ap1, target, mass)
    else:
        decode = full.from_unit
        compiled = objective.compile_unit_gradient(points[0], inputs, reference, weights,
                                                   variant="full")
    compile_seconds = perf_counter() - before

    def fit_start(index):
        start = perf_counter()
        record = full_search.solve(compiled, points[index], inputs, reference,
                                   decode=decode, max_iterations=max_iterations)
        _, coords = replay(record["settings"], scene, mode)
        loss = optimizer.replay_loss(coords - targets, weights)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite independent replay for start {index}")
        record.update(start=index, initial_unit=points[index].tolist(),
                      reference_loss=loss, seconds=perf_counter() - start)
        print(f"start {index:02d}: replay loss {loss:.7g}", flush=True)
        return record

    return fit_start, compile_seconds


def _statistics(residual, mask, size, weights=None):
    rows = np.flatnonzero(mask)
    stats = optimizer.statistics(residual[rows], None if weights is None else weights[rows])
    row, column = divmod(int(rows[stats.pop("worst_vertex")]), size)
    stats["worst_pixel"] = {"x": column, "y": row}
    return stats


def scores(chart, targets, candidate, weights):
    residual = candidate - targets
    result = {"all_unweighted": _statistics(residual, np.ones_like(chart.holdout), chart.size)}
    for name, mask in zip(("fit", "holdout"), chart.halves(), strict=True):
        target = targets[mask]
        result[name] = {
            "weighted": _statistics(residual, mask, chart.size, weights),
            "unweighted": _statistics(residual, mask, chart.size),
            "unweighted_by_region": {
                region: _statistics(residual, mask & (chart.region == i), chart.size)
                for i, region in enumerate(chart.regions)
            },
            "unweighted_by_target_region": color_regions.summarize_regions(
                target, candidate[mask], color_regions.regions(target)),
        }
    return result


def coverage(chart, weights):
    result = {}
    for name, mask in zip(("fit", "holdout"), chart.halves(), strict=True):
        mass = weights[mask]
        result[name] = {
            "pixels": len(mass),
            "supported_pixels": int(np.count_nonzero(mass)),
            "effective_samples": float(mass.sum()**2 / np.dot(mass, mass)),
            "regional_mass": {
                region: float(weights[mask & (chart.region == i)].sum())
                for i, region in enumerate(chart.regions)
            },
        }
    return result


def select_best(records, training, mode):
    """Retain exact reset if optimizing the differentiable approximation lost accuracy."""
    scene, targets, weights = training
    _, coords = replay(full.DEFAULTS, scene, mode)
    reset = {"settings": full.DEFAULTS, "start": None,
             "reference_loss": optimizer.replay_loss(coords - targets, weights)}
    return min([reset, *records], key=lambda record: record["reference_loss"])


def verify_replay(theta, scene, pixels, mode, chart, targets, weights, reference_loss):
    if mode == "xyz":
        graded = jax.jit(partial(objective.scene, limit_to_gamut=False))(theta, scene)
        actual = np.asarray(graded @ linear.AP1_TO_XYZ_D65.T)
        np.testing.assert_allclose(actual, pixels, rtol=2e-7, atol=5e-7)
        coords = np.asarray(metric.xyz_ucs(actual))
        difference = {"max_xyz_difference": float(np.max(np.abs(actual - pixels)))}
    else:
        actual = np.asarray(objective.compiled_shape(theta, scene))
        # Replay pixels are already display-linear XYZ. Undo only the RGB matrix.
        reference = pixels @ np.linalg.inv(linear.REC709_TO_XYZ_D65).T
        np.testing.assert_allclose(actual, reference, rtol=0., atol=5e-4)
        coords = np.asarray(metric.ucs(actual))
        difference = {"max_display_linear_difference": float(np.max(np.abs(actual - reference)))}
    fit = ~chart.holdout
    loss = optimizer.replay_loss(coords[fit] - targets[fit], weights[fit])
    np.testing.assert_allclose(loss, reference_loss, rtol=2e-4, atol=1e-4)
    return {"jax_loss": loss, **difference}


def finish(chart, grade, target, mode, weights, profile, workers, utilization, output_dir):
    records = sorted((r for worker in workers for r in worker["records"]),
                     key=lambda record: record["start"])
    best = select_best(records, training_inputs(chart, target, weights, mode), mode)
    theta = np.asarray(best["settings"])
    scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
    targets = target_coordinates(target, mode)
    _, reset = replay(full.DEFAULTS, scene, mode)
    pixels, coords = replay(theta, scene, mode)
    residual = coords - targets
    stats = scores(chart, targets, coords, weights)
    np.testing.assert_allclose(stats["fit"]["weighted"]["loss"], best["reference_loss"],
                               rtol=1e-10, atol=1e-11)
    parity = verify_replay(theta, scene, pixels, mode, chart, targets, weights, best["reference_loss"])

    output_dir.mkdir(parents=True, exist_ok=True)
    image = output_dir / "fitted.exr"
    write_xyz(image, pixels, chart.size)
    written = xyz.read_image(image, chart.size)
    exported = target_coordinates(written, mode) - targets
    np.save(output_dir / "residuals.npy", residual.reshape(chart.size, chart.size, 3),
            allow_pickle=False)
    names = full.NAMES[:full.OUTPUT.start] if mode == "xyz" else full.NAMES
    report = {
        "mode": mode, "target": grade.name, "target_sha256": sha256(grade.read_bytes()).hexdigest(),
        "chart": {"size": chart.size, "chart_sha256": chart.digest,
                  "source": "//libraries/grading-image-study:appearance_space_volume_256",
                  "encoding": "Linear CIE XYZ D65, Y=1, RGB channels store XYZ"},
        "weights": {**profile, "coverage": coverage(chart, weights)},
        "metric": {"name": "Photo-weighted mean squared modCAM16 UCS delta E",
                   "reference_nits": xyz.VIEWING_REFERENCE, "white": "D65", "L_A": 20.3,
                   "Y_b": 10, "surround": "Dark", "discount_illuminant": True,
                   "residuals": "candidate minus target J', a', b' in EXR pixel order"},
        "output": {"limit_to_gamut": mode == "aces", "gamut": "ap1" if mode == "aces" else None,
                   "target_and_export": "display-linear XYZ D65" if mode == "aces" else "scene-linear XYZ D65"},
        "fixed_settings": {**full.FIXED_SETTINGS, "peak_nits": 1000, "direction": "forward"},
        "search": {"solver": "Projected limited-memory BFGS with certified backtracking",
                   "selection": "Lowest photo-weighted fit loss from independent replay or reset",
                   "seed": full_search.SEED, "max_iterations": full_search.MAX_ITERATIONS,
                   "correction_pairs": full_search.MEMORY, "control_order": list(names),
                   "start_count": len(records), "cpu_usage": utilization,
                   "starts": [{**r, "settings": r["settings"][:len(names)]} for r in records],
                   "workers": [{k: v for k, v in w.items() if k != "records"} for w in workers]},
        "reset": scores(chart, targets, reset, weights),
        "best": {**stats, "start": best["start"], **parity,
                 "settings": dict(zip(names, theta[:len(names)].tolist(), strict=True))},
        "exported_exr": {
            "max_residual_difference": float(np.max(np.abs(exported - residual))),
            "weighted_loss": {name: optimizer.replay_loss(exported[mask], weights[mask])
                              for name, mask in zip(("fit", "holdout"), chart.halves(), strict=True)},
        },
    }
    if mode == "aces":
        report["ocio"] = {"applied_to": "candidate only", "config": oracle.CONFIG,
                          "version": oracle.ocio.__version__,
                          "display": oracle.DISPLAY, "view": oracle.VIEW, "processor_input": "ACEScg"}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--grade", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=32)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if not 1 <= args.starts <= full_search.START_COUNT:
        parser.error(f"--starts must be between 1 and {full_search.START_COUNT}")
    chart = xyz.load_chart(args.chart)
    target = xyz.read_image(args.grade, chart.size)
    weights, profile = chart_weights.load_profile(args.profile, chart)
    training = training_inputs(chart, target, weights, args.mode)
    partitions = cpu.partitions(args.starts, args.workers, cpus_per_worker=2)
    prepare = partial(prepare_worker, *training, args.mode, args.starts)
    with TemporaryDirectory(prefix="grade-chart-jax-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        workers, usage = cli.run_full(prepare, args.starts, partitions)
        cli._pin(partitions[0])
        report = finish(chart, args.grade, target, args.mode, weights, profile,
                        workers, usage, args.output_dir)
    for name in ("fit", "holdout"):
        print(f"{name} mean weighted ΔE {report['best'][name]['weighted']['mean_delta_e']:.6g}")


if __name__ == "__main__":
    main()
