"""Continuous, full-lattice multistart search and independent replay."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import qmc

from . import (
    cube, full, full_density_after, full_density_after_exponential, full_density_after_gradual,
    full_density_after_gradual_exponential, full_search, joint, linear, metric, objective, oracle, tone,
)

SEED = 2383
MAX_ITERATIONS = 350
TONE_MAX_ITERATIONS = 1500
VARIANTS = {
    "linear": linear,
    "linear-tone": joint,
    "full": full,
    "full-density-after-rational": full_density_after,
    "full-density-after-exponential": full_density_after_exponential,
    "full-density-after-gradual-rational": full_density_after_gradual,
    "full-density-after-gradual-exponential": full_density_after_gradual_exponential,
}
FULL_FIT_VARIANTS = frozenset((
    "full", "full-density-after-rational", "full-density-after-exponential",
    "full-density-after-gradual-rational", "full-density-after-gradual-exponential",
))

# Independent OCIO replay from the original Linear run (commit 41515a6d405c).
BASELINE_TARGET_SHA256 = "711a29555999319c77502d6898907491bc7ed33dd5c1ae5eba3cf5226ccea7a3"
BASELINE_LOSS = 282.84917398393014
BASELINE_LINEAR = (-.5645888780730335, .3004639429172576, .3188364135523143,
                   .023975436711636267, .04003525818306075, 21.17957279516368,
                   .11924614140771439, -.667143835035688, -.19719407362143215)


def inputs(path):
    codes, target = cube.load_cube(path)
    return linear.cineon_to_ap1(codes), metric.reference_ucs(target**2.4)


def initial_points(variant="linear"):
    if variant in FULL_FIT_VARIANTS:
        return full_search.initial_points()
    model = VARIANTS[variant]
    reset = model.to_unit(model.DEFAULTS)
    near = qmc.Sobol(len(reset), scramble=True, seed=SEED).random_base2(4)[:15]
    wide = qmc.Sobol(len(reset), scramble=True, seed=SEED + 1).random_base2(4)
    starts = np.vstack((reset, np.clip(reset + 0.24 * (near - 0.5), 0, 1), wide))
    if model is joint:
        starts[1] = joint.to_unit(np.concatenate((BASELINE_LINEAR, tone.DEFAULTS)))
    return starts


def solve(compiled, initial, ap1, targets, *, variant="linear"):
    """Track the best finite evaluated point, including on line-search exhaustion."""
    best_loss = np.inf
    best_coords = initial.copy()

    def evaluate(z):
        nonlocal best_loss, best_coords
        value, gradient = compiled(z, ap1, targets)
        value, gradient = float(value), np.asarray(gradient)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Nonfinite full-lattice loss or gradient")
        if value < best_loss:
            best_loss, best_coords = value, z.copy()
        return value, gradient

    model = objective.controls(initial, variant)
    options = {"maxiter": MAX_ITERATIONS, "maxls": 35, "ftol": 1e-12, "gtol": 1e-6}
    if model is joint:
        options.update(maxiter=TONE_MAX_ITERATIONS, maxcor=25)
    result = minimize(evaluate, initial, jac=True, method="L-BFGS-B",
                      bounds=[(0.0, 1.0)] * len(initial),
                      options=options)
    return {
        "settings": np.asarray(model.from_unit(best_coords)).tolist(),
        "jax_loss": best_loss,
        "converged": bool(result.success),
        "termination": str(result.message),
        "iterations": int(result.nit),
        "evaluations": int(result.nfev),
    }


def prepare_worker(cube_path, variant, weights=None):
    """Prepare one worker's persistent lattice, starts and XLA executable."""
    scene, reference_targets = inputs(cube_path)
    ap1, targets = map(jnp.asarray, (scene, reference_targets))
    starts = initial_points(variant)
    before_compile = perf_counter()
    compiled = objective.compile_unit_gradient(starts[0], ap1, targets, weights, variant=variant)
    compile_seconds = perf_counter() - before_compile

    def fit_start(index):
        before = perf_counter()
        if variant in FULL_FIT_VARIANTS:
            record = full_search.solve(compiled, starts[index], ap1, targets)
            # Replay in the same pinned worker so independent reference
            # transforms can share the available CPUs.
            _, coords = oracle.replay(record["settings"], scene, variant=variant)
            record["reference_loss"] = replay_loss(coords - reference_targets, weights)
        else:
            record = solve(compiled, starts[index], ap1, targets, variant=variant)
        record.update(start=int(index), initial_unit=starts[index].tolist(),
                      seconds=perf_counter() - before)
        print(f"start {index:02d}: {record['jax_loss']:.7g}, {record['iterations']} iterations", flush=True)
        return record

    return fit_start, compile_seconds


def run_starts(cube_path, indices, variant="linear", weights=None):
    fit_start, compile_seconds = prepare_worker(cube_path, variant, weights)
    records = [fit_start(index) for index in indices]
    return {"compile_seconds": compile_seconds, "records": records}


def replay_loss(residual, weights):
    return float(np.average(np.sum(residual**2, axis=-1), weights=weights))


def statistics(residual, weights=None):
    delta_e = np.linalg.norm(residual, axis=-1)
    if weights is None:
        p95 = np.percentile(delta_e, 95)
        worst = np.argmax(delta_e)
    else:
        supported = np.flatnonzero(weights > 0)
        order = supported[np.argsort(delta_e[supported])]
        cumulative = np.cumsum(weights[order])
        p95 = delta_e[order[np.searchsorted(cumulative, .95 * cumulative[-1])]]
        worst = supported[np.argmax(delta_e[supported])]
    return {
        "loss": replay_loss(residual, weights),
        "mean_delta_e": float(np.average(delta_e, weights=weights)),
        "p95_delta_e": float(p95),
        "max_delta_e": float(delta_e[worst]),
        "worst_vertex": int(worst),
    }


def warm_timing(ap1, targets, weights):
    # An interior setting avoids interpreting a one-sided display kink at reset
    # as an error in the continuous extension. Use h in normalized slider units.
    widths = np.asarray(linear.UPPER) - np.asarray(linear.LOWER)
    theta = np.asarray(linear.DEFAULTS) + widths * np.array(
        [0.011, 0.002, -0.006, 0.009, -0.012, 0.02, -0.013, 0.007, -0.01])
    device_ap1, device_target = jnp.asarray(ap1), jnp.asarray(targets)
    device_weights = None if weights is None else jnp.asarray(weights)
    objective.slider_gradients(theta, device_ap1, device_target, device_weights)
    autodiff_times = []
    for _ in range(5):
        before = perf_counter()
        _, analytic = objective.slider_gradients(theta, device_ap1, device_target, device_weights)
        autodiff_times.append(perf_counter() - before)

    def value(point):
        _, coordinates = oracle.replay(point, ap1)
        return replay_loss(coordinates - targets, weights)

    value(theta)
    finite_times = []
    for _ in range(5):
        before = perf_counter()
        finite = {}
        for axis, name in enumerate(linear.NAMES):
            step = widths[axis] * 1e-4
            offset = np.zeros_like(theta)
            offset[axis] = step
            finite[name] = float((value(theta + offset) - value(theta - offset)) / (2 * step))
        finite_times.append(perf_counter() - before)
    return {
        "timing_statistic": "median of five warmed wall-clock measurements",
        "jax_value_and_gradient_seconds": float(np.median(autodiff_times)),
        "reference_18_sequential_forwards_seconds": float(np.median(finite_times)),
        "settings": theta.tolist(),
        "step_fraction_of_slider_range": 1e-4,
        "jax_gradient": analytic,
        "reference_central_difference": finite,
    }


def finish(cube_path, output_dir, worker_results, variant="linear", weights=None,
           weight_metadata=None, *, utilization=None):
    ap1, targets = inputs(cube_path)
    if weight_metadata is None:
        weight_metadata = {
            "weights": "uniform" if weights is None else "custom",
            "weights_sha256": None,
            "supported_vertices": len(ap1) if weights is None else int(np.count_nonzero(weights)),
        }
    model = VARIANTS[variant]
    names = model.NAMES
    _, reset = oracle.replay(model.DEFAULTS, ap1, variant=variant)
    reset_stats = statistics(reset - targets, weights)
    records = sorted((r for worker in worker_results for r in worker["records"]), key=lambda r: r["start"])
    if variant not in FULL_FIT_VARIANTS:
        for record in records:
            _, coords = oracle.replay(record["settings"], ap1, variant=variant)
            record["reference_loss"] = replay_loss(coords - targets, weights)
    best = min(records, key=lambda r: r["reference_loss"])
    theta = np.array(best["settings"])
    output_codes, best_ucs = oracle.replay(theta, ap1, variant=variant)
    residual = best_ucs - targets
    stats = statistics(residual, weights)
    jax_loss, gradients = objective.slider_gradients(theta, ap1, targets, weights, variant=variant)
    direct_rgb = np.asarray(jax.jit(objective.shape_for(variant))(theta, ap1))
    linear_disagreement = float(np.max(np.abs(direct_rgb - output_codes**2.4)))
    if not np.isfinite(linear_disagreement) or linear_disagreement > 5e-4:
        raise ValueError(f"JAX/OCIO display-linear replay mismatch: {linear_disagreement}")
    np.testing.assert_allclose(jax_loss, stats["loss"], rtol=2e-4, atol=1e-4)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cube_path_out = directory / f"{variant}.cube"
    cube.write_cube(cube_path_out, output_codes)
    np.save(directory / "residuals.npy", residual, allow_pickle=False)
    _, written = cube.load_cube(cube_path_out)
    written_residual = metric.reference_ucs(written**2.4) - targets
    np.testing.assert_allclose(written_residual, residual, rtol=0, atol=1e-8)
    encoded_loss = replay_loss(written_residual, weights)
    report = {
        "target": Path(cube_path).name,
        "target_sha256": sha256(Path(cube_path).read_bytes()).hexdigest(),
        "lattice": {"size": 33, "vertices": len(ap1), "order": "red fastest", **weight_metadata},
        "source": "standard Kodak Cineon on Rec.709/D65; Bradford from/to ACEScg (ACES white)",
        "grade": {
            "linear": "D65 XYZ Linear only; Y=1 corresponds to 203 cd/m²",
            "linear-tone": "D65 XYZ Linear + continuous Tone, physical H–K export repair and native AP1 cube guard",
            "full": "Linear, Warp, continuous Tone, Adaptance, Appearance with density after its controls, "
                    "H–K export repair, saturation compression, native AP1 cube guard",
            "full-density-after-rational": "Linear, Warp, continuous Tone, Adaptance, Appearance with fast density "
                                           "after its controls, Rational saturation compression, no H–K export repair "
                                           "or native AP1 cube guard",
            "full-density-after-exponential": "Linear, Warp, continuous Tone, Adaptance, Appearance with fast density "
                                              "after its controls, Exponential saturation compression, no H–K export "
                                              "repair or native AP1 cube guard",
            "full-density-after-gradual-rational": "Linear, Warp, continuous Tone, Adaptance, Appearance with gradual "
                                                   "density after its controls, Rational saturation compression, no "
                                                   "H–K export repair or native AP1 cube guard",
            "full-density-after-gradual-exponential": "Linear, Warp, continuous Tone, Adaptance, Appearance with "
                                                      "gradual density after its controls, Exponential saturation "
                                                      "compression, no H–K export repair or native AP1 cube guard",
        }[variant],
        "ocio": {"version": oracle.ocio.__version__, "config": oracle.CONFIG, "display": oracle.DISPLAY,
                 "view": oracle.VIEW, "processor_input": "ACEScg"},
        "metric": {"name": "weighted mean squared Euclidean Hellwig 2022 J'a'b'", "adopted_white": "D65 Y=100",
                   "display_white_Y": 100, "L_A": 20.3, "Y_b": 10, "surround": "Dark",
                   "discount_illuminant": True, "residuals": "candidate minus target in J', a', b'"},
        "search": {"solver": "L-BFGS-B", "seed": SEED,
                   "max_iterations": TONE_MAX_ITERATIONS if model is joint else MAX_ITERATIONS,
                   "correction_pairs": 25 if model is joint else 10,
                   "jax": jax.__version__, "scipy": scipy.__version__, "starts": records,
                   "control_order": list(names), "workers": [
                       {k: v for k, v in w.items() if k != "records"} for w in worker_results]},
        "reset": reset_stats,
        "best": {**stats, "start": best["start"], "settings": dict(zip(names, theta.tolist(), strict=True)),
                 "gradient_per_native_unit": gradients, "jax_loss": jax_loss,
                 "exported_cube_loss": encoded_loss, "max_jax_ocio_linear_rgb_difference": linear_disagreement},
    }
    if model is not linear:
        report["tone"] = {"reference_nits": 203, "peak_anchor_nits": 1000,
                          "remap_fit_domain": "continuous [-2, 2]"}
        report["fixed_settings"] = model.FIXED_SETTINGS
    if model is linear:
        report["gradient_check_and_timing"] = warm_timing(ap1, targets, weights)
    elif model is joint:
        report["tone"].update(subtractive_density=0, saturation_compression=False)
        if report["target_sha256"] == BASELINE_TARGET_SHA256 and weights is None:
            report["linear_baseline"] = {
                "recorded_loss": BASELINE_LOSS, "source_commit": "41515a6d405c",
                "combined_tone_and_guards_loss_reduction": BASELINE_LOSS - stats["loss"],
            }
    else:
        report["search"].update(solver="Projected limited-memory BFGS with certified backtracking",
                                max_iterations=full_search.MAX_ITERATIONS,
                                correction_pairs=full_search.MEMORY,
                                start_count=len(records))
        report["appearance"] = {
            "subtractive_density": True,
            "density_order": "after_controls",
            "density_curve": "rational" if "gradual" in variant else "exponential",
        }
        saturation_curve = "exponential" if variant.endswith("exponential") else "rational"
        has_output_guards = variant == "full"
        report["output"] = {
            "saturation_compression": True,
            "saturation_curve": saturation_curve,
            "saturation_knee": float(theta[full.NAMES.index("saturation_knee")]),
            "saturation_compression_amount": float(
                theta[full.NAMES.index("saturation_compression_amount")]),
            "hk_repair": has_output_guards,
            "native_ap1_projection": has_output_guards,
        }
        report["search"]["cpu_usage"] = utilization
        if report["target_sha256"] == BASELINE_TARGET_SHA256 and weights is None:
            warm = full_search.warm_settings()
            _, coords = oracle.replay(warm, ap1, variant=variant)
            report["comparison"] = {
                "recorded_linear_loss": BASELINE_LOSS,
                "historical_linear_tone_loss": full_search.TONE_BASELINE_LOSS,
                "constrained_warm_start_with_compression": statistics(coords - targets, weights),
                "warm_settings": dict(zip(full.NAMES, warm.tolist(), strict=True)),
            }
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Reset loss {reset_stats['loss']:.9g}; best continuous loss {stats['loss']:.9g}", flush=True)
