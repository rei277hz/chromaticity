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

from . import cube, full, full_search, joint, linear, metric, objective, oracle, tone

SEED = 2383
MAX_ITERATIONS = 350
TONE_MAX_ITERATIONS = 1500
VARIANTS = {"linear": linear, "linear-tone": joint, "full": full}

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
    if variant == "full":
        return full_search.initial_points()
    model = VARIANTS[variant]
    reset = model.to_unit(model.DEFAULTS)
    near = qmc.Sobol(len(reset), scramble=True, seed=SEED).random_base2(4)[:15]
    wide = qmc.Sobol(len(reset), scramble=True, seed=SEED + 1).random_base2(4)
    starts = np.vstack((reset, np.clip(reset + 0.24 * (near - 0.5), 0, 1), wide))
    if model is joint:
        starts[1] = joint.to_unit(np.concatenate((BASELINE_LINEAR, tone.DEFAULTS)))
    return starts


def solve(compiled, initial, ap1, targets):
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

    model = objective.controls(initial)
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


def prepare_worker(cube_path, variant):
    """Prepare one worker's persistent lattice, starts and XLA executable."""
    scene, reference_targets = inputs(cube_path)
    ap1, targets = map(jnp.asarray, (scene, reference_targets))
    starts = initial_points(variant)
    before_compile = perf_counter()
    compiled = objective.unit_value_gradient.lower(starts[0], ap1, targets).compile()
    compile_seconds = perf_counter() - before_compile

    def fit_start(index):
        before = perf_counter()
        if VARIANTS[variant] is full:
            record = full_search.solve(compiled, starts[index], ap1, targets)
            # Replay in the same pinned worker so all 128 independent
            # reference transforms can share the available CPUs.
            _, coords = oracle.replay(record["settings"], scene)
            record["reference_loss"] = statistics(coords - reference_targets)["loss"]
        else:
            record = solve(compiled, starts[index], ap1, targets)
        record.update(start=int(index), initial_unit=starts[index].tolist(),
                      seconds=perf_counter() - before)
        print(f"start {index:02d}: {record['jax_loss']:.7g}, {record['iterations']} iterations", flush=True)
        return record

    return fit_start, compile_seconds


def run_starts(cube_path, indices, variant="linear"):
    fit_start, compile_seconds = prepare_worker(cube_path, variant)
    records = [fit_start(index) for index in indices]
    return {"compile_seconds": compile_seconds, "records": records}


def statistics(residual):
    delta_e = np.linalg.norm(residual, axis=-1)
    return {
        "loss": float(np.mean(delta_e**2)),
        "mean_delta_e": float(np.mean(delta_e)),
        "p95_delta_e": float(np.percentile(delta_e, 95)),
        "max_delta_e": float(np.max(delta_e)),
        "worst_vertex": int(np.argmax(delta_e)),
    }


def warm_timing(ap1, targets):
    # An interior setting avoids interpreting a one-sided display kink at reset
    # as an error in the continuous extension. Use h in normalized slider units.
    widths = np.asarray(linear.UPPER) - np.asarray(linear.LOWER)
    theta = np.asarray(linear.DEFAULTS) + widths * np.array(
        [0.011, 0.002, -0.006, 0.009, -0.012, 0.02, -0.013, 0.007, -0.01])
    device_ap1, device_target = jnp.asarray(ap1), jnp.asarray(targets)
    objective.slider_gradients(theta, device_ap1, device_target)
    autodiff_times = []
    for _ in range(5):
        before = perf_counter()
        _, analytic = objective.slider_gradients(theta, device_ap1, device_target)
        autodiff_times.append(perf_counter() - before)

    def value(point):
        _, coordinates = oracle.replay(point, ap1)
        return np.mean(np.sum((coordinates - targets)**2, axis=-1))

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


def finish(cube_path, output_dir, worker_results, variant="linear", *, utilization=None):
    ap1, targets = inputs(cube_path)
    model = VARIANTS[variant]
    names = model.NAMES
    _, reset = oracle.replay(model.DEFAULTS, ap1)
    reset_stats = statistics(reset - targets)
    records = sorted((r for worker in worker_results for r in worker["records"]), key=lambda r: r["start"])
    if model is not full:
        for record in records:
            _, coords = oracle.replay(record["settings"], ap1)
            record["reference_loss"] = statistics(coords - targets)["loss"]
    best = min(records, key=lambda r: r["reference_loss"])
    theta = np.array(best["settings"])
    output_codes, best_ucs = oracle.replay(theta, ap1)
    residual = best_ucs - targets
    stats = statistics(residual)
    jax_loss, gradients = objective.slider_gradients(theta, ap1, targets)
    direct_rgb = np.asarray(jax.jit(objective.shape)(theta, ap1))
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
    encoded_loss = statistics(written_residual)["loss"]
    report = {
        "target": Path(cube_path).name,
        "target_sha256": sha256(Path(cube_path).read_bytes()).hexdigest(),
        "lattice": {"size": 33, "vertices": len(ap1), "order": "red fastest", "weights": "uniform"},
        "source": "standard Kodak Cineon on Rec.709/D65; Bradford from/to ACEScg (ACES white)",
        "grade": {
            "linear": "D65 XYZ Linear only; Y=1 corresponds to 203 cd/m²",
            "linear-tone": "D65 XYZ Linear + continuous Tone, physical H–K export repair and native AP1 cube guard",
            "full": "Linear, Warp, continuous Tone, Adaptance, Appearance, H–K export repair, "
                    "subtractive density, saturation compression, native AP1 cube guard",
        }[variant],
        "ocio": {"version": oracle.ocio.__version__, "config": oracle.CONFIG, "display": oracle.DISPLAY,
                 "view": oracle.VIEW, "processor_input": "ACEScg"},
        "metric": {"name": "mean squared Euclidean Hellwig 2022 J'a'b'", "adopted_white": "D65 Y=100",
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
    if model is linear:
        report["gradient_check_and_timing"] = warm_timing(ap1, targets)
    elif model is joint:
        report["tone"] = {"reference_nits": 203, "peak_anchor_nits": 1000, "remap_fit_domain": "continuous [-2, 2]",
                          "subtractive_density": 0, "saturation_compression": False}
        if report["target_sha256"] == BASELINE_TARGET_SHA256:
            report["linear_baseline"] = {
                "recorded_loss": BASELINE_LOSS, "source_commit": "41515a6d405c",
                "combined_tone_and_guards_loss_reduction": BASELINE_LOSS - stats["loss"],
            }
    else:
        report["search"].update(solver="Projected limited-memory BFGS with certified backtracking",
                                max_iterations=full_search.MAX_ITERATIONS,
                                correction_pairs=full_search.MEMORY,
                                start_count=len(records))
        report["tone"] = {"reference_nits": 203, "peak_anchor_nits": 1000, "remap_fit_domain": "continuous [-2, 2]"}
        report["output"] = {"saturation_compression": True, "hk_repair": True, "native_ap1_projection": True}
        report["search"]["cpu_usage"] = utilization
        if report["target_sha256"] == BASELINE_TARGET_SHA256:
            warm = full_search.warm_settings()
            _, coords = oracle.replay(warm, ap1)
            report["comparison"] = {
                "recorded_linear_loss": BASELINE_LOSS,
                "recorded_linear_tone_loss": full_search.TONE_BASELINE_LOSS,
                "linear_tone_with_compression": statistics(coords - targets),
                "warm_settings": dict(zip(full.NAMES, warm.tolist(), strict=True)),
            }
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Reset loss {reset_stats['loss']:.9g}; best continuous loss {stats['loss']:.9g}", flush=True)
