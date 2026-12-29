"""Continuous, certificate-constrained search for the full Grade benchmark."""
import numpy as np
from scipy.stats import qmc

from . import full, warp


SEED = 2383
START_COUNT = 128
MAX_ITERATIONS = 1500
MEMORY = 25
# The historical Linear + Tone warm recipe with the free White coordinate removed.
TONE_WARM_SETTINGS = (
    1.3249917256901131, .3111536466119901, .31965874029185065,
    -.028799834354865217, .010587672252583946, -4.715633573918666,
    -13.768695179664519, 2.9707532771398633, .18154444236841982,
    .01, 15.275842688510771, 10000., 10., -.07867398408241333,
)
# Only the four geometric sliders at each anchor enter the sector certificate.
# Exposure and Neutral Protection can still move at a sector boundary.
_ANCHOR_GEOMETRY = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, -1)[:, 1:]
_GEOMETRY = _ANCHOR_GEOMETRY.ravel()


def warm_settings():
    """Start from the historical seed with fixed input white and reset Warp."""
    theta = full.DEFAULTS.copy()
    theta[:full.WARP.start] = TONE_WARM_SETTINGS
    return theta


def admit_start(point, origin, decode_warp=full.warp_from_unit):
    # Contract only the Warp geometry covered by the sector certificate.
    for _ in range(64):
        if warp.certified(decode_warp(point)):
            return point
        point[_GEOMETRY] = (origin[_GEOMETRY] + point[_GEOMETRY]) * .5
    point[_GEOMETRY] = origin[_GEOMETRY]
    if warp.certified(decode_warp(point)):
        return point
    raise ValueError("The Warp start and its contraction origin are uncertified")


def initial_points(*, chart_mode=None, count=START_COUNT):
    """Take balanced prefixes of local and wide starts, preserving the Kodak sequence."""
    if chart_mode not in (None, "xyz", "aces"):
        raise ValueError(f"Unknown EXR scoring mode {chart_mode}")
    if not 1 <= count <= START_COUNT:
        raise ValueError(f"Expected between 1 and {START_COUNT} starts")
    width = full.OUTPUT.start if chart_mode == "xyz" else len(full.NAMES)
    reset = full.to_unit(full.DEFAULTS)[:width]
    points = [reset]
    if chart_mode is None and count > 1:
        points.append(full.to_unit(warm_settings()))
    # A finite-limit seed avoids starting the Output search on the flat
    # hard-clipping branch where every Limit is exactly 1.0.
    if chart_mode != "xyz" and count > len(points):
        compression = full.DEFAULTS.copy()
        compression[full.OUTPUT][3:6] = 1.25
        points.append(full.to_unit(compression))

    # Scrambling depends on dimension. Project the original Sobol sequence
    # past the former Adaptance reach and two slope transition coordinates.
    def samples(seed):
        reach = full.NAMES.index("saturation_contrast")
        transitions = full.OUTPUT.start + 1  # original sequence still includes reach
        points = qmc.Sobol(width + 3, scramble=True, seed=seed).random_base2(6)
        return np.delete(points, (reach, transitions, transitions + 1), axis=1)

    near = samples(SEED)
    wide = samples(SEED + 1)
    base_shapes = qmc.Sobol(2, scramble=True, seed=SEED + 2).random_base2(6)
    centers = points[:2]
    local_count = max(len(points), (count + 1) // 2)
    wide_count = count - local_count
    for i, sample in enumerate(near[:local_count - len(points)]):
        center = centers[i % len(centers)]
        points.append(admit_start(np.clip(center + .24 * (sample - .5), 0., 1.), center))
    for i, (sample, base_shape) in enumerate(zip(wide[:wide_count], base_shapes[:wide_count], strict=True)):
        origin = reset
        if i % 2:
            # A common rotation and isotropic positive gain have a valid
            # one-turn Warp, including settings far outside the conservative box.
            spread, rotation = (2. * base_shape - 1.) * [85., 80.]
            theta = full.DEFAULTS.copy()
            theta[_ANCHOR_GEOMETRY] = [spread, rotation, spread, rotation]
            origin = full.to_unit(theta)[:width]
        points.append(admit_start(sample.copy(), origin))
    return np.stack(points)


def _lbfgs_direction(gradient, history, diagonal=None):
    """Two-loop inverse-Hessian product in normalized slider coordinates."""
    vector = gradient.copy()
    weights = []
    for step, change, inv_curvature in reversed(history):
        weight = inv_curvature * np.dot(step, vector)
        vector -= weight * change
        weights.append(weight)
    if diagonal is not None:
        vector *= diagonal
        scale = 1.
        if history:
            _, change, inv_curvature = history[-1]
            scale = np.clip(1. / (inv_curvature * np.dot(change, diagonal * change)), 1.e-3, 10.)
    elif history:
        _, change, inv_curvature = history[-1]
        scale = 1. / (inv_curvature * np.dot(change, change))
    else:
        scale = .125 / max(np.max(np.abs(gradient)), 1.)
    vector *= scale
    for (step, change, inv_curvature), weight in zip(history, reversed(weights), strict=True):
        vector += step * (weight - inv_curvature * np.dot(change, vector))
    return -vector


def project(point, unbounded=0):
    """Project the slider suffix, leaving direct matrix entries free."""
    result = point.copy()
    np.clip(point[unbounded:], 0., 1., out=result[unbounded:])
    return result


def projected_gradient(x, gradient, unbounded=0):
    blocked = ((x <= 0.) & (gradient > 0.)) | ((x >= 1.) & (gradient < 0.))
    blocked[:unbounded] = False
    result = gradient.copy()
    result[blocked] = 0.
    return result


def solve(compiled, initial, ap1, targets, *, max_iterations=None, decode=full.from_unit,
          decode_warp=full.warp_from_unit, certify=warp.certified, include_unit=False,
          observe=None, stepper=None, unbounded=0, observer=None, feasible=None):
    """Projected L-BFGS with optional matrix coordinates before the unit box.

    The observer sees every finite trial, including those rejected by Armijo.
    The progress callback observes only the start and accepted steps.
    """
    x = np.asarray(initial, dtype=np.float64).copy()
    if not isinstance(unbounded, (int, np.integer)) or not 0 <= unbounded <= min(len(x), full.WARP.start):
        raise ValueError("Unbounded coordinates must precede Warp")
    sliders = x[unbounded:]
    if not np.isfinite(x).all() or np.any((sliders < 0.) | (sliders > 1.)) or not certify(decode_warp(x)):
        raise ValueError("Expected a certified full-fit start inside the unit box")
    if feasible is not None and not feasible(x):
        raise ValueError("Infeasible full-fit start")
    evaluations = certificate_rejections = nonfinite_trials = 0
    feasibility_rejections = 0
    best_x, best_loss = x.copy(), np.inf

    def evaluate(point):
        nonlocal best_x, best_loss, evaluations, nonfinite_trials
        evaluations += 1
        value, gradient = compiled(point, ap1, targets)
        value, gradient = float(value), np.asarray(gradient, dtype=np.float64)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            nonfinite_trials += 1
            return np.inf, gradient
        if observer is not None:
            observer(point.copy(), value)
        if value < best_loss:
            best_x, best_loss = point.copy(), value
        return value, gradient

    def warp_valid(point):
        nonlocal certificate_rejections
        if certify(decode_warp(point)):
            return True
        certificate_rejections += 1
        return False

    def admitted(point):
        nonlocal feasibility_rejections
        if feasible is None or feasible(point):
            return True
        feasibility_rejections += 1
        return False

    def certified(point):
        return warp_valid(point) and admitted(point)

    def feasible_endpoint(direction):
        # Repair only the Warp here. Matrix constraints need a shorter
        # step along the full direction, handled in line_search below.
        point = project(x + direction, unbounded)
        if warp_valid(point):
            return point
        # If the entire Warp can move together, preserve the quasi-Newton
        # direction. A blocking sector must not stall unrelated anchors.
        original = point.copy()
        for alpha in (.5, .25, .125):
            point[_GEOMETRY] = x[_GEOMETRY] + alpha * (original[_GEOMETRY] - x[_GEOMETRY])
            if warp_valid(point):
                return point
        point[_GEOMETRY] = x[_GEOMETRY]
        for anchor in _ANCHOR_GEOMETRY:
            delta = original[anchor] - x[anchor]
            for power in range(10):
                point[anchor] = x[anchor] + .5**power * delta
                if warp_valid(point):
                    break
            else:
                point[anchor] = x[anchor]
        return point

    def line_search(direction):
        # Work along the projected feasible chord. Its interior also needs
        # admission because the reference's numerical certificate is nonconvex.
        endpoint = feasible_endpoint(direction)
        delta = endpoint - x
        descent = np.dot(g, delta)
        if descent >= 0. or not np.any(delta):
            return None
        for power in range(30):
            alpha = .5**power
            trial = endpoint if power == 0 else x + alpha * delta
            if (power and not warp_valid(trial)) or not admitted(trial):
                continue
            trial_loss, trial_grad = evaluate(trial)
            if trial_loss <= value + 1e-4 * alpha * descent:
                return trial, trial_loss, trial_grad
        return None

    def progress():
        if observe is not None:
            observe(iterations, best_x, best_loss, np.max(np.abs(projected_gradient(x, g, unbounded))),
                    evaluations, certificate_rejections, nonfinite_trials)

    value, g = evaluate(x)
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite loss or gradient at certified full-fit start")
    history = []
    converged = False
    termination = "iteration limit"
    iterations = quiet_steps = 0
    limit = MAX_ITERATIONS if max_iterations is None else max_iterations
    step_options = {"unbounded": unbounded} if unbounded else {}
    progress()
    while iterations < limit:
        projected = projected_gradient(x, g, unbounded)
        if np.max(np.abs(projected)) <= 1e-6:
            converged, termination = True, "box-projected gradient tolerance"
            break
        if stepper is not None:
            candidate = stepper(x, value, g, projected, history, iterations, certified, evaluate, **step_options)
        else:
            candidate = line_search(_lbfgs_direction(projected, history))
            if candidate is None and history:
                history.clear()
                candidate = line_search(_lbfgs_direction(projected, history))
        if candidate is None:
            termination = "no certified descent step accepted"
            break

        next_x, next_value, next_g = candidate
        step, change = next_x - x, next_g - g
        curvature = np.dot(step, change)
        if curvature > 1e-10 * np.linalg.norm(step) * np.linalg.norm(change):
            history.append((step, change, 1. / curvature))
            history = history[-MEMORY:]
        reduction = (value - next_value) / max(1., abs(value))
        quiet_steps = quiet_steps + 1 if reduction <= 1e-12 else 0
        x, value, g = next_x, next_value, next_g
        iterations += 1
        progress()
        if quiet_steps >= 3:
            converged, termination = True, "three successive relative loss reductions <= 1e-12"
            break

    settings = np.array(decode(best_x), copy=True)
    # The fused JAX decode can round differently at a sector boundary.
    # Replay the same host-computed Warp values used by the certificate.
    settings[full.WARP] = decode_warp(best_x)
    return {
        **({"best_unit": best_x.tolist()} if include_unit else {}),
        "settings": settings.tolist(), "jax_loss": best_loss,
        "converged": converged, "termination": termination,
        "iterations": iterations, "evaluations": evaluations,
        "certificate_rejections": certificate_rejections, "nonfinite_trials": nonfinite_trials,
        **({"feasibility_rejections": feasibility_rejections} if feasible is not None else {}),
    }
