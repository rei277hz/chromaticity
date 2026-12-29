"""Offline, per-photograph B22 control matches for the second B23 review."""
from itertools import chain, product

import numpy as np
from scipy.optimize import minimize

from . import b20_short, b22_spec, b23_render, review_render


REFERENCE = b23_render.SETTINGS["reference"]
ORIGINAL = (REFERENCE["strength"], REFERENCE["knee"])
RESET = REFERENCE["softness"]
LIMITS = np.array([1., b22_spec.KNEE_MAX])


def _sample(changed):
    """Preserve small affected patches and the cost of lowering Knee elsewhere."""
    rng = np.random.default_rng(23)
    indices, weights = [], []
    for mask in (changed, ~changed):
        pool = np.flatnonzero(mask)
        if pool.size:
            chosen = rng.choice(pool, size=4096, replace=False) if pool.size > 4096 else pool
            indices.append(chosen)
            weights.append(np.full(len(chosen), np.sqrt(len(pool) / len(chosen))))
    return np.concatenate(indices), np.concatenate(weights)[:, None]


def _dot(a, b):
    return float(np.einsum("ij,ij->", a, b))


def _refine(residual, controls, error, iterations):
    """Bounded Gauss–Newton in the two slider coordinates, with actual render checks."""
    x = np.asarray(controls)
    loss = _dot(error, error)
    for _ in range(iterations):
        if loss == 0.:
            break
        # Use finite differences large enough to move the float32 renderer.
        jac = []
        for axis in range(2):
            step = .001 if x[axis] < .5 else -.001
            probe = x.copy()
            probe[axis] += step
            direction = residual(probe)
            direction -= error
            direction /= step
            jac.append(direction)
        hessian = np.array([[_dot(a, b) for a in jac] for b in jac])
        gradient = np.array([_dot(a, error) for a in jac])
        del jac, direction

        def quadratic(delta):
            hd = hessian @ delta
            return (gradient + .5 * hd) @ delta, gradient + hd

        update = minimize(quadratic, np.zeros(2), method="L-BFGS-B", jac=True,
                          bounds=list(zip(-x, LIMITS - x)), options={"gtol": 1.e-12, "ftol": 1.e-14})
        if np.max(np.abs(update.x)) < 1.e-6:
            break
        for fraction in (1., .5):
            trial = np.clip(x + fraction * update.x, 0., LIMITS)
            candidate = residual(trial)
            score = _dot(candidate, candidate)
            if score < loss:
                x, error, loss = trial, candidate, score
                break
        else:
            break
    return x, loss


def _fit(pixels, render, softness):
    target = render(pixels, ORIGINAL, softness)

    def full(controls):
        result = render(pixels, controls, RESET)
        result -= target
        return result

    error = full(ORIGINAL)
    baseline = _dot(error, error)
    if baseline == 0.:
        return ORIGINAL, 0., 0.
    indices, weights = _sample(np.any(error != 0., axis=1))
    subset = pixels[indices]

    def sampled(controls):
        return (render(subset, controls, RESET) - target[indices]) * weights

    controls, best = ORIGINAL, error[indices] * weights
    # Strength zero bypasses compression at any Knee.
    grid = product((.25, .5, .75, 1.), (0., .35, .55, .75, .9, b22_spec.KNEE_MAX))
    for point in chain(grid, [(0., ORIGINAL[1])]):
        trial = sampled(point)
        if _dot(trial, trial) < _dot(best, best):
            controls, best = point, trial
    controls, _ = _refine(sampled, controls, best, 8)

    # Score and refine the proposed match on every pixel. Never accept a
    # sampled improvement that makes the complete frame less accurate.
    trial = full(controls)
    if _dot(trial, trial) < baseline:
        error = trial
    else:
        controls = ORIGINAL
    del trial
    controls, loss = _refine(full, controls, error, 1)
    return controls, baseline / len(pixels), loss / len(pixels)


def match(xyz, view, softness, host, opendrt, color):
    """Return the measured mean squared OKLab distance per pixel before JPEG encoding."""
    if softness not in (b23_render.SETTINGS["firm"]["softness"], b23_render.SETTINGS["soft"]["softness"]):
        raise ValueError("Expected a preferred B23 firm or soft rendering")
    gamut, _, display, _ = review_render.VIEWS[view]
    views = review_render.processors(color)

    def render(pixels, controls, q):
        strength, knee = controls
        state = dict(REFERENCE, strength=strength, knee=knee, softness=q)
        command = b23_render.command_for(host, gamut, state)
        lab = np.empty(pixels.shape, dtype=np.float64)
        # Bound scratch space for the display transform on large EXRs.
        batch = 262144
        for first in range(0, len(pixels), batch):
            region = slice(first, first + batch)
            graded = review_render.stream(command, pixels[region])
            rgb = graded @ review_render.XYZ_TO_RGB[gamut].T
            codes = review_render.display_codes(view, rgb, views, opendrt)
            lab[region] = b20_short.oklab(255. * review_render.srgb(codes, display))
        return lab

    controls, original_mse, mse = _fit(xyz.reshape(-1, 3), render, softness)
    hits = [name for name, value, limit in zip(("strength", "knee"), controls, LIMITS)
            if np.float32(value) in (0., np.float32(limit))]
    return dict(strength=float(controls[0]), knee=float(controls[1]), original_mse=original_mse,
                mse=mse, boundary_hits=hits)
