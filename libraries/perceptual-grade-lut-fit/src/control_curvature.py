"""Photo-weighted curvature for the midpoint Warp fits. Only full chart gradients drive steps."""
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import control_protection as study, control_warp_tone as warp, full, full_search


SAMPLES = 1024
REFRESH = 50
ANGLES = np.arange(full.WARP.start + 2, full.WARP.stop - 1, 5)
GAP_ROWS = np.eye(6) - np.roll(np.eye(6), -1, axis=0)


def sample(weights, count=SAMPLES):
    """Systematic PPS without replacement, including every overweight pixel once.

    Each remaining pixel has inclusion probability proportional to its photo
    mass and receives the common mass per draw. The chart is already shuffled.
    """
    weights = np.asarray(weights, dtype=float)
    if count < 1 or (weights <= 0.).any() or not np.isfinite(weights).all():
        raise ValueError("Expected positive training mass and sample count")
    mass = weights / weights.sum()
    if len(weights) <= count:
        return np.arange(len(weights)), mass
    heavy = np.zeros(len(mass), dtype=bool)
    while True:
        n = count - heavy.sum()
        share = mass[~heavy].sum() / n
        larger = (mass > share) & ~heavy
        if not larger.any():
            break
        heavy |= larger
    rest = np.flatnonzero(~heavy)
    draws = np.searchsorted(np.cumsum(mass[rest]), (np.arange(n) + .5) * share)
    return np.r_[np.flatnonzero(heavy), rest[draws]], np.r_[mass[heavy], np.full(n, share)]


@partial(jax.jit, static_argnames=("design", "mode", "diagonal", "model"))
def curvature(z, pixels, mass, *, design, mode, diagonal, model=study):
    active = design.mask(mode)

    def one(point, pixel):
        theta = model.decode(point, active, design)
        return model.predict(theta, pixel[None, :], mode=mode, design=design)[1][0]

    # The target is constant. Reverse over three UCS outputs per pixel,
    # avoiding one forward pass for each of the 60+ grading coordinates.
    jac = jax.vmap(jax.jacrev(one), in_axes=(None, 0))(z, pixels)
    rows = (jac * jnp.sqrt(2. * mass)[:, None, None]).reshape((-1, len(z)))
    return jnp.sum(rows * rows, axis=0) if diagonal else rows.T @ rows


def prepare(solver, training, design, mode, origin, *, model=study, measure_fn=curvature):
    if solver not in ("scaled", "gauss-newton"):
        raise ValueError("Unknown curvature solver")
    scene, _, weights = training
    indices, mass = sample(weights)
    measure = partial(measure_fn, pixels=jnp.asarray(scene[indices]), mass=jnp.asarray(mass),
                      design=design, mode=mode, diagonal=solver == "scaled", model=model)
    jax.block_until_ready(measure(origin))
    return partial(Stepper, solver, measure, widths=getattr(design, "sector_widths", 60.),
                   hue_gap=getattr(design, "hue_gap", warp._MIN_GAP))


def _gap_room(x, widths=60., hue_gap=warp._MIN_GAP):
    # Follow the current unwrapped turn, including the last-to-first gap.
    # A tiny guard keeps roundoff from crossing the host certificate.
    a = study.PARENT.warp_values(x)[2:-1:5]
    gaps = (widths + np.roll(a, -1) - a) % 360.
    return np.maximum(0., (gaps - hue_gap - 1.e-7) / 360.)


def _bounded_step(hessian, gradient, x, angle_rows, room):
    """Minimize a positive definite quadratic along feasible box and gap faces."""
    identity = np.eye(len(x))
    normals = np.vstack((identity, -identity, angle_rows))
    bounds = np.r_[1. - x, x, room]
    # Walk to the first blocking face, then continue on that face. Remove
    # a binding constraint when its Lagrange multiplier becomes negative.
    active = list(np.flatnonzero((bounds[:2 * len(x)] == 0.) & (np.r_[gradient, -gradient] < 0.)))
    step = np.zeros_like(x)
    factor = cho_factor(hessian, check_finite=False)
    free = cho_solve(factor, -gradient, check_finite=False)
    for _ in range(3 * len(bounds)):
        proposed = free
        if active:
            rows = normals[active]
            correction = cho_solve(factor, rows.T, check_finite=False)
            dual = np.linalg.lstsq(rows @ correction, rows @ free - bounds[active], rcond=None)[0]
            proposed = free - correction @ dual
        delta = proposed - step
        outward = normals @ delta
        blocking = (normals @ proposed > bounds + 1.e-12) & (outward > 0.)
        blocking[active] = False
        if not blocking.any():
            step = proposed
            if not active or dual.min() >= -1.e-10:
                break
            del active[int(dual.argmin())]
            continue
        ratios = np.divide(bounds - normals @ step, outward,
                           out=np.full_like(bounds, np.inf), where=blocking)
        index = int(ratios.argmin())
        step += max(0., ratios[index]) * delta
        active.append(index)
    # Snap active box faces exactly. Unit-bound roundoff must not make a
    # blocked coordinate look free to the projected gradient on the next step.
    step = np.where(step >= 1. - x - 1.e-12, 1. - x, np.where(step <= -x + 1.e-12, -x, step))
    return step


def _endpoint(x, direction, widths=60., hue_gap=warp._MIN_GAP, *, unbounded=0):
    point = full_search.project(x + direction, unbounded)
    room = _gap_room(x, widths, hue_gap)
    change = point[ANGLES] - x[ANGLES]
    if (GAP_ROWS @ change > room).any():
        step = _bounded_step(np.eye(6), -change, x[ANGLES], GAP_ROWS, room)
        point[ANGLES] = np.clip(x[ANGLES] + step, 0., 1.)
    return point


def _regularized(diagonal):
    # A sampled column can be flat even when its full gradient is nonzero.
    positive = diagonal[diagonal > 0.]
    floor = max(1., .001 * np.median(positive)) if positive.size else 1.
    return np.maximum(diagonal, floor)


class Stepper:
    """One instance per start. Curvature is only refreshed at accepted points."""

    def __init__(self, solver, measure, *, widths=60., hue_gap=warp._MIN_GAP):
        self.solver = solver
        self.measure = measure
        self.widths = widths
        self.hue_gap = hue_gap
        self.calls = self.retries = 0
        self.seconds = 0.
        self.damping = .1

    def costs(self):
        return {"curvature_evaluations": self.calls, "curvature_seconds": self.seconds,
                "damping_retries": self.retries}

    def __call__(self, x, value, g, projected, history, iteration, certified, evaluate, *, unbounded=0):
        if unbounded and self.solver != "scaled":
            raise ValueError("The Gauss-Newton step requires unit-box coordinates")
        if self.solver == "gauss-newton" or iteration % REFRESH == 0:
            begin = perf_counter()
            matrix = np.asarray(self.measure(x))
            if not np.isfinite(matrix).all():
                raise FloatingPointError("Nonfinite sampled curvature")
            self.seconds += perf_counter() - begin
            self.calls += 1
            if self.solver == "scaled":
                self.inverse = 1. / _regularized(matrix)
            else:
                return self.gauss_newton(x, value, g, matrix, certified, evaluate)

        for attempt in range(2 if history else 1):
            if attempt:
                history.clear()
            direction = full_search._lbfgs_direction(projected, history, self.inverse)
            direction[(projected == 0.) & (g != 0.)] = 0.
            delta = _endpoint(x, direction, self.widths, self.hue_gap, unbounded=unbounded) - x
            slope = g @ delta
            if slope >= 0.:
                continue
            for power in range(30):
                alpha = .5**power
                point = full_search.project(x + alpha * delta, unbounded)
                if not certified(point):
                    continue
                loss, grad = evaluate(point)
                if loss <= value + 1.e-4 * alpha * slope:
                    return point, loss, grad
        return None

    def gauss_newton(self, x, value, g, matrix, certified, evaluate):
        diagonal = np.diag(_regularized(matrix.diagonal()))
        rows = np.zeros((6, len(x)))
        rows[:, ANGLES] = GAP_ROWS
        room = _gap_room(x, self.widths, self.hue_gap)
        for _ in range(16):
            step = _bounded_step(matrix + self.damping * diagonal, g, x, rows, room)
            point = np.clip(x + step, 0., 1.)
            step = point - x
            predicted = -step @ (g + .5 * (matrix @ step))
            if predicted > 0. and certified(point):
                loss, grad = evaluate(point)
                ratio = (value - loss) / predicted
                if ratio > 1.e-4:
                    if ratio > .75:
                        self.damping = max(1.e-6, self.damping / 3.)
                    elif ratio < .25:
                        self.damping *= 2.
                    return point, loss, grad
            self.retries += 1
            self.damping *= 4.
        return None
